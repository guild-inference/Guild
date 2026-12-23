// tests/metal/qwen35_reference.hpp - qwen35moe computed plainly: one token at a time, in double, no shortcuts.
//
// What the Metal engine is compared with.  It was itself compared with llama.cpp's CPU graph, which loads the files
// tiny_qwen35moe.hpp writes (docs/architecture/METAL_BACKEND.md has the numbers), so agreement here is not agreement
// with a second copy of the same misunderstanding.
#pragma once

#include "guild/artifact/gguf_reader.hpp"

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace reference {

using Row = std::vector<double>;

class Qwen35 {
public:
    explicit Qwen35(const std::string& path) : f_(path) {
        const auto u = [&](const char* k) { return (int) f_.get(std::string("qwen35moe.") + k)->num(); };
        layers_ = u("block_count");
        if (const guild::MetaValue* drafts = f_.get("qwen35moe.nextn_predict_layers"))
            layers_ -= (int) drafts->num();
        heads_ = u("attention.head_count");
        heads_kv_ = u("attention.head_count_kv");
        d_ = u("attention.key_length");
        rot_ = u("rope.dimension_count");
        active_ = u("expert_used_count");
        const guild::MetaValue* flags = f_.get("qwen35moe.attention.recurrent_layers");
        for (int i = 0; i < layers_; ++i)
            recurrent_.push_back(flags != nullptr ? flags->items.at((size_t) i).u != 0
                                                  : (i + 1) % u("full_attention_interval") != 0);
        s_ = u("ssm.state_size");
        h_k_ = u("ssm.group_count");
        h_v_ = u("ssm.time_step_rank");
        conv_ = u("ssm.conv_kernel");
        eps_ = f_.get("qwen35moe.attention.layer_norm_rms_epsilon")->num();
        base_ = f_.get("qwen35moe.rope.freq_base")->num();
        history_.resize((size_t) layers_);
        state_.resize((size_t) layers_);
        keys_.resize((size_t) layers_);
        values_.resize((size_t) layers_);
        for (int i = 0; i < layers_; ++i) {
            history_[(size_t) i].assign((size_t) (conv_ - 1), Row((size_t) channels(), 0.0));
            state_[(size_t) i].assign((size_t) (h_v_ * s_ * s_), 0.0);
        }
    }

    /// The scores after `token`, which follows the tokens given before.
    Row next(int32_t token) {
        const Row& e = weights("token_embd.weight");
        const size_t n = (size_t) f_.find("token_embd.weight")->shape[0];
        Row h(e.begin() + (std::ptrdiff_t) (n * (size_t) token),
              e.begin() + (std::ptrdiff_t) (n * ((size_t) token + 1)));
        for (int i = 0; i < layers_; ++i) {
            const std::string b = "blk." + std::to_string(i) + ".";
            const Row x = norm(h, weights(b + "attn_norm.weight"));
            add(h, recurrent_[(size_t) i] ? delta_net(i, b, x) : attention(i, b, x));
            add(h, experts(b, norm(h, weights(b + "post_attention_norm.weight"))));
        }
        ++pos_;
        return times("output.weight", norm(h, weights("output_norm.weight")));
    }

private:
    int channels() const {
        return (2 * h_k_ + h_v_) * s_;
    }
    static void add(Row& a, const Row& b) {
        for (size_t i = 0; i < a.size(); ++i)
            a[i] += b[i];
    }
    static double sigmoid(double x) {
        return 1.0 / (1.0 + std::exp(-x));
    }
    static double silu(double x) {
        return x * sigmoid(x);
    }

    const Row& weights(const std::string& name) {
        Row& w = cache_[name];
        if (w.empty()) {
            const guild::TensorInfo* t = f_.find(name);
            if (t == nullptr)
                throw std::runtime_error("reference: no tensor " + name);
            std::vector<float> v((size_t) t->elements());
            if (t->type == GGML_TYPE_F32)
                std::memcpy(v.data(), f_.tensor_data(*t), v.size() * 4);
            else
                ggml_get_type_traits((ggml_type) t->type)->to_float(f_.tensor_data(*t), v.data(), (int64_t) v.size());
            w.assign(v.begin(), v.end());
        }
        return w;
    }
    /// W x, for the whole matrix or expert `e`'s
    Row times(const std::string& name, const Row& x, int e = 0) {
        const Row& w = weights(name);
        const auto& shape = f_.find(name)->shape;
        const size_t in = (size_t) shape[0], out = (size_t) (shape.size() > 1 ? shape[1] : 1);
        if (x.size() != in)
            throw std::runtime_error("reference: " + name + " takes another size");
        Row y(out, 0.0);
        const double* m = w.data() + (size_t) e * in * out;
        for (size_t o = 0; o < out; ++o)
            for (size_t i = 0; i < in; ++i)
                y[o] += m[o * in + i] * x[i];
        return y;
    }
    Row norm(const Row& x, const Row& w) const {
        double s = 0;
        for (double v : x)
            s += v * v;
        const double scale = 1.0 / std::sqrt(s / (double) x.size() + eps_);
        Row y(x.size());
        for (size_t i = 0; i < x.size(); ++i)
            y[i] = x[i] * scale * w[i];
        return y;
    }
    static Row part(const Row& x, int at, int n) {
        return Row(x.begin() + at, x.begin() + at + n);
    }

    Row delta_net(int layer, const std::string& b, const Row& x) {
        const Row qkv = times(b + "attn_qkv.weight", x), z = times(b + "attn_gate.weight", x);
        const Row alpha = times(b + "ssm_alpha.weight", x), beta = times(b + "ssm_beta.weight", x);
        const Row &w = weights(b + "ssm_conv1d.weight"), &dt = weights(b + "ssm_dt.bias"), &a = weights(b + "ssm_a");
        std::vector<Row>& past = history_[(size_t) layer];
        past.push_back(qkv);
        Row mixed((size_t) channels(), 0.0);
        for (int c = 0; c < channels(); ++c) {
            for (int j = 0; j < conv_; ++j)
                mixed[(size_t) c] += past[(size_t) j][(size_t) c] * w[(size_t) (c * conv_ + j)];
            mixed[(size_t) c] = silu(mixed[(size_t) c]);
        }
        past.erase(past.begin());
        const auto unit = [&](int at) {
            Row v = part(mixed, at, s_);
            double sum = 0;
            for (double y : v)
                sum += y * y;
            for (double& y : v)
                y /= std::sqrt(sum + eps_);
            return v;
        };
        Row out;
        for (int h = 0; h < h_v_; ++h) {
            const Row q = unit((h % h_k_) * s_), k = unit((h_k_ + h % h_k_) * s_),
                      v = part(mixed, (2 * h_k_ + h) * s_, s_);
            const double decay = std::exp(std::log1p(std::exp(alpha[(size_t) h] + dt[(size_t) h])) * a[(size_t) h]);
            const double rate = sigmoid(beta[(size_t) h]);
            double* m = state_[(size_t) layer].data() + h * s_ * s_;
            Row o((size_t) s_, 0.0);
            for (int j = 0; j < s_; ++j) {
                double mk = 0;
                for (int i = 0; i < s_; ++i)
                    mk += (m[j * s_ + i] *= decay) * k[(size_t) i];
                const double delta = (v[(size_t) j] - mk) * rate;
                for (int i = 0; i < s_; ++i)
                    o[(size_t) j] += (m[j * s_ + i] += k[(size_t) i] * delta) * q[(size_t) i];
                o[(size_t) j] /= std::sqrt((double) s_);
            }
            o = norm(o, weights(b + "ssm_norm.weight"));
            for (int j = 0; j < s_; ++j)
                out.push_back(o[(size_t) j] * silu(z[(size_t) (h * s_ + j)]));
        }
        return times(b + "ssm_out.weight", out);
    }

    Row rope(Row x) const {
        const int half = rot_ / 2;
        for (int i = 0; i < half; ++i) {
            const double t = pos_ * std::pow(base_, -2.0 * i / rot_), a = x[(size_t) i], b = x[(size_t) (i + half)];
            x[(size_t) i] = a * std::cos(t) - b * std::sin(t);
            x[(size_t) (i + half)] = a * std::sin(t) + b * std::cos(t);
        }
        return x;
    }

    /// The K/V cache holds half floats, in the engine and in llama.cpp; the one rounding the reference shares with
    /// them.
    static Row as_cached(Row x) {
        for (double& v : x)
            v = ggml_fp16_to_fp32(ggml_fp32_to_fp16((float) v));
        return x;
    }

    Row attention(int layer, const std::string& b, const Row& x) {
        const Row qg = times(b + "attn_q.weight", x), k = times(b + "attn_k.weight", x),
                  v = times(b + "attn_v.weight", x);
        std::vector<Row> keys;
        for (int h = 0; h < heads_kv_; ++h)
            keys.push_back(rope(norm(part(k, h * d_, d_), weights(b + "attn_k_norm.weight"))));
        for (Row& key : keys)
            key = as_cached(key);
        keys_[(size_t) layer].push_back(keys);
        values_[(size_t) layer].push_back(as_cached(v));
        Row out;
        for (int h = 0; h < heads_; ++h) {
            const Row q = rope(norm(part(qg, 2 * h * d_, d_), weights(b + "attn_q_norm.weight")));
            const int from = h / (heads_ / heads_kv_);
            Row score;
            for (const auto& past : keys_[(size_t) layer])
                score.push_back(std::inner_product(q.begin(), q.end(), past[(size_t) from].begin(), 0.0) /
                                std::sqrt((double) d_));
            const double top = *std::max_element(score.begin(), score.end());
            double sum = 0;
            for (double& y : score)
                sum += (y = std::exp(y - top));
            for (int i = 0; i < d_; ++i) {
                double o = 0;
                for (size_t p = 0; p < score.size(); ++p)
                    o += score[p] / sum * values_[(size_t) layer][p][(size_t) (from * d_ + i)];
                out.push_back(o * sigmoid(qg[(size_t) ((2 * h + 1) * d_ + i)]));
            }
        }
        return times(b + "attn_output.weight", out);
    }

    Row gated(const std::string& gate, const std::string& up, const std::string& down, const Row& x, int e) {
        Row g = times(gate, x, e);
        const Row u = times(up, x, e);
        for (size_t i = 0; i < g.size(); ++i)
            g[i] = silu(g[i]) * u[i];
        return times(down, g, e);
    }

    Row experts(const std::string& b, const Row& x) {
        Row score = times(b + "ffn_gate_inp.weight", x);
        std::vector<int> order(score.size());
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(),
                         [&](int l, int r) { return score[(size_t) l] > score[(size_t) r]; });
        double sum = 0;
        const double top = score[(size_t) order[0]];
        for (int j = 0; j < active_; ++j)
            sum += std::exp(score[(size_t) order[(size_t) j]] - top);
        Row y(x.size(), 0.0);
        for (int j = 0; j < active_; ++j) {
            const int e = order[(size_t) j];
            const Row o = gated(b + "ffn_gate_exps.weight", b + "ffn_up_exps.weight", b + "ffn_down_exps.weight", x, e);
            for (size_t i = 0; i < y.size(); ++i)
                y[i] += o[i] * std::exp(score[(size_t) e] - top) / sum;
        }
        if (f_.find(b + "ffn_gate_shexp.weight") == nullptr)
            return y;
        const double g = sigmoid(times(b + "ffn_gate_inp_shexp.weight", x)[0]);
        const Row o = gated(b + "ffn_gate_shexp.weight", b + "ffn_up_shexp.weight", b + "ffn_down_shexp.weight", x, 0);
        for (size_t i = 0; i < y.size(); ++i)
            y[i] += o[i] * g;
        return y;
    }

    guild::GgufFile f_;
    std::map<std::string, Row> cache_;
    int layers_ = 0, heads_ = 0, heads_kv_ = 0, d_ = 0, rot_ = 0, active_ = 0;
    int s_ = 0, h_k_ = 0, h_v_ = 0, conv_ = 0, pos_ = 0;
    double eps_ = 0, base_ = 0;
    std::vector<bool> recurrent_;
    std::vector<std::vector<Row>> history_;
    std::vector<Row> state_;
    std::vector<std::vector<std::vector<Row>>> keys_;
    std::vector<std::vector<Row>> values_;
};

} // namespace reference
