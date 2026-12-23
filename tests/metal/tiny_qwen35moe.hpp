// tests/metal/tiny_qwen35moe.hpp - a small random qwen35moe model as a GGUF file, for tests without a download.
//
// The tensors, names and metadata of the real models with small dimensions, so that llama.cpp loads the file too
// (its qwen35moe graph is what tests/metal/qwen35_reference.hpp was checked against).  The sizes Guild's runner fixes
// - 256 per attention head, 128 per delta-net head, a convolution of 4 - are the real ones, unless a test asks.
#pragma once

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <functional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace tiny {

class Writer;

struct Config {
    ggml_type weights = GGML_TYPE_F32; ///< the matrices; Q8_0 where a row is no whole number of its blocks
    ggml_type small = GGML_TYPE_F32;   ///< the norms and the delta net's vectors
    // No two widths are alike, and a delta net follows a full attention: a mix-up of either kind reaches the logits.
    int n_embd = 256, n_layer = 4, n_vocab = 384;
    int n_head = 4, n_head_kv = 2, h_k = 2, h_v = 4;
    int n_expert = 12, n_active = 4, n_ff = 128, n_ff_shared = 192; ///< n_ff_shared 0: no shared expert
    int state = 128, conv = 4, interval = 2, rot = 64; ///< Guild's runner wants n_layer to be a multiple of interval
    int draft_layers = 0;                              ///< NextN blocks behind the model's own layers
    std::vector<int32_t> recurrent;                    ///< a flag per layer, in place of the interval
    int context_length = 4096;
    double projection_gain = 1.0; ///< on what the per-head norms see: small values leave them to their epsilon
    int nan_token = -1;           ///< the token whose embedding is not a number
    uint32_t seed = 11;
    bool width_keys = true;             ///< write the optional feed-forward lengths
    bool vocabulary = true;             ///< write the tokenizer, and not only its end token
    int n_tokens = 0;                   ///< of the tokenizer; 0: n_vocab
    int end_token = 263;                ///< kImEnd
    std::function<void(Writer&)> extra; ///< more metadata, or another value for a key: Guild keeps the first it reads
};

constexpr int kHeadDim = 256;
constexpr float kEps = 1e-6f;
constexpr float kRopeBase = 10000000.0f;

class Writer {
public:
    void str(const std::string& key, const std::string& v) {
        begin(key, 8);
        text(kv_, v);
    }
    void u16(const std::string& key, uint16_t v) {
        begin(key, 2);
        raw(kv_, &v, 2);
    }
    void u32(const std::string& key, uint32_t v) {
        begin(key, 4);
        raw(kv_, &v, 4);
    }
    void i32(const std::string& key, int32_t v) {
        begin(key, 5);
        raw(kv_, &v, 4);
    }
    void f32(const std::string& key, float v) {
        begin(key, 6);
        raw(kv_, &v, 4);
    }
    void strs(const std::string& key, const std::vector<std::string>& v) {
        begin(key, 9);
        const uint32_t type = 8;
        const uint64_t n = v.size();
        raw(kv_, &type, 4);
        raw(kv_, &n, 8);
        for (const std::string& s : v)
            text(kv_, s);
    }
    void i32s(const std::string& key, const std::vector<int32_t>& v) {
        begin(key, 9);
        const uint32_t type = 5;
        const uint64_t n = v.size();
        raw(kv_, &type, 4);
        raw(kv_, &n, 8);
        raw(kv_, v.data(), v.size() * 4);
    }
    void bools(const std::string& key, const std::vector<int32_t>& v) {
        begin(key, 9);
        const uint32_t type = 7;
        const uint64_t n = v.size();
        raw(kv_, &type, 4);
        raw(kv_, &n, 8);
        for (int32_t b : v)
            kv_.push_back(b != 0 ? 1 : 0);
    }
    /// `shape` in GGUF order: the first dimension is the contiguous one
    void tensor(const std::string& name, const std::vector<int64_t>& shape, ggml_type type,
                const std::vector<float>& values) {
        int64_t rows = 1;
        for (size_t i = 1; i < shape.size(); ++i)
            rows *= shape[i];
        std::vector<uint8_t> bytes((size_t) (ggml_row_size(type, shape[0]) * rows));
        if (type == GGML_TYPE_F32)
            std::memcpy(bytes.data(), values.data(), bytes.size());
        else if (ggml_quantize_chunk(type, values.data(), bytes.data(), 0, rows, shape[0], nullptr) != bytes.size())
            throw std::runtime_error("tiny model: cannot quantize " + name);
        text(index_, name);
        const uint32_t dims = (uint32_t) shape.size(), id = (uint32_t) type;
        raw(index_, &dims, 4);
        for (int64_t d : shape)
            raw(index_, &d, 8);
        raw(index_, &id, 4);
        const uint64_t at = data_.size();
        raw(index_, &at, 8);
        data_.insert(data_.end(), bytes.begin(), bytes.end());
        data_.resize((data_.size() + 31) / 32 * 32, 0);
        ++n_tensors_;
    }
    uint64_t tensors() const {
        return n_tensors_;
    }
    void write(const std::string& path) const {
        std::vector<uint8_t> out;
        const uint32_t magic = 0x46554747u, version = 3;
        raw(out, &magic, 4);
        raw(out, &version, 4);
        raw(out, &n_tensors_, 8);
        raw(out, &n_kv_, 8);
        out.insert(out.end(), kv_.begin(), kv_.end());
        out.insert(out.end(), index_.begin(), index_.end());
        out.resize((out.size() + 31) / 32 * 32, 0);
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        f.write((const char*) out.data(), (std::streamsize) out.size());
        f.write((const char*) data_.data(), (std::streamsize) data_.size());
        if (!f)
            throw std::runtime_error("tiny model: cannot write " + path);
    }

private:
    static void raw(std::vector<uint8_t>& to, const void* p, size_t n) {
        to.insert(to.end(), (const uint8_t*) p, (const uint8_t*) p + n);
    }
    static void text(std::vector<uint8_t>& to, const std::string& s) {
        const uint64_t n = s.size();
        raw(to, &n, 8);
        raw(to, s.data(), s.size());
    }
    void begin(const std::string& key, uint32_t type) {
        text(kv_, key);
        raw(kv_, &type, 4);
        ++n_kv_;
    }
    std::vector<uint8_t> kv_, index_, data_;
    uint64_t n_kv_ = 0, n_tensors_ = 0;
};

constexpr int kImStart = 262, kImEnd = 263, kEndOfText = 264;

/// What the native renderer looks for in an Ornith template.
constexpr const char* kChatTemplate = "{# qwen #}<|im_start|>{{ render_content(message.content) }}<|im_end|>";

/// A byte-level vocabulary in the real one's format: 256 bytes, six merges, the chat markers, and filler to n_vocab.
inline void write_tokenizer(Writer& w, int n_vocab, const std::string& chat_template = kChatTemplate,
                            int end_token = kImEnd, const std::string& rules = "qwen35") {
    std::vector<std::string> tokens;
    std::vector<int32_t> types;
    const auto add = [&](const std::string& t, int32_t type) {
        tokens.push_back(t);
        types.push_back(type);
    };
    // GPT-2's printable stand-ins: bytes that are printable stand for themselves, the rest for U+0100 and up
    for (int b = 0, next = 256; b < 256; ++b) {
        const bool printable = (b >= 0x21 && b <= 0x7e) || (b >= 0xa1 && b <= 0xac) || b >= 0xae;
        const int cp = printable ? b : next++;
        add(cp < 0x80 ? std::string(1, (char) cp) : std::string{(char) (0xc0 | (cp >> 6)), (char) (0x80 | (cp & 0x3f))},
            1);
    }
    for (const char* t : {"th", "the", "er", "in", "on", "an"})
        add(t, 1);
    add("<|im_start|>", 3);
    add("<|im_end|>", 3);
    add("<|endoftext|>", 3);
    while ((int) tokens.size() < n_vocab)
        add("<filler " + std::to_string(tokens.size()) + ">", 5);
    w.str("tokenizer.ggml.model", "gpt2");
    w.str("tokenizer.ggml.pre", rules);
    w.strs("tokenizer.ggml.tokens", tokens);
    w.i32s("tokenizer.ggml.token_type", types);
    w.strs("tokenizer.ggml.merges", {"t h", "th e", "e r", "i n", "o n", "a n"});
    w.u32("tokenizer.ggml.eos_token_id", (uint32_t) end_token);
    if (!chat_template.empty())
        w.str("tokenizer.chat_template", chat_template);
}

inline void write_metadata(Writer& w, const Config& c) {
    const std::string a = "qwen35moe.";
    if (c.extra)
        c.extra(w);
    w.str("general.architecture", "qwen35moe");
    w.str("general.name", "tiny random qwen35moe");
    w.u32(a + "block_count", (uint32_t) (c.n_layer + c.draft_layers));
    if (c.draft_layers > 0)
        w.u32(a + "nextn_predict_layers", (uint32_t) c.draft_layers);
    w.u32(a + "context_length", (uint32_t) c.context_length);
    w.u32(a + "embedding_length", (uint32_t) c.n_embd);
    if (c.width_keys) {
        w.u32(a + "feed_forward_length", (uint32_t) c.n_ff);
        w.u32(a + "expert_feed_forward_length", (uint32_t) c.n_ff);
        w.u32(a + "expert_shared_feed_forward_length", (uint32_t) c.n_ff_shared);
    }
    w.u32(a + "expert_count", (uint32_t) c.n_expert);
    w.u32(a + "expert_used_count", (uint32_t) c.n_active);
    w.u32(a + "attention.head_count", (uint32_t) c.n_head);
    w.u32(a + "attention.head_count_kv", (uint32_t) c.n_head_kv);
    w.u32(a + "attention.key_length", kHeadDim);
    w.u32(a + "attention.value_length", kHeadDim);
    w.f32(a + "attention.layer_norm_rms_epsilon", kEps);
    w.u32(a + "full_attention_interval", (uint32_t) c.interval);
    if (!c.recurrent.empty()) { // as llama.cpp's converter writes them: an entry for the draft layers too
        std::vector<int32_t> flags = c.recurrent;
        flags.resize((size_t) (c.n_layer + c.draft_layers), 0);
        w.bools(a + "attention.recurrent_layers", flags);
    }
    w.u32(a + "rope.dimension_count", (uint32_t) c.rot);
    w.i32s(a + "rope.dimension_sections", {(c.rot / 2 + 2) / 3, (c.rot / 2 + 1) / 3, c.rot / 2 / 3, 0});
    w.f32(a + "rope.freq_base", kRopeBase);
    w.u32(a + "ssm.conv_kernel", (uint32_t) c.conv);
    w.u32(a + "ssm.state_size", (uint32_t) c.state);
    w.u32(a + "ssm.group_count", (uint32_t) c.h_k);
    w.u32(a + "ssm.time_step_rank", (uint32_t) c.h_v);
    w.u32(a + "ssm.inner_size", (uint32_t) (c.h_v * c.state));
    w.u32(a + "vocab_size", (uint32_t) c.n_vocab);
    if (c.vocabulary)
        write_tokenizer(w, c.n_tokens != 0 ? c.n_tokens : c.n_vocab, kChatTemplate, c.end_token);
    else
        w.u32("tokenizer.ggml.eos_token_id", (uint32_t) c.end_token);
}

/// The tensors, dealt out to the files in turn.
inline void write_tensors(std::vector<Writer>& files, const Config& c) {
    std::mt19937 bits(c.seed);
    const auto fill = [&](size_t n, double lo, double hi) {
        std::vector<float> v(n);
        for (float& x : v)
            x = (float) (lo + (hi - lo) * ((double) bits() + 0.5) / 4294967296.0);
        return v;
    };
    size_t turn = 0;
    const auto put = [&](const std::string& name, const std::vector<int64_t>& shape, ggml_type type,
                         const std::vector<float>& values) {
        files[turn++ % files.size()].tensor(name, shape, type, values);
    };
    const int64_t E = c.n_embd, gated = c.h_v * c.state, channels = 2 * c.h_k * c.state + gated;
    const auto matrix = [&](const std::string& name, const std::vector<int64_t>& shape, double gain = 1.0) {
        size_t n = 1;
        for (int64_t d : shape)
            n *= (size_t) d;
        const double most =
            gain * std::sqrt(3.0 / (double) shape[0]); // outputs about as large as the inputs, times gain
        std::vector<float> v = fill(n, -most, most);
        if (name == "token_embd.weight" && c.nan_token >= 0)
            std::fill_n(v.begin() + (std::ptrdiff_t) c.nan_token * E, E, NAN);
        put(name, shape, shape[0] % ggml_blck_size(c.weights) == 0 ? c.weights : GGML_TYPE_Q8_0, v);
    };
    const auto vector = [&](const std::string& name, int64_t n, double lo, double hi) {
        put(name, {n}, c.small, fill((size_t) n, lo, hi));
    };
    matrix("token_embd.weight", {E, c.n_vocab}, 16.0);
    for (int i = 0; i < c.n_layer + c.draft_layers; ++i) {
        const std::string b = "blk." + std::to_string(i) + ".";
        vector(b + "attn_norm.weight", E, 0.6, 1.4);
        const bool delta = c.recurrent.empty() ? (i + 1) % c.interval != 0
                                               : (size_t) i < c.recurrent.size() && c.recurrent[(size_t) i] != 0;
        if (delta) {
            matrix(b + "attn_qkv.weight", {E, channels}, c.projection_gain);
            matrix(b + "attn_gate.weight", {E, gated});
            put(b + "ssm_conv1d.weight", {c.conv, channels}, GGML_TYPE_F32,
                fill((size_t) (c.conv * channels), -1.0, 1.0));
            vector(b + "ssm_dt.bias", c.h_v, -4.0, 0.5);
            vector(b + "ssm_a", c.h_v, -3.0, -0.3);
            matrix(b + "ssm_beta.weight", {E, c.h_v});
            matrix(b + "ssm_alpha.weight", {E, c.h_v});
            vector(b + "ssm_norm.weight", c.state, 0.6, 1.4);
            matrix(b + "ssm_out.weight", {gated, E});
        } else {
            matrix(b + "attn_q.weight", {E, 2 * c.n_head * kHeadDim}, c.projection_gain);
            matrix(b + "attn_k.weight", {E, c.n_head_kv * kHeadDim}, c.projection_gain);
            matrix(b + "attn_v.weight", {E, c.n_head_kv * kHeadDim});
            matrix(b + "attn_output.weight", {c.n_head * kHeadDim, E});
            vector(b + "attn_q_norm.weight", kHeadDim, 0.6, 1.4);
            vector(b + "attn_k_norm.weight", kHeadDim, 0.6, 1.4);
        }
        vector(b + "post_attention_norm.weight", E, 0.6, 1.4);
        matrix(b + "ffn_gate_inp.weight", {E, c.n_expert}, 2.0);
        matrix(b + "ffn_gate_exps.weight", {E, c.n_ff, c.n_expert});
        matrix(b + "ffn_up_exps.weight", {E, c.n_ff, c.n_expert});
        matrix(b + "ffn_down_exps.weight", {c.n_ff, E, c.n_expert});
        if (c.n_ff_shared == 0)
            continue;
        matrix(b + "ffn_gate_inp_shexp.weight", {E, 1});
        matrix(b + "ffn_gate_shexp.weight", {E, c.n_ff_shared});
        matrix(b + "ffn_up_shexp.weight", {E, c.n_ff_shared});
        matrix(b + "ffn_down_shexp.weight", {c.n_ff_shared, E});
    }
    vector("output_norm.weight", E, 0.6, 1.4);
    matrix("output.weight", {E, c.n_vocab}, 4.0);
}

inline void write_model(const std::string& path, const Config& c) {
    std::vector<Writer> files(1);
    write_metadata(files[0], c);
    write_tensors(files, c);
    files[0].write(path);
}

/// The same model as two files, <prefix>-00001-of-00002.gguf and its sibling.  Returns the first one's path.
inline std::string write_split_model(const std::string& prefix, const Config& c) {
    std::vector<Writer> files(2);
    write_metadata(files[0], c);
    write_tensors(files, c);
    const auto path = [&](int i) { return prefix + "-0000" + std::to_string(i + 1) + "-of-00002.gguf"; };
    for (int i = 0; i < 2; ++i) {
        Writer& f = files[(size_t) i];
        f.u16("split.no", (uint16_t) i);
        f.u16("split.count", 2);
        f.i32("split.tensors.count", (int32_t) (files[0].tensors() + files[1].tensors()));
        f.write(path(i));
    }
    return path(0);
}

/// Token ids for a test prompt
inline std::vector<int32_t> prompt(int n, int n_vocab, uint32_t seed = 3) {
    std::mt19937 bits(seed);
    std::vector<int32_t> ids((size_t) n);
    for (int32_t& id : ids)
        id = (int32_t) (bits() % (uint32_t) n_vocab);
    return ids;
}

} // namespace tiny
