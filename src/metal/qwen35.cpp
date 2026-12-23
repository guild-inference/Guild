// src/metal/qwen35.cpp - see include/guild/metal/qwen35.hpp.
//
// A forward pass is one ordered run of commands per window of tokens.  Dispatches between two barriers run at the same
// time; each barrier below stands where a dispatch reads what an earlier one wrote.
#include "guild/metal/qwen35.hpp"
#include "guild/artifact/dequant.hpp"
#include "guild/artifact/gguf_reader.hpp"
#include "guild/metal/device.hpp"
#include "kernels/args.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <sys/mman.h>
#include <unistd.h>

namespace guild::metal {

using namespace guild_mtl;

// the layout both compilers must agree on (kernels/args.h)
static_assert(sizeof(MvArgs) == 32 && sizeof(EmbedArgs) == 8 && sizeof(NormArgs) == 8 && sizeof(GdnArgs) == 24 &&
              sizeof(AttnArgs) == 32 && sizeof(RouteArgs) == 8 && sizeof(CombineArgs) == 16 &&
              sizeof(ExpertRun) == 16 && sizeof(RunArgs) == 16 && sizeof(SplitArgs) == 8);

namespace {

// kernels/matvec.metal: a threadgroup of four SIMD groups computes sixteen rows
constexpr uint32_t kMvThreads = 128, kMvRows = 16;
// kernels/matmul.metal: outputs and tokens of a threadgroup of the dense products, the threads of any, the inputs taken
// at a time, a run's most rows, and the bytes a threadgroup works in
constexpr uint32_t kMmTile = 64, kMmThreads = 128, kMmDepth = 32, kRunRows = 32, kMmScratch = 16 << 10,
                   kMmExpertScratch = 20 << 10;
// From this many tokens on a window goes through them.  Measured on an M6 with Ornith's Q4_K_M file and a real text,
// for whole windows: with the dense products batched, 4 tokens took 43 ms instead of 41, and 8 took 58 instead of 71.
// With the experts' grouped as well, 16 took 100 instead of 91, 32 took 140 instead of 145, and 128 took 308 instead of
// 540.
constexpr uint32_t kMmTokens = 8, kMmExpertTokens = 32;
// The tokens a window takes when the caller does not say.  1024 were 6% faster than 512 a token, for twice the memory.
constexpr int kBatchedWindow = 512, kPlainWindow = 64;
// kernels/layer.metal
constexpr uint32_t kLane = 32, kStepGroups = 4, kAttnThreads = 512, kAttnScratch = 16 * 65 * 16, kHeadDim = 256,
                   kMaxExperts = 1024;

/// The kernels' name of a weight format, or nullptr for one they cannot read.
const char* format_name(uint32_t type) {
    switch (type) {
    case 0: return "f32";
    case 1: return "f16";
    case 2: return "q4_0";
    case 3: return "q4_1";
    case 6: return "q5_0";
    case 7: return "q5_1";
    case 8: return "q8_0";
    case 10: return "q2_k";
    case 11: return "q3_k";
    case 12: return "q4_k";
    case 13: return "q5_k";
    case 14: return "q6_k";
    case 20: return "iq4_nl";
    case 23: return "iq4_xs";
    case 30: return "bf16";
    case 42: return "q2_0";
    default: return nullptr;
    }
}

/// Locks a model's mapped files in memory, a part at a time, after reading what is not there yet.
///
/// The GPU would do both by itself.  But it fetches a file page by page: on an M6 with 32 GiB, where Ornith's 20 GiB
/// first push other programs out, it could start after 8.1 s when the file was read and locked here and after 11.3 s
/// when it was not.  And while those programs fetched their memory back, macOS now and then took the GPU's: with
/// nothing else holding the file it was gone, and a token took 2.7 to 12.5 s.
class Hold {
public:
    explicit Hold(const GgufModel& model) : model_(model) {
    }
    ~Hold() {
        release();
    }
    Hold(const Hold&) = delete;
    Hold& operator=(const Hold&) = delete;

    bool in_memory() const {
        for (size_t s = 0; s < model_.size(); ++s)
            for (uint64_t at = 0; at < model_.shard(s).file_size(); at += kPiece)
                if (!in_memory(model_.shard(s), at))
                    return false;
        return true;
    }
    /// Locks the next 256 MiB.  Whether there is more to lock, and the system lets it.
    bool more() {
        for (int i = 0; i < 16 && shard_ < model_.size() && !refused_; ++i) {
            const GgufFile& f = model_.shard(shard_);
            if (!in_memory(f, at_) && !read(f, at_))
                throw std::runtime_error("cannot read " + f.path());
            refused_ = mlock(f.mapping() + at_, piece(f, at_)) != 0;
            if (!refused_ && (at_ += piece(f, at_)) == f.file_size()) {
                ++shard_;
                at_ = 0;
            }
        }
        return shard_ < model_.size() && !refused_;
    }
    void release() {
        for (size_t s = 0; s < std::min(shard_ + 1, model_.size()); ++s) {
            const uint64_t bytes = s < shard_ ? model_.shard(s).file_size() : at_;
            if (bytes != 0)
                munlock(model_.shard(s).mapping(), bytes);
        }
        shard_ = at_ = 0;
        refused_ = false;
    }

private:
    static constexpr uint64_t kPiece = 16 << 20;

    static uint64_t piece(const GgufFile& f, uint64_t at) {
        return std::min(kPiece, f.file_size() - at);
    }
    static bool in_memory(const GgufFile& f, uint64_t at) {
        const uint64_t page = (uint64_t) getpagesize(), n = piece(f, at);
        std::vector<char> state((n + page - 1) / page);
        return mincore((void*) (f.mapping() + at), n, state.data()) == 0 &&
               std::all_of(state.begin(), state.end(), [](char s) { return (s & MINCORE_INCORE) != 0; });
    }
    static bool read(const GgufFile& f, uint64_t at) {
        const int fd = ::open(f.path().c_str(), O_RDONLY);
        if (fd < 0)
            return false;
        std::vector<char> bytes(piece(f, at));
        const ssize_t n = ::pread(fd, bytes.data(), bytes.size(), (off_t) at);
        ::close(fd);
        return n == (ssize_t) bytes.size();
    }

    const GgufModel& model_;
    size_t shard_ = 0; ///< the files before this one are locked whole, and this one up to at_
    uint64_t at_ = 0;
    bool refused_ = false;
};

/// What matrices are multiplied with, `n` floats a row, and the same split into halves for the batched products
/// (Impl::split).
struct Input {
    Slice x, halves;
    uint32_t n = 0;
};

/// A matrix in the mapped file: n_out rows of n_in weights, one such matrix per expert for the routed ones.
struct Matrix {
    Slice data;
    uint32_t n_in = 0, n_out = 0, row_bytes = 0;
    uint64_t expert_bytes = 0;
    Pipeline mul, mul_many; ///< matrix-vector, and batched (empty where the GPU has no fast one)
};

struct Layer {
    Slice attn_norm, ffn_norm;
    // delta net
    Matrix qkv, gate, alpha, beta, out;
    Slice conv, dt, a, gdn_norm;
    Slice conv_state, state, conv_saved, state_saved;
    // attention
    Matrix q, k, v, attn_out;
    Slice q_norm, k_norm;
    Slice k_cache, v_cache;
    // experts
    Matrix router, gate_exps, up_exps, down_exps;
    Matrix shared_gate, shared_up, shared_down, shared_router;
};

} // namespace

struct Qwen35Engine::Impl {
    Qwen35Geometry g;
    Qwen35Options opt;
    // Destroyed in reverse order: the device lets go of the mapped files before they are unmapped.
    std::unique_ptr<GgufModel> gguf;
    std::unique_ptr<Hold> hold; // the device's thread uses it
    std::unique_ptr<Device> device;

    struct View {
        size_t shard;
        uint64_t begin, end; // file offsets
        Slice slice;
    };
    std::vector<View> views;

    Matrix embed, head;
    Slice output_norm;
    std::vector<Layer> layers;

    struct {
        Pipeline embed_rows, rms_norm, add_rms_norm, silu_mul, gdn_conv, gdn_conv_commit, gdn_gates, gdn_step, gdn_out,
            attn_query, attn_append, attn_heads, moe_route, moe_combine, expert_runs, split_rows;
    } p;

    // activations, a row per token of the window (per token and expert slot for the experts')
    Slice ids, turn, h, r, logits;
    Slice qkv, z, alpha, beta, mixed;
    Slice qg, query, key, value;
    Slice router, chosen, weight, eg, eu, ed, sg, su, sd, s_gate;
    Input n, stepped, attended, eh, sh; // the normed hidden state, and what the layers' last matrices take
    Slice order, runs, run_counts;      // the experts' rows grouped by expert (kernels/matmul.metal)

    int64_t pos = 0, saved_pos = -1;
    int last_rows = 0;
    uint64_t weights = 0, kv = 0, state = 0;
    double gpu_ms = 0;

    // ---- loading ----

    [[noreturn]] static void fail(const std::string& what) {
        throw std::runtime_error("metal: " + what);
    }

    const MetaValue* meta(const std::string& key) const {
        const GgufFile& f = gguf->meta();
        const std::string arch = f.get("general.architecture")->s;
        const MetaValue* v = f.get(arch + "." + key);
        return v != nullptr ? v : f.get("qwen35moe." + key);
    }
    int64_t integer(const std::string& key, int64_t fallback) const {
        const MetaValue* v = meta(key);
        return v != nullptr && v->is_num() ? (int64_t) v->num() : fallback;
    }
    int64_t required(const std::string& key) const {
        const MetaValue* v = meta(key);
        if (v == nullptr || !v->is_num() || v->num() <= 0)
            fail("the model has no " + key);
        return (int64_t) v->num();
    }

    const TensorInfo& tensor(const std::string& name, size_t& shard) const {
        const TensorInfo* t = gguf->find(name, &shard);
        if (t == nullptr)
            fail("the model has no tensor " + name);
        if (!gguf->in_bounds(*t, shard))
            fail("tensor " + name + " (" + t->type_name() + ") does not fit its file");
        return *t;
    }

    void read_geometry() {
        size_t s = 0;
        const TensorInfo& e = tensor("token_embd.weight", s);
        g.n_layers = required("block_count") - integer("nextn_predict_layers", 0);
        g.n_embd = required("embedding_length");
        g.n_vocab = e.shape.size() == 2 ? (int64_t) e.shape[1] : 0;
        g.context_length = integer("context_length", 262144);
        g.n_head = required("attention.head_count");
        g.n_head_kv = required("attention.head_count_kv");
        g.head_dim = integer("attention.key_length", g.n_embd / g.n_head);
        g.n_rot = integer("rope.dimension_count", g.head_dim / 4);
        g.n_expert = required("expert_count");
        g.n_active = required("expert_used_count");
        // The feed-forward widths come from the tensors: their keys are optional, and readers differ on what a missing
        // one means.  matrix() then holds every layer to the first one's.
        const TensorInfo& gate = tensor("blk.0.ffn_gate_exps.weight", s);
        const TensorInfo* shared = gguf->find("blk.0.ffn_gate_shexp.weight");
        g.n_ff = gate.shape.size() == 3 ? (int64_t) gate.shape[1] : 0;
        g.n_ff_shared = shared != nullptr && shared->shape.size() == 2 ? (int64_t) shared->shape[1] : 0;
        g.gdn_dim = integer("ssm.state_size", 128);
        g.gdn_h_k = integer("ssm.group_count", 16);
        g.gdn_h_v = integer("ssm.time_step_rank", 32);
        g.d_conv = integer("ssm.conv_kernel", 4);
        const MetaValue* eps = meta("attention.layer_norm_rms_epsilon");
        g.eps = eps != nullptr ? (float) eps->num() : 1e-6f;
        const MetaValue* base = meta("rope.freq_base");
        g.rope_base = base != nullptr ? base->num() : 10000000.0;
        const MetaValue* scaling = meta("rope.scaling.type");
        if (scaling != nullptr && !scaling->s.empty() && scaling->s != "none")
            fail("RoPE scaling '" + scaling->s + "' is not supported");
        const MetaValue* expert_scale = meta("expert_weights_scale");
        if (expert_scale != nullptr && expert_scale->num() != 0.0 && expert_scale->num() != 1.0)
            fail("a scale on the expert weights is not supported");

        const auto multiple = [](int64_t v, int64_t of) { return v > 0 && v % of == 0; };
        if (g.n_layers <= 0 || !multiple(g.n_embd, 16) || g.n_vocab <= 0 || !multiple(g.n_head, g.n_head_kv) ||
            g.head_dim != kHeadDim || !multiple(g.n_rot, 2) || g.n_rot > g.head_dim || g.n_active <= 0 ||
            g.n_active > g.n_expert || g.n_expert > kMaxExperts || !multiple(g.n_ff, 16) ||
            (g.n_ff_shared != 0 && !multiple(g.n_ff_shared, 16)) || !multiple(g.gdn_dim, 16) || g.gdn_dim > 512 ||
            !multiple(g.gdn_h_v, g.gdn_h_k) || g.d_conv < 1 || g.d_conv > 8)
            fail("the model's dimensions are outside what the kernels take");

        // which layers are recurrent: a flag per layer, or every layer but each interval-th
        const MetaValue* flags = meta("attention.recurrent_layers");
        const int64_t interval = integer("full_attention_interval", 4);
        const bool listed = flags != nullptr && flags->type == MetaType::ARRAY;
        if (listed && (int64_t) flags->items.size() < g.n_layers) // the reader keeps an array's first 64 elements
            fail("attention.recurrent_layers does not cover the model's layers");
        for (int64_t i = 0; i < g.n_layers; ++i) {
            if (listed)
                g.recurrent.push_back(flags->items[(size_t) i].u != 0);
            else
                g.recurrent.push_back(interval > 0 && (i + 1) % interval != 0);
        }
    }

    /// Wraps the mapped shards for the GPU: one view each, or, past the largest buffer Metal makes, several that
    /// overlap by the largest tensor, so that every tensor lies whole in one of them.
    void wrap_shards() {
        const uint64_t page = (uint64_t) getpagesize(), most = device->info().max_buffer_bytes;
        const uint64_t limit = (opt.largest_view != 0 ? std::min(opt.largest_view, most) : most) / page * page;
        std::string err;
        for (size_t s = 0; s < gguf->size(); ++s) {
            const GgufFile& f = gguf->shard(s);
            uint64_t largest = 0;
            for (const TensorInfo& t : f.tensors())
                largest = std::max(largest, tensor_payload_bytes(t));
            if (f.tensors().empty())
                continue; // a metadata-only first shard
            const uint64_t end = (f.file_size() + page - 1) / page * page, overlap = (largest / page + 2) * page;
            if (end > limit && overlap >= limit)
                fail("a tensor of " + f.path() + " is larger than Metal's largest buffer");
            for (uint64_t at = f.data_start() / page * page;;) {
                const uint64_t n = std::min(limit, end - at);
                Slice view = device->wrap(f.mapping() + at, n, "weights", err);
                if (!view)
                    throw std::runtime_error(err);
                views.push_back({s, at, at + n, view});
                if (at + n >= end)
                    break;
                at += limit - overlap;
            }
        }
    }

    Slice locate(const TensorInfo& t, size_t shard) {
        const uint64_t begin = gguf->shard(shard).data_start() + t.offset, bytes = tensor_payload_bytes(t);
        for (const View& v : views)
            if (v.shard == shard && begin >= v.begin && begin + bytes <= v.end)
                return v.slice.from(begin - v.begin, bytes);
        fail("tensor " + t.name + " lies in no view of its file");
    }

    Pipeline pipeline(const std::string& name, bool expert_ids = false) {
        std::string err;
        const Pipeline out = device->pipeline(name, err, expert_ids);
        if (!out)
            throw std::runtime_error(err);
        return out;
    }

    Matrix matrix(const std::string& name, int64_t n_in, int64_t n_out, int64_t experts = 0) {
        size_t shard = 0;
        const TensorInfo& t = tensor(name, shard);
        std::vector<uint64_t> want{(uint64_t) n_in, (uint64_t) n_out};
        if (experts != 0)
            want.push_back((uint64_t) experts);
        std::vector<uint64_t> got = t.shape;
        while (got.size() < want.size())
            got.push_back(1); // a one-row matrix may be stored as a vector
        if (got != want)
            fail("tensor " + name + " has an unexpected shape");
        const char* format = format_name(t.type);
        int elems = 0, bytes = 0;
        if (format == nullptr || !block_geometry(t.type, elems, bytes))
            fail("tensor " + name + " is " + t.type_name() + ", which the Metal kernels do not read yet");
        Matrix m;
        m.data = locate(t, shard);
        m.n_in = (uint32_t) n_in;
        m.n_out = (uint32_t) n_out;
        m.row_bytes = (uint32_t) (n_in / elems * bytes);
        m.expert_bytes = (uint64_t) m.row_bytes * (uint64_t) n_out;
        m.mul = pipeline(std::string("mul_mv_") + format, experts != 0);
        if (device->has_fast_matmul() && n_in % kMmDepth == 0)
            m.mul_many = pipeline(std::string(experts != 0 ? "mul_mm_experts_" : "mul_mm_") + format);
        weights += m.data.bytes;
        return m;
    }

    /// A small tensor as floats: in place when the file has them, else converted.
    Slice floats(const std::string& name, int64_t count) {
        size_t shard = 0;
        const TensorInfo& t = tensor(name, shard);
        if ((int64_t) t.elements() != count)
            fail("tensor " + name + " has an unexpected size");
        const Slice raw = locate(t, shard);
        weights += raw.bytes;
        if (t.type == 0)
            return raw;
        const Slice out = memory((uint64_t) count * 4, name.c_str());
        if (t.type == 1)
            dequantize_f16(raw.cpu, out.as<float>(), (int) count);
        else if (t.type == 30)
            dequantize_bf16(raw.cpu, out.as<float>(), (int) count);
        else
            fail("tensor " + name + " is " + t.type_name() + ", expected floats");
        return out;
    }

    Slice memory(uint64_t bytes, const char* label) {
        std::string err;
        const Slice s = device->allocate(bytes, label, err);
        if (!s)
            throw std::runtime_error(err);
        return s;
    }

    void load_layers() {
        const int64_t E = g.n_embd, S = g.gdn_dim, V = g.gdn_h_v, C = g.conv_channels(), D = g.head_dim;
        for (int64_t i = 0; i < g.n_layers; ++i) {
            const std::string b = "blk." + std::to_string(i) + ".";
            Layer l;
            l.attn_norm = floats(b + "attn_norm.weight", E);
            l.ffn_norm = floats(b + "post_attention_norm.weight", E);
            if (g.recurrent[(size_t) i]) {
                l.qkv = matrix(b + "attn_qkv.weight", E, C);
                l.gate = matrix(b + "attn_gate.weight", E, V * S);
                l.alpha = matrix(b + "ssm_alpha.weight", E, V);
                l.beta = matrix(b + "ssm_beta.weight", E, V);
                l.out = matrix(b + "ssm_out.weight", V * S, E);
                l.conv = floats(b + "ssm_conv1d.weight", C * g.d_conv);
                l.dt = floats(b + "ssm_dt.bias", V);
                l.a = floats(b + "ssm_a", V);
                l.gdn_norm = floats(b + "ssm_norm.weight", S);
                const uint64_t conv = (uint64_t) std::max<int64_t>(1, g.d_conv - 1) * C * 4,
                               rec = (uint64_t) V * S * S * 4;
                l.conv_state = memory(conv, "convolution state");
                l.state = memory(rec, "recurrent state");
                l.conv_saved = memory(conv, "convolution snapshot");
                l.state_saved = memory(rec, "recurrent snapshot");
                state += 2 * (conv + rec);
            } else {
                l.q = matrix(b + "attn_q.weight", E, 2 * g.n_head * D);
                l.k = matrix(b + "attn_k.weight", E, g.n_head_kv * D);
                l.v = matrix(b + "attn_v.weight", E, g.n_head_kv * D);
                l.attn_out = matrix(b + "attn_output.weight", g.n_head * D, E);
                l.q_norm = floats(b + "attn_q_norm.weight", D);
                l.k_norm = floats(b + "attn_k_norm.weight", D);
                const uint64_t half_cache = (uint64_t) g.n_head_kv * opt.max_context * D * 2;
                l.k_cache = memory(half_cache, "key cache");
                l.v_cache = memory(half_cache, "value cache");
                kv += 2 * half_cache;
            }
            l.router = matrix(b + "ffn_gate_inp.weight", E, g.n_expert);
            l.gate_exps = matrix(b + "ffn_gate_exps.weight", E, g.n_ff, g.n_expert);
            l.up_exps = matrix(b + "ffn_up_exps.weight", E, g.n_ff, g.n_expert);
            l.down_exps = matrix(b + "ffn_down_exps.weight", g.n_ff, E, g.n_expert);
            if (g.n_ff_shared != 0) {
                l.shared_router = matrix(b + "ffn_gate_inp_shexp.weight", E, 1);
                l.shared_gate = matrix(b + "ffn_gate_shexp.weight", E, g.n_ff_shared);
                l.shared_up = matrix(b + "ffn_up_shexp.weight", E, g.n_ff_shared);
                l.shared_down = matrix(b + "ffn_down_shexp.weight", g.n_ff_shared, E);
            }
            layers.push_back(std::move(l));
        }
    }

    void allocate_activations() {
        const uint64_t W = (uint64_t) opt.window, K = (uint64_t) g.n_active, E = (uint64_t) g.n_embd;
        const uint64_t gated = (uint64_t) (g.gdn_h_v * g.gdn_dim), heads = (uint64_t) (g.n_head * g.head_dim);
        const uint64_t kv_row = (uint64_t) (g.n_head_kv * g.head_dim),
                       shared = (uint64_t) std::max<int64_t>(4, g.n_ff_shared);
        const auto rows = [&](uint64_t n, const char* label) { return memory(n * 4, label); };
        // the halves of `n` inputs a row, unless no batched product reads them
        const auto halves = [&](uint64_t count, uint64_t n) {
            return batched((uint32_t) n, kMmTokens) ? memory(count * split_stride((uint32_t) n) * 2, "halves")
                                                    : Slice{};
        };
        const auto input = [&](uint64_t count, uint64_t n, const char* label) {
            return Input{rows(count * n, label), halves(count, n), (uint32_t) n};
        };
        ids = rows(W, "token ids");
        turn = rows(W * (uint64_t) g.n_rot, "RoPE angles"); // cos and sin of n_rot / 2 pairs
        h = rows(W * E, "hidden");
        n = input(W, E, "normed");
        r = rows(W * E, "residual");
        logits = rows((uint64_t) g.n_vocab, "logits");
        qkv = rows(W * (uint64_t) g.conv_channels(), "delta net qkv");
        mixed = rows(W * (uint64_t) g.conv_channels(), "delta net mixed");
        z = rows(W * gated, "delta net gate");
        stepped = input(W, gated, "delta net output");
        alpha = rows(W * (uint64_t) g.gdn_h_v, "delta net alpha");
        beta = rows(W * (uint64_t) g.gdn_h_v, "delta net beta");
        qg = rows(W * 2 * heads, "queries and gates");
        query = rows(W * heads, "queries");
        attended = input(W, heads, "attention output");
        key = rows(W * kv_row, "keys");
        value = rows(W * kv_row, "values");
        router = rows(W * (uint64_t) g.n_expert, "router");
        chosen = rows(W * K, "expert ids");
        weight = rows(W * K, "expert weights");
        eg = rows(W * K * (uint64_t) g.n_ff, "expert gate");
        eu = rows(W * K * (uint64_t) g.n_ff, "expert up");
        eh = input(W * K, (uint64_t) g.n_ff, "expert hidden");
        ed = rows(W * K * E, "expert output");
        sg = rows(W * shared, "shared gate");
        su = rows(W * shared, "shared up");
        sh = input(W, shared, "shared hidden");
        sd = rows(W * E, "shared output");
        s_gate = rows(W, "shared weight");
        order = rows(W * K, "expert order");
        runs = memory(((uint64_t) g.n_expert + W * K / kRunRows) * sizeof(ExpertRun), "expert runs");
        run_counts = rows(6, "expert run counts");
    }

    /// Whether everything fits what Metal keeps resident.  The GPU cannot page: past that, commands fail in mid-token.
    void check_memory() const {
        uint64_t file = 0;
        for (size_t s = 0; s < gguf->size(); ++s)
            file += gguf->shard(s).file_size() - gguf->shard(s).data_start();
        int64_t recurrent = std::count(g.recurrent.begin(), g.recurrent.end(), true);
        const uint64_t cache = (uint64_t) (g.n_layers - recurrent) * 4 * g.n_head_kv * opt.max_context * g.head_dim;
        const uint64_t limit = device->info().working_set_bytes;
        if (file + cache <= limit)
            return;
        char text[256];
        std::snprintf(text, sizeof text,
                      "the model (%.1f GiB) and its K/V cache for %lld tokens (%.1f GiB) exceed the %.1f GiB this GPU "
                      "can use; try a shorter context or a smaller quantization",
                      (double) file / (1ull << 30), (long long) opt.max_context, (double) cache / (1ull << 30),
                      (double) limit / (1ull << 30));
        fail(text);
    }

    void load(const std::string& path) {
        std::string err;
        gguf = std::make_unique<GgufModel>(GgufModel::open(path));
        if (!qwen35_is_model(gguf->meta()))
            fail(path + " is not a qwen35moe model");
        read_geometry();
        opt.max_context = std::min(opt.max_context, g.context_length);
        device = Device::open(err);
        if (!device)
            throw std::runtime_error(err);
        if (opt.window <= 0)
            opt.window = device->has_fast_matmul() ? kBatchedWindow : kPlainWindow;
        opt.window = (int) std::min<int64_t>(opt.window, opt.max_context);
        check_memory();
        wrap_shards();

        embed = matrix("token_embd.weight", g.n_embd, g.n_vocab);
        size_t shard = 0;
        p.embed_rows = pipeline(std::string("embed_rows_") + format_name(tensor("token_embd.weight", shard).type));
        head = matrix("output.weight", g.n_embd, g.n_vocab);
        output_norm = floats("output_norm.weight", g.n_embd);
        load_layers();
        allocate_activations();
        p.rms_norm = pipeline("rms_norm");
        p.add_rms_norm = pipeline("add_rms_norm");
        p.silu_mul = pipeline("silu_mul");
        p.gdn_conv = pipeline("gdn_conv");
        p.gdn_conv_commit = pipeline("gdn_conv_commit");
        p.gdn_gates = pipeline("gdn_gates");
        p.gdn_step = pipeline("gdn_step");
        p.gdn_out = pipeline("gdn_out");
        p.attn_query = pipeline("attn_query");
        p.attn_append = pipeline("attn_append");
        p.attn_heads = pipeline(heads_at_once() == 2 ? "attn_heads_2" : "attn_heads_1");
        p.moe_route = pipeline("moe_route");
        p.moe_combine = pipeline("moe_combine");
        if (device->has_fast_matmul()) {
            p.expert_runs = pipeline("expert_runs");
            p.split_rows = pipeline("split_rows");
        }
        // What is in memory already the GPU has within a second, and it is locked while the first tokens are computed.
        hold = std::make_unique<Hold>(*gguf);
        for (bool more = !hold->in_memory(); more;)
            more = hold->more();
        device->keep_resident(opt.keep_seconds, [this](bool in_use) {
            try {
                if (in_use)
                    return hold->more();
                hold->release();
            } catch (const std::exception&) { // not in memory and not readable: the GPU will say so
            }
            return false;
        });
    }

    /// Query heads the attention kernel takes together: they must share a key/value head.
    uint32_t heads_at_once() const {
        return g.n_head / g.n_head_kv % 2 == 0 ? 2 : 1;
    }

    /// Whole SIMD groups, as many as the attention kernel may have.
    uint32_t attn_threads() const {
        return std::min(kAttnThreads, p.attn_heads.max_threads / kLane * kLane);
    }

    // ---- the forward pass ----

    /// Whether products with `rows` rows of `n` inputs are batched.  Their input is split first.
    bool batched(uint32_t n, uint32_t rows) const {
        return device->has_fast_matmul() && n % kMmDepth == 0 && rows >= kMmTokens;
    }
    /// The halves of the first `rows` rows of x, for the products after the next barrier.
    void split(Commands& c, const Input& x, uint32_t rows) {
        c.groups(p.split_rows, rows, 1, kLane, SplitArgs{x.n, x.n}, x.x, x.halves);
    }
    void multiply(Commands& c, const Matrix& m, const Input& x, const Slice& y, uint32_t rows) {
        if (batched(m.n_in, rows)) {
            const MvArgs a{m.n_in, m.n_out, m.row_bytes, rows, split_stride(m.n_in), m.n_out, 0};
            c.groups(m.mul_many, (m.n_out + kMmTile - 1) / kMmTile, (rows + kMmTile - 1) / kMmTile, kMmThreads, a,
                     m.data, x.halves, y, Scratch{kMmScratch});
            return;
        }
        const MvArgs a{m.n_in, m.n_out, m.row_bytes, 1, m.n_in, m.n_out, 0};
        c.groups(m.mul, (m.n_out + kMvRows - 1) / kMvRows, rows, kMvThreads, a, m.data, x.x, y);
    }
    /// Whether a window's experts go through the batched products, which need the rows grouped by expert first.
    bool grouped(uint32_t T) const {
        return T >= kMmExpertTokens && batched(n.n, T) && batched(eh.n, T);
    }
    /// One row per token and expert slot; `x_div` rows in a row read the same row of x.
    void multiply_experts(Commands& c, const Matrix& m, const Input& x, uint32_t x_div, const Slice& y, uint32_t rows,
                          bool by_expert) {
        MvArgs a{m.n_in, m.n_out, m.row_bytes, x_div, m.n_in, m.n_out, m.expert_bytes};
        if (by_expert) {
            a.x_stride = split_stride(m.n_in);
            const bool wide = m.n_out == (uint32_t) g.n_embd; // expert_runs wrote the counts for both widths
            c.groups_from(m.mul_many, run_counts.from(wide ? 0 : 12, 12), kMmThreads, a, m.data, x.halves, y, order,
                          runs, Scratch{kMmExpertScratch});
            return;
        }
        c.groups(m.mul, (m.n_out + kMvRows - 1) / kMvRows, rows, kMvThreads, a, m.data, x.x, y, chosen);
    }

    /// n (the normed input) to r, through the layer's delta net.
    void delta_net(Commands& c, const Layer& l, uint32_t T) {
        const GdnArgs a{T,    (uint32_t) g.gdn_dim, (uint32_t) g.gdn_h_k, (uint32_t) g.gdn_h_v, (uint32_t) g.d_conv,
                        g.eps};
        const uint32_t heads = 2 * a.h_k + a.h_v;
        if (batched(n.n, T)) {
            split(c, n, T);
            c.barrier();
        }
        multiply(c, l.qkv, n, qkv, T);
        multiply(c, l.gate, n, z, T);
        multiply(c, l.alpha, n, alpha, T);
        multiply(c, l.beta, n, beta, T);
        c.barrier();
        c.groups(p.gdn_conv, heads, T, kLane, a, qkv, l.conv_state, l.conv, mixed);
        c.threads(p.gdn_gates, a.h_v * T, 1, a, alpha, beta, l.dt, l.a);
        c.barrier();
        if (T > 1) // gdn_conv moved the state itself for a single token
            c.threads(p.gdn_conv_commit, heads * a.s / 4, 1, a, qkv, l.conv_state);
        c.groups(p.gdn_step, (a.s + kStepGroups - 1) / kStepGroups, a.h_v, kLane * kStepGroups, a, l.state, mixed,
                 alpha, beta, stepped.x);
        c.barrier();
        c.groups(p.gdn_out, a.h_v * T, 1, kLane, a, stepped.x, l.gdn_norm, z, stepped.x);
        c.barrier();
        if (batched(stepped.n, T)) {
            split(c, stepped, T);
            c.barrier();
        }
        multiply(c, l.out, stepped, r, T);
        c.barrier();
    }

    /// n to r, through the layer's full attention.
    void attention(Commands& c, const Layer& l, uint32_t T) {
        const AttnArgs a{(uint32_t) g.n_head,
                         (uint32_t) g.n_head_kv,
                         (uint32_t) g.head_dim,
                         (uint32_t) g.n_rot,
                         (uint32_t) pos,
                         (uint32_t) opt.max_context,
                         T,
                         g.eps};
        if (batched(n.n, T)) {
            split(c, n, T);
            c.barrier();
        }
        multiply(c, l.q, n, qg, T);
        multiply(c, l.k, n, key, T);
        multiply(c, l.v, n, value, T);
        c.barrier();
        c.groups(p.attn_query, a.n_head, T, kLane, a, qg, l.q_norm, turn, query);
        c.groups(p.attn_append, a.n_head_kv, T, kLane, a, key, value, l.k_norm, turn, l.k_cache, l.v_cache);
        c.barrier();
        c.groups(p.attn_heads, a.n_head / heads_at_once(), T, attn_threads(), a, query, qg, l.k_cache, l.v_cache,
                 attended.x, Scratch{kAttnScratch});
        c.barrier();
        if (batched(attended.n, T)) {
            split(c, attended, T);
            c.barrier();
        }
        multiply(c, l.attn_out, attended, r, T);
        c.barrier();
    }

    /// n to h and the next norm in n, through the layer's experts.
    void experts(Commands& c, const Layer& l, const Slice& next_norm, uint32_t T) {
        const uint32_t K = (uint32_t) g.n_active, rows = T * K;
        const bool shared = g.n_ff_shared != 0, by_expert = grouped(T);
        if (batched(n.n, T)) {
            split(c, n, T);
            c.barrier();
        }
        multiply(c, l.router, n, router, T);
        if (shared) {
            multiply(c, l.shared_router, n, s_gate, T);
            multiply(c, l.shared_gate, n, sg, T);
            multiply(c, l.shared_up, n, su, T);
        }
        c.barrier();
        c.groups(p.moe_route, T, 1, kLane, RouteArgs{(uint32_t) g.n_expert, K}, router, chosen, weight);
        if (shared)
            c.threads(p.silu_mul, (uint32_t) g.n_ff_shared / 4 * T, 1, sg, su, sh.x);
        c.barrier();
        if (by_expert) {
            const RunArgs a{rows, (uint32_t) g.n_expert, (uint32_t) g.n_embd, (uint32_t) g.n_ff};
            c.groups(p.expert_runs, 1, 1, a.n_expert, a, chosen, order, runs, run_counts, Scratch{a.n_expert * 4});
        }
        if (shared && batched(sh.n, T))
            split(c, sh, T);
        c.barrier();
        multiply_experts(c, l.gate_exps, n, K, eg, rows, by_expert);
        multiply_experts(c, l.up_exps, n, K, eu, rows, by_expert);
        if (shared)
            multiply(c, l.shared_down, sh, sd, T);
        c.barrier();
        c.threads(p.silu_mul, (uint32_t) g.n_ff / 4 * rows, 1, eg, eu, eh.x);
        c.barrier();
        if (by_expert) {
            split(c, eh, rows);
            c.barrier();
        }
        multiply_experts(c, l.down_exps, eh, 1, ed, rows, by_expert);
        c.barrier();
        c.groups(p.moe_combine, T, 1, kLane, CombineArgs{(uint32_t) g.n_embd, K, g.eps, shared ? 1u : 0u}, h, ed,
                 weight, sd, s_gate, next_norm, n.x);
        c.barrier();
    }

    void forward(const int32_t* tokens, int count, float* out) {
        const uint32_t T = (uint32_t) count, E = (uint32_t) g.n_embd;
        for (int i = 0; i < count; ++i)
            if (tokens[i] < 0 || tokens[i] >= g.n_vocab)
                fail("token " + std::to_string(tokens[i]) + " is outside the vocabulary");
        std::memcpy(ids.cpu, tokens, (size_t) count * 4);
        const int64_t pairs = g.n_rot / 2;
        for (int64_t t = 0; t < count; ++t)
            for (int64_t i = 0; i < pairs; ++i) {
                const double angle = (double) (pos + t) * std::pow(g.rope_base, -2.0 * (double) i / (double) g.n_rot);
                turn.as<float>()[2 * (t * pairs + i)] = (float) std::cos(angle);
                turn.as<float>()[2 * (t * pairs + i) + 1] = (float) std::sin(angle);
            }

        // Several command buffers, so the GPU starts while the later layers are still being encoded, and so that a
        // long window does not hold it (and the screen) for one uninterrupted stretch.
        const size_t per_part = T == 1 ? std::max<size_t>(1, layers.size() / 4) : 4;
        std::vector<std::unique_ptr<Commands>> parts;
        parts.push_back(std::make_unique<Commands>(*device));
        const NormArgs norm{E, g.eps};
        {
            Commands& c = *parts.back();
            c.threads(p.embed_rows, E / 16, T, EmbedArgs{E, embed.row_bytes}, embed.data, ids, h);
            c.barrier();
            c.groups(p.rms_norm, T, 1, kLane, norm, h, layers[0].attn_norm, n.x);
            c.barrier();
        }
        for (size_t i = 0; i < layers.size(); ++i) {
            const Layer& l = layers[i];
            if (i != 0 && i % per_part == 0) {
                parts.back()->commit();
                parts.push_back(std::make_unique<Commands>(*device));
            }
            Commands& c = *parts.back();
            if (g.recurrent[i])
                delta_net(c, l, T);
            else
                attention(c, l, T);
            c.groups(p.add_rms_norm, T, 1, kLane, norm, h, l.ffn_norm, n.x, r);
            c.barrier();
            experts(c, l, i + 1 < layers.size() ? layers[i + 1].attn_norm : output_norm, T);
        }
        if (out != nullptr)
            multiply(*parts.back(), head, Input{n.x.from((uint64_t) (T - 1) * E * 4), {}, E}, logits, 1);
        parts.back()->commit();
        std::string err;
        gpu_ms = 0;
        for (auto& part : parts) {
            if (!part->wait(err))
                throw std::runtime_error(err);
            gpu_ms += part->gpu_ms();
        }
        pos += count;
        last_rows = count;
        if (out != nullptr)
            std::memcpy(out, logits.cpu, (size_t) g.n_vocab * 4);
    }
};

bool qwen35_is_model(const GgufFile& file) {
    const MetaValue* arch = file.get("general.architecture");
    return arch != nullptr && (arch->s == "qwen35moe" || arch->s == "ornith");
}

Qwen35Engine::Qwen35Engine() : impl_(std::make_unique<Impl>()) {
}
Qwen35Engine::~Qwen35Engine() = default;

bool Qwen35Engine::load(const std::string& gguf_path, const Qwen35Options& options, std::string& err) {
    impl_ = std::make_unique<Impl>();
    impl_->opt = options;
    try {
        impl_->load(gguf_path);
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

const Qwen35Geometry& Qwen35Engine::geometry() const {
    return impl_->g;
}
int64_t Qwen35Engine::max_context() const {
    return impl_->opt.max_context;
}
int Qwen35Engine::max_window() const {
    return impl_->opt.window;
}
int64_t Qwen35Engine::position() const {
    return impl_->pos;
}

bool Qwen35Engine::forward(const int32_t* ids, int n, float* logits, std::string& err) {
    if (n < 1 || n > impl_->opt.window || impl_->pos + n > impl_->opt.max_context) {
        err = "metal: " + std::to_string(n) + " tokens at position " + std::to_string(impl_->pos) +
              " do not fit the window or the context";
        return false;
    }
    try {
        impl_->forward(ids, n, logits);
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

void Qwen35Engine::last_hidden(float* out) const {
    const size_t row = (size_t) impl_->g.n_embd;
    std::memcpy(out, impl_->n.x.as<float>() + (size_t) (impl_->last_rows - 1) * row, row * 4);
}

// The K/V cache needs no copy: cells past the position are dead, and the ones before it are never written again.
void Qwen35Engine::snapshot() {
    for (Layer& l : impl_->layers)
        if (l.state) {
            std::memcpy(l.conv_saved.cpu, l.conv_state.cpu, l.conv_state.bytes);
            std::memcpy(l.state_saved.cpu, l.state.cpu, l.state.bytes);
        }
    impl_->saved_pos = impl_->pos;
}

bool Qwen35Engine::restore(std::string& err) {
    if (impl_->saved_pos < 0) {
        err = "metal: there is no snapshot to go back to";
        return false;
    }
    for (Layer& l : impl_->layers)
        if (l.state) {
            std::memcpy(l.conv_state.cpu, l.conv_saved.cpu, l.conv_state.bytes);
            std::memcpy(l.state.cpu, l.state_saved.cpu, l.state.bytes);
        }
    impl_->pos = impl_->saved_pos;
    return true;
}

// The snapshot goes too: the next tokens overwrite the cache cells it refers to.
void Qwen35Engine::reset() {
    for (Layer& l : impl_->layers)
        if (l.state) {
            std::memset(l.conv_state.cpu, 0, l.conv_state.bytes);
            std::memset(l.state.cpu, 0, l.state.bytes);
        }
    impl_->pos = 0;
    impl_->saved_pos = -1;
}

std::string Qwen35Engine::placement() const {
    const Impl& m = *impl_;
    char text[256];
    std::snprintf(
        text, sizeof text,
        "metal: %s, %.1f GiB of weights read in place, K/V for %lld tokens %.0f MiB, recurrent state %.0f MiB",
        m.device->info().name.c_str(), (double) m.weights / (1ull << 30), (long long) m.opt.max_context,
        (double) m.kv / (1 << 20), (double) m.state / (1 << 20));
    return text;
}
uint64_t Qwen35Engine::weight_bytes() const {
    return impl_->weights;
}
uint64_t Qwen35Engine::kv_bytes() const {
    return impl_->kv;
}
double Qwen35Engine::last_gpu_ms() const {
    return impl_->gpu_ms;
}

} // namespace guild::metal
