// include/guild/metal/qwen35.hpp - the qwen35moe (Ornith) models on an Apple GPU.
//
// This is an engine of its own, as GLM-5.3-Flash has (core/glm5.hpp), and not a port of the CUDA one.  That engine's
// shape comes from a card with little memory behind a slow bus: experts live in RAM, a cache of them on the card, the
// CPU computes the misses, and host and device meet at flags inside a captured graph.  Apple silicon has one memory:
// the GPU reads every expert where the file is mapped, so a token is one run of commands with nothing to wait for in
// the middle.
//
// The engine holds one sequence.  Its recurrent layers' state cannot be rewound to a shorter context, so going back
// means restore(), to where snapshot() was taken, or reset().
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace guild {
class GgufFile;
}

namespace guild::metal {

struct Qwen35Geometry {
    int64_t n_layers = 0; ///< without the draft (NextN) layers, which the engine does not run
    int64_t n_embd = 0, n_vocab = 0, context_length = 0;
    int64_t n_head = 0, n_head_kv = 0, head_dim = 0, n_rot = 0;
    int64_t n_expert = 0, n_active = 0, n_ff = 0, n_ff_shared = 0;
    int64_t gdn_dim = 0;                          ///< floats per delta-net head
    int64_t gdn_h_k = 0, gdn_h_v = 0, d_conv = 0; ///< its key and value heads, and the convolution's width
    float eps = 0;
    double rope_base = 0;
    std::vector<bool> recurrent; ///< per layer: delta net (true) or full attention

    int64_t conv_channels() const {
        return (2 * gdn_h_k + gdn_h_v) * gdn_dim;
    }
};

struct Qwen35Options {
    int64_t max_context = 32768;
    int window = 0; ///< the most tokens one forward() takes; 0: what suits the GPU
    /// How long after its last forward() the model is still kept in memory: enough to read an answer and write the next
    /// message.  Then the system may have the memory back.
    double keep_seconds = 180;
    /// Bytes of a file one Metal buffer may cover; 0: as many as Metal allows.  For the tests: a real model passes
    /// Metal's limit and is read through several buffers, a small one is not.
    uint64_t largest_view = 0;
};

/// Whether `file` holds a model this engine runs.
bool qwen35_is_model(const GgufFile& file);

class Qwen35Engine {
public:
    Qwen35Engine();
    ~Qwen35Engine();
    Qwen35Engine(const Qwen35Engine&) = delete;
    Qwen35Engine& operator=(const Qwen35Engine&) = delete;

    /// Opens the GPU and maps the model (any shard of a split one).  False with the reason in `err`.
    bool load(const std::string& gguf_path, const Qwen35Options& options, std::string& err);

    const Qwen35Geometry& geometry() const;
    int64_t max_context() const;
    int max_window() const;
    /// Tokens the state holds.
    int64_t position() const;

    /// Reads `n` tokens (1 to max_window()) after the ones the state holds.  `logits`, unless null, receives the
    /// n_vocab scores that follow the last one.  After a failure the state is undefined until reset().
    bool forward(const int32_t* ids, int n, float* logits, std::string& err);
    /// The output head's input for the last token forward() read: n_embd floats.
    void last_hidden(float* out) const;

    /// Remembers the state (one snapshot; a new one replaces it) and goes back to it.
    void snapshot();
    bool restore(std::string& err);
    void reset();

    /// One line for the log: the GPU and where the memory went.
    std::string placement() const;
    uint64_t weight_bytes() const;
    uint64_t kv_bytes() const;
    /// The GPU's own time for the last forward().
    double last_gpu_ms() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace guild::metal
