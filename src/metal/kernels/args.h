// src/metal/kernels/args.h - the argument blocks the Metal kernels and the code that dispatches them share.
//
// C++ includes this file and the shader source starts with it (cmake/MetalSources.cmake), so a field is declared
// once.  Only 4- and 8-byte scalars, 8-byte ones on 8-byte offsets, so both compilers lay a block out the same way;
// src/metal/qwen35.cpp asserts the sizes.
#ifndef GUILD_METAL_KERNEL_ARGS_H
#define GUILD_METAL_KERNEL_ARGS_H

#ifndef __METAL_VERSION__
#include <stdint.h>
#endif

namespace guild_mtl {

// y[r][o] = sum_i W[o][i] * x[r / x_div][i].  With expert ids, row r reads expert ids[r]'s matrix.
struct MvArgs {
    uint32_t n_in; // a multiple of 16; of 32 for the mul_mm kernels
    uint32_t n_out;
    uint32_t row_bytes; // of W, per output
    uint32_t x_div;     // rows of y that read the same row of x (a token's expert slots), 1 otherwise; mul_mm, where it
                        // is always 1, has the number of tokens here instead
    uint32_t x_stride;  // floats between rows of x; for the mul_mm kernels, whose x split_rows made, halves
    uint32_t y_stride;  // floats between rows of y
    uint64_t expert_bytes;
};

// Rows of n inputs, x_stride floats apart, made into what the mul_mm kernels read: 2 * n halves and a float a row.
struct SplitArgs {
    uint32_t n; // a multiple of 32
    uint32_t x_stride;
};
// Halves from one of those rows to the next: whole groups of four, as the kernels read them.
static inline uint32_t split_stride(uint32_t n) {
    return 2 * n + 4;
}

struct EmbedArgs {
    uint32_t n_embd;
    uint32_t row_bytes;
};

struct NormArgs {
    uint32_t n; // a multiple of 4
    float eps;
};

// The gated delta net of one layer.  Channels are q heads, k heads, then v heads, `s` floats per head.
struct GdnArgs {
    uint32_t n_tok;
    uint32_t s;   // floats per head (key and value heads have the same size)
    uint32_t h_k; // key heads; value head h reads key head h % h_k
    uint32_t h_v; // value heads
    uint32_t d_conv;
    float eps;
};

struct AttnArgs {
    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t head_dim; // 256: the attention kernel is compiled for it
    uint32_t n_rot;    // dimensions RoPE turns, from the start of the head
    uint32_t pos;      // cache position of the first token
    uint32_t cap;      // cache positions per key/value head
    uint32_t n_tok;
    float eps;
};

struct RouteArgs {
    uint32_t n_expert;
    uint32_t k;
};

// Rows order[begin .. begin + count) of a window's expert products, which all use `expert`.
struct ExpertRun {
    uint32_t expert;
    uint32_t begin;
    uint32_t count;
    uint32_t unused;
};

struct RunArgs {
    uint32_t rows; // tokens times experts per token
    uint32_t n_expert;
    uint32_t wide; // outputs of the matrices the runs are for: the down projection's, and gate's and up's
    uint32_t narrow;
};

// The end of a layer: h += the weighted expert outputs + the gated shared expert, then the next norm of h.
struct CombineArgs {
    uint32_t n_embd;
    uint32_t k;
    float eps;
    uint32_t has_shared;
};

} // namespace guild_mtl

#endif
