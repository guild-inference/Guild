// src/metal/kernels/matmul.metal - matrix products for a prompt's many tokens, on the GPU's neural accelerators.
//
// A library of its own, in Metal Shading Language 4.0: mpp::tensor_ops::matmul2d is what reaches the accelerators that
// Apple's GPUs have from family 10 (M5) on.  Older GPUs keep to matvec.metal (Device::has_fast_matmul).
//
// The accelerators multiply numbers of 16 bits at most.  With a 32-bit operand matmul2d computes on the ordinary cores
// instead: on an M6 2.4 trillion multiply-adds a second, not 9.9.  Rounding to 16 bits would move a result by 2e-4 of
// its size, and a prompt has to leave the state its tokens would leave one by one.  So every weight and every input is
// two halves, the rounded value and what the rounding left out, and three products make up one:
//
//   w x = big(w) big(x) + big(w) small(x) + small(w) big(x)
//
// The fourth, small times small, is less than a float resolves.  The accelerators add up in floats, so the results are
// as exact as with floats throughout: 4e-7 to 1e-6 off double precision for Ornith's matrices.
//
// Each threadgroup unpacks a tile of weights once and uses it for a tile of tokens, where a matrix-vector product
// unpacks the matrix again for every token.  matmul2d reads those tiles and nothing else, so shader validation, which
// does not look into it, still sees every access to a buffer.
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

// What Apple's header asks for around a cooperative tensor's elements.
#define UNROLL _Pragma("clang loop unroll(full)")

// The inputs, the outputs and the most rows of x of a SIMD group's product; the outputs of a threadgroup of
// mul_mm_experts; the threads of a threadgroup, four SIMD groups.
enum { kTile = 32, kExpertOutputs = 128, kThreads = 128 };

// Weights are multiplied by this before they are split: a half ends at 65504 and loses bits below 6e-5.
constant constexpr float kWeightScale = 8.0f;

using Halves = tensor<threadgroup half, dextents<int, 2>, tensor_inline>;

template <int Rows>
using Product = matmul2d<
    matmul2d_descriptor(Rows, kTile, kTile, false, true, false, matmul2d_descriptor::mode::multiply_accumulate),
    execution_simdgroup>;

static inline Halves halves(threadgroup half4* tile, int rows) {
    return Halves((threadgroup half*) tile, dextents<int, 2>(kTile, rows), array<int, 2>({1, kTile}));
}

// Each row of x as the products take it: its inputs as halves, then what the rounding left out, then the float that
// undoes the row's scale, a power of two that brings the largest input near the top of a half's range.
kernel void split_rows(constant SplitArgs& a [[buffer(0)]], device const float* x [[buffer(1)]],
                       device half* out [[buffer(2)]], uint row [[threadgroup_position_in_grid]],
                       ushort lane [[thread_index_in_simdgroup]]) {
    device const packed_float4* from = (device const packed_float4*) (x + ulong(row) * a.x_stride);
    out += ulong(row) * split_stride(a.n);
    float top = 0.0f;
    for (uint i = lane; i < a.n / 4; i += 32) {
        const float4 v = abs(float4(from[i]));
        top = max(top, max(max(v.x, v.y), max(v.z, v.w)));
    }
    top = simd_max(top);
    const int e = top > 0.0f ? clamp(14 - ilogb(top), -100, 100) : 0;
    const float up = ldexp(1.0f, e);
    for (uint i = lane; i < a.n / 4; i += 32) {
        const float4 v = float4(from[i]) * up;
        const half4 big = half4(v);
        ((device half4*) out)[i] = big;
        ((device half4*) (out + a.n))[i] = half4(v - float4(big));
    }
    if (lane == 0)
        *(device float*) (out + 2 * a.n) = ldexp(1.0f, -e);
}

// The product of a SIMD group: outputs kTile * side on of the threadgroup's `n_outs`, for rows kTile * set on of its
// `n_rows`, into `sums`, a row of kTile after the other.  The threads fill the tiles together: each of the first
// n_outs the weights of one output, and all of them x, where thread `id` copies the `pieces` that `from` points at,
// four inputs of a row each.  A SIMD group that is not `busy` only helps with that.
template <typename F, int Rows>
static inline void multiply(constant MvArgs& a, device const uchar* w, uint first, ushort n_outs, ushort n_rows,
                            thread device const half4** from, ushort pieces, threadgroup half4* tiles, ushort side,
                            ushort set, bool busy, threadgroup float* sums, ushort id) {
    constexpr int kSide = kTile * kTile / 4;
    threadgroup half4* const w_big = tiles;
    threadgroup half4* const w_small = w_big + n_outs * kTile / 4;
    threadgroup half4* const x_big = w_small + n_outs * kTile / 4;
    threadgroup half4* const x_small = x_big + n_rows * kTile / 4;
    Halves wb = halves(w_big + side * kSide, kTile), ws = halves(w_small + side * kSide, kTile),
           xb = halves(x_big + set * kSide, Rows), xs = halves(x_small + set * kSide, Rows);
    Product<Rows> product;
    auto sum = product.template get_destination_cooperative_tensor<Halves, Halves, float>();
    UNROLL for (uint16_t i = 0; i < sum.get_capacity(); ++i)
        if (sum.is_valid_element(i))
            sum[i] = 0.0f;
    device const typename F::block* row = (device const typename F::block*) (w + ulong(first + id) * a.row_bytes);
    for (uint k = 0; k < a.n_in; k += kTile) {
        if (id < n_outs) {
            float4 v[8];
            UNROLL for (ushort i = 0; i < 8; ++i)
                v[i] = float4(0.0f);
            if (first + id < a.n_out)
                Pair<F>::read(row, k / kTile, v);
            UNROLL for (ushort i = 0; i < 8; ++i) {
                const float4 scaled = v[i] * kWeightScale;
                const half4 big = half4(scaled);
                w_big[id * 8 + i] = big;
                w_small[id * 8 + i] = half4(scaled - float4(big));
            }
        }
        for (ushort p = 0; p < pieces; ++p) {
            x_big[id + p * kThreads] = from[p][k / 4];
            x_small[id + p * kThreads] = from[p][(a.n_in + k) / 4];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (busy) {
            product.run(xb, wb, sum);
            product.run(xs, wb, sum);
            product.run(xb, ws, sum);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup); // before the tiles are overwritten
    }
    UNROLL for (uint16_t i = 0; i < sum.get_capacity(); ++i)
        if (sum.is_valid_element(i)) {
            const auto at = sum.get_multidimensional_index(i); // output, row
            sums[at[1] * kTile + at[0]] = sum[i];
        }
    simdgroup_barrier(mem_flags::mem_threadgroup);
}

// Four results of a row of y from output `o` on, those that exist, without the scales of W and of x's row.
static inline void put(device float* y, uint o, float4 v, constant MvArgs& a, device const half* x) {
    v *= *(device const float*) (x + 2 * a.n_in) / kWeightScale;
    if (o + 4 <= a.n_out)
        *(device packed_float4*) (y + o) = v;
    else
        for (ushort i = 0; i < 4; ++i)
            if (o + i < a.n_out)
                y[o + i] = v[i];
}

// y[t] = W x[t] for a.x_div tokens; a threadgroup makes 64 outputs for 64 of them
template <typename F>
kernel void mul_mm(constant MvArgs& a [[buffer(0)]], device const uchar* w [[buffer(1)]],
                   device const half* x [[buffer(2)]], device float* y [[buffer(3)]],
                   threadgroup half4* tiles [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]],
                   ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
                   ushort id [[thread_index_in_threadgroup]]) {
    const uint first = tg.x * 2 * kTile, first_token = tg.y * 2 * kTile;
    const ushort side = sg & 1, set = sg >> 1;
    x += ulong(first_token) * a.x_stride;
    y += ulong(first_token) * a.y_stride;
    const uint tokens = min(uint(2 * kTile), a.x_div - first_token), out = first + kTile * side;
    device const half4* from[4];
    ushort pieces = 0;
    for (uint j = id; j < tokens * (kTile / 4); j += kThreads)
        from[pieces++] = (device const half4*) (x + ulong(j / (kTile / 4)) * a.x_stride) + j % (kTile / 4);
    threadgroup float* sums = (threadgroup float*) tiles + kTile * kTile * sg; // over the tiles, once they are used
    multiply<F, kTile>(a, w, first, 2 * kTile, 2 * kTile, from, pieces, tiles, side, set,
                       out < a.n_out && uint(kTile * set) < tokens, sums, id);
    for (uint j = lane; j < kTile * (kTile / 4); j += 32) {
        const uint token = kTile * set + j / (kTile / 4);
        if (token < tokens)
            put(y + ulong(token) * a.y_stride, out + j % (kTile / 4) * 4, ((threadgroup float4*) sums)[j], a,
                x + ulong(token) * a.x_stride);
    }
}

// The routed experts' products, grouped by expert: rows of `ids` (token and slot) in expert order, cut into runs of at
// most kTile rows that share an expert, and the threadgroup counts for a matrix of a.wide outputs and one of a.narrow.
// One thread an expert.
kernel void expert_runs(constant RunArgs& a [[buffer(0)]], device const int* ids [[buffer(1)]],
                        device int* order [[buffer(2)]], device ExpertRun* runs [[buffer(3)]],
                        device uint* counts [[buffer(4)]], threadgroup uint* begin [[threadgroup(0)]],
                        uint e [[thread_index_in_threadgroup]]) {
    uint n = 0;
    for (uint r = 0; r < a.rows; ++r)
        n += uint(ids[r]) == e;
    begin[e] = n;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (e == 0) {
        uint at = 0, n_runs = 0;
        for (uint i = 0; i < a.n_expert; ++i) {
            const uint rows = begin[i];
            begin[i] = at;
            for (uint j = 0; j < rows; j += kTile)
                runs[n_runs++] = ExpertRun{i, at + j, min(uint(kTile), rows - j), 0};
            at += rows;
        }
        const uint grid[6] = {(a.wide + kExpertOutputs - 1) / kExpertOutputs,   n_runs, 1,
                              (a.narrow + kExpertOutputs - 1) / kExpertOutputs, n_runs, 1};
        for (ushort i = 0; i < 6; ++i)
            counts[i] = grid[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint at = begin[e];
    for (uint r = 0; r < a.rows; ++r)
        if (uint(ids[r]) == e)
            order[at++] = int(r);
}

// y[r] = W[ids[r]] x[r / x_div] for the rows of one run; a threadgroup makes 128 outputs for them.  Most runs of a
// prompt of 512 tokens have 16 rows or fewer, which take a product of half the size.
template <typename F>
kernel void mul_mm_experts(constant MvArgs& a [[buffer(0)]], device const uchar* w [[buffer(1)]],
                           device const half* x [[buffer(2)]], device float* y [[buffer(3)]],
                           device const int* order [[buffer(4)]], device const ExpertRun* runs [[buffer(5)]],
                           threadgroup half4* tiles [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]],
                           ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
                           ushort id [[thread_index_in_threadgroup]]) {
    const ExpertRun run = runs[tg.y];
    w += ulong(run.expert) * a.expert_bytes;
    order += run.begin;
    const uint first = tg.x * kExpertOutputs, out = first + kTile * sg;
    device const half4* from[2];
    ushort pieces = 0;
    for (uint j = id; j < run.count * (kTile / 4); j += kThreads)
        from[pieces++] = (device const half4*) (x + ulong(uint(order[j / (kTile / 4)]) / a.x_div) * a.x_stride) +
                         j % (kTile / 4);
    threadgroup float* sums = (threadgroup float*) tiles + kTile * kTile * sg;
    const bool busy = out < a.n_out;
    if (run.count > kTile / 2)
        multiply<F, kTile>(a, w, first, kExpertOutputs, kTile, from, pieces, tiles, sg, 0, busy, sums, id);
    else
        multiply<F, kTile / 2>(a, w, first, kExpertOutputs, kTile, from, pieces, tiles, sg, 0, busy, sums, id);
    for (uint j = lane; j < run.count * (kTile / 4); j += 32) {
        const uint row = order[j / (kTile / 4)];
        put(y + ulong(row) * a.y_stride, out + j % (kTile / 4) * 4, ((threadgroup float4*) sums)[j], a,
            x + ulong(row / a.x_div) * a.x_stride);
    }
}

#define GUILD_MATMUL(name, F)                                                                                          \
    template [[host_name("mul_mm_" name)]] kernel void mul_mm<F>(constant MvArgs&, device const uchar*,                \
                                                                 device const half*, device float*,                    \
                                                                 threadgroup half4*, uint2, ushort, ushort, ushort);   \
    template [[host_name("mul_mm_experts_" name)]] kernel void mul_mm_experts<F>(                                      \
        constant MvArgs&, device const uchar*, device const half*, device float*, device const int*,                   \
        device const ExpertRun*, threadgroup half4*, uint2, ushort, ushort, ushort);

GUILD_MATMUL("f32", FmtF32)
GUILD_MATMUL("f16", FmtF16)
GUILD_MATMUL("bf16", FmtBF16)
GUILD_MATMUL("q8_0", FmtQ8_0)
GUILD_MATMUL("q4_0", FmtQ4_0)
GUILD_MATMUL("q4_1", FmtQ4_1)
GUILD_MATMUL("q5_0", FmtQ5_0)
GUILD_MATMUL("q5_1", FmtQ5_1)
GUILD_MATMUL("q2_k", FmtQ2_K)
GUILD_MATMUL("q3_k", FmtQ3_K)
GUILD_MATMUL("q4_k", FmtQ4_K)
GUILD_MATMUL("q5_k", FmtQ5_K)
GUILD_MATMUL("q6_k", FmtQ6_K)
GUILD_MATMUL("q2_0", FmtQ2_0)
GUILD_MATMUL("iq4_nl", FmtIQ4_NL)
GUILD_MATMUL("iq4_xs", FmtIQ4_XS)
