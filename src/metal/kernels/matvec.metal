// src/metal/kernels/matvec.metal - rows of a (quantized) matrix times float vectors, and embedding rows.
//
// One SIMD group computes kRowsPerGroup outputs: its 32 lanes walk the row in 16-weight chunks, so the activations
// are read once for the rows it holds, and the lanes' partial sums meet in simd_sum.  On an M6 this reads a 417 MB
// Q6_K matrix at 133 GB/s; versions written out per format were no faster, so there are none.

constant bool kExpertIds [[function_constant(0)]];

enum { kRowsPerGroup = 4 };

template <typename F>
kernel void mul_mv(constant MvArgs& a [[buffer(0)]], device const uchar* w [[buffer(1)]],
                   device const float* x [[buffer(2)]], device float* y [[buffer(3)]],
                   device const int* ids [[buffer(4), function_constant(kExpertIds)]],
                   uint2 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                   ushort n_sg [[simdgroups_per_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint first = (tg.x * n_sg + sg) * kRowsPerGroup;
    if (first >= a.n_out)
        return;
    if (kExpertIds)
        w += ulong(ids[tg.y]) * a.expert_bytes;
    // always kRowsPerGroup of them, which the compiler unrolls: past the last row, the last one again
    device const uchar* rows[kRowsPerGroup];
    for (ushort r = 0; r < kRowsPerGroup; ++r)
        rows[r] = w + ulong(min(first + r, a.n_out - 1)) * a.row_bytes;
    device const float4* in = (device const float4*) (x + ulong(tg.y / a.x_div) * a.x_stride);

    float acc[kRowsPerGroup] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint chunks = a.n_in / 16;
    for (uint c = lane; c < chunks; c += 32) {
        const float4 x0 = in[4 * c], x1 = in[4 * c + 1], x2 = in[4 * c + 2], x3 = in[4 * c + 3];
        for (ushort r = 0; r < kRowsPerGroup; ++r) {
            float4 v[4];
            F::read(((device const typename F::block*) rows[r])[c / F::kChunks], c % F::kChunks, v);
            acc[r] += dot(v[0], x0) + dot(v[1], x1) + dot(v[2], x2) + dot(v[3], x3);
        }
    }
    device float* out = y + ulong(tg.y) * a.y_stride + first;
    for (ushort r = 0; r < kRowsPerGroup; ++r) {
        const float s = simd_sum(acc[r]);
        if (lane == 0 && first + r < a.n_out)
            out[r] = s;
    }
}

// row ids[pos.y] of the embedding matrix, sixteen floats a thread
template <typename F>
kernel void embed_rows(constant EmbedArgs& a [[buffer(0)]], device const uchar* w [[buffer(1)]],
                       device const int* ids [[buffer(2)]], device float4* out [[buffer(3)]],
                       uint2 pos [[thread_position_in_grid]]) {
    device const typename F::block* row =
        (device const typename F::block*) (w + ulong(ids[pos.y]) * a.row_bytes);
    float4 v[4];
    F::read(row[pos.x / F::kChunks], pos.x % F::kChunks, v);
    device float4* o = out + ulong(pos.y) * (a.n_embd / 4) + 4 * pos.x;
    for (ushort i = 0; i < 4; ++i)
        o[i] = v[i];
}

#define GUILD_MATVEC(name, F)                                                                                          \
    template [[host_name("mul_mv_" name)]] kernel void mul_mv<F>(                                                      \
        constant MvArgs&, device const uchar*, device const float*, device float*, device const int*, uint2, ushort,   \
        ushort, ushort);                                                                                               \
    template [[host_name("embed_rows_" name)]] kernel void embed_rows<F>(                                              \
        constant EmbedArgs&, device const uchar*, device const int*, device float4*, uint2);

GUILD_MATVEC("f32", FmtF32)
GUILD_MATVEC("f16", FmtF16)
GUILD_MATVEC("bf16", FmtBF16)
GUILD_MATVEC("q8_0", FmtQ8_0)
GUILD_MATVEC("q4_0", FmtQ4_0)
GUILD_MATVEC("q4_1", FmtQ4_1)
GUILD_MATVEC("q5_0", FmtQ5_0)
GUILD_MATVEC("q5_1", FmtQ5_1)
GUILD_MATVEC("q2_k", FmtQ2_K)
GUILD_MATVEC("q3_k", FmtQ3_K)
GUILD_MATVEC("q4_k", FmtQ4_K)
GUILD_MATVEC("q5_k", FmtQ5_K)
GUILD_MATVEC("q6_k", FmtQ6_K)
GUILD_MATVEC("q2_0", FmtQ2_0)
GUILD_MATVEC("iq4_nl", FmtIQ4_NL)
GUILD_MATVEC("iq4_xs", FmtIQ4_XS)
