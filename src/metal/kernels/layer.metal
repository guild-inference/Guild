// src/metal/kernels/layer.metal - the parts of a qwen35moe layer that are not a plain matrix product.
//
// The arithmetic follows llama.cpp's qwen35moe graph (src/models/qwen35moe.cpp at the revision CMakeLists.txt pins),
// which the parity tests compare against.  Every kernel takes n_tok tokens at once; one token is the decode step.

// ---- norms ------------------------------------------------------------------------------------------------------

// rows of x: x * w / sqrt(mean(x^2) + eps), one SIMD group a row
kernel void rms_norm(constant NormArgs& a [[buffer(0)]], device const float4* x [[buffer(1)]],
                     device const float4* w [[buffer(2)]], device float4* y [[buffer(3)]],
                     uint row [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint n4 = a.n / 4;
    x += ulong(row) * n4;
    y += ulong(row) * n4;
    float s = 0.0f;
    for (uint i = lane; i < n4; i += 32)
        s += dot(x[i], x[i]);
    const float scale = 1.0f / sqrt(simd_sum(s) / float(a.n) + a.eps);
    for (uint i = lane; i < n4; i += 32)
        y[i] = x[i] * scale * w[i];
}

// h += r, then the norm of the sum: the residual after the attention or delta-net block and the next norm
kernel void add_rms_norm(constant NormArgs& a [[buffer(0)]], device float4* h [[buffer(1)]],
                         device const float4* w [[buffer(2)]], device float4* y [[buffer(3)]],
                         device const float4* r [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
                         ushort lane [[thread_index_in_simdgroup]]) {
    const uint n4 = a.n / 4;
    h += ulong(row) * n4;
    y += ulong(row) * n4;
    r += ulong(row) * n4;
    float s = 0.0f;
    for (uint i = lane; i < n4; i += 32) {
        const float4 v = h[i] + r[i];
        h[i] = v;
        s += dot(v, v);
    }
    const float scale = 1.0f / sqrt(simd_sum(s) / float(a.n) + a.eps);
    for (uint i = lane; i < n4; i += 32)
        y[i] = h[i] * scale * w[i];
}

static inline float4 silu(float4 x) {
    return x / (1.0f + exp(-x));
}

static inline float sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

// out = silu(gate) * up
kernel void silu_mul(device const float4* gate [[buffer(0)]], device const float4* up [[buffer(1)]],
                     device float4* out [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    out[i] = silu(gate[i]) * up[i];
}

// log(1 + exp(x)).  Plain log(1 + e) is 0 once e falls below 2^-24, and a head whose gate is that small would stop
// decaying at all; MSL has no log1p, so a small e goes through its series.
static inline float softplus(float x) {
    const float e = exp(-abs(x));
    return max(x, 0.0f) + (e < 1e-2f ? e * (1.0f - e * (0.5f - e * (1.0f / 3.0f - 0.25f * e))) : log(1.0f + e));
}

// ---- gated delta net ----------------------------------------------------------------------------------------------
//
// Channel order everywhere: h_k query heads, h_k key heads, h_v value heads, `s` floats each.  `conv` is the last
// d_conv - 1 projected tokens, oldest first.  `state` is [h_v][s][s], and row (h, j) is the j-th column of the
// published state matrix, so that every product below is a dot of contiguous floats.

enum { kMaxConv = 8 };

// The depthwise causal convolution, SiLU, and the L2 norm of the query and key heads; one SIMD group a head and token.
// A single token also moves the convolution state on: no other token of the dispatch still reads it.  More tokens
// leave that to gdn_conv_commit.
kernel void gdn_conv(constant GdnArgs& a [[buffer(0)]], device const float4* in [[buffer(1)]],
                     device float4* conv [[buffer(2)]], device const float* w [[buffer(3)]],
                     device float4* out [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                     ushort lane [[thread_index_in_simdgroup]]) {
    const uint s4 = a.s / 4, row4 = (2 * a.h_k + a.h_v) * s4, tail = a.d_conv - 1;
    const uint head = tg.x, t = tg.y;
    out += ulong(t) * row4;
    float sum = 0.0f;
    for (uint i = lane; i < s4; i += 32) {
        const uint c4 = head * s4 + i;
        float4 v = 0.0f;
        for (uint j = 0; j < a.d_conv; ++j) {
            const uint at = t + j; // in the state followed by the tokens
            const float4 x = at < tail ? conv[at * row4 + c4] : in[ulong(at - tail) * row4 + c4];
            device const float* k = w + ulong(4 * c4) * a.d_conv + j;
            v += x * float4(k[0], k[a.d_conv], k[2 * a.d_conv], k[3 * a.d_conv]);
        }
        v = silu(v);
        out[c4] = v;
        sum += dot(v, v);
        if (a.n_tok == 1) {
            for (uint j = 0; j + 1 < tail; ++j)
                conv[j * row4 + c4] = conv[(j + 1) * row4 + c4];
            if (tail > 0)
                conv[(tail - 1) * row4 + c4] = in[c4];
        }
    }
    if (head >= 2 * a.h_k)
        return;
    const float scale = 1.0f / sqrt(simd_sum(sum) + a.eps);
    for (uint i = lane; i < s4; i += 32)
        out[head * s4 + i] *= scale;
}

// the convolution state after n_tok > 1 tokens; one thread moves four channels, reading all before it writes
kernel void gdn_conv_commit(constant GdnArgs& a [[buffer(0)]], device const float4* in [[buffer(1)]],
                            device float4* conv [[buffer(2)]], uint c4 [[thread_position_in_grid]]) {
    const uint row4 = (2 * a.h_k + a.h_v) * (a.s / 4), tail = a.d_conv - 1;
    float4 next[kMaxConv];
    for (uint j = 0; j < tail; ++j) {
        const uint at = a.n_tok + j;
        next[j] = at < tail ? conv[at * row4 + c4] : in[ulong(at - tail) * row4 + c4];
    }
    for (uint j = 0; j < tail; ++j)
        conv[j * row4 + c4] = next[j];
}

// decay = exp(softplus(alpha + dt) * a) and beta = sigmoid(beta), per value head and token.  `a_neg` is the model's
// negative ssm_a (minus the exponential of the published A_log).
kernel void gdn_gates(constant GdnArgs& a [[buffer(0)]], device float* alpha [[buffer(1)]],
                      device float* beta [[buffer(2)]], device const float* dt [[buffer(3)]],
                      device const float* a_neg [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    const uint h = i % a.h_v;
    alpha[i] = exp(softplus(alpha[i] + dt[h]) * a_neg[h]);
    beta[i] = sigmoid(beta[i]);
}

// The recurrence.  A state row depends on no other row, so a SIMD group keeps one in registers through all tokens:
//   m *= decay;  m += k * beta * (v[j] - m . k);  out[j] = m . q / sqrt(s)
kernel void gdn_step(constant GdnArgs& a [[buffer(0)]], device float4* state [[buffer(1)]],
                     device const float* qkv [[buffer(2)]], device const float* decay [[buffer(3)]],
                     device const float* beta [[buffer(4)]], device float* out [[buffer(5)]],
                     uint2 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                     ushort n_sg [[simdgroups_per_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint h = tg.y, j = tg.x * n_sg + sg, s4 = a.s / 4;
    if (j >= a.s)
        return;
    const uint width = (2 * a.h_k + a.h_v) * a.s, key = h % a.h_k;
    device float4* row = state + (ulong(h) * a.s + j) * s4;
    enum { kPerLane = 4 }; // s <= 512
    float4 m[kPerLane];
    ushort n = 0;
    for (uint i = lane; i < s4; i += 32)
        m[n++] = row[i];
    const float q_scale = 1.0f / sqrt(float(a.s));
    for (uint t = 0; t < a.n_tok; ++t) {
        device const float* x = qkv + ulong(t) * width;
        device const float4* q = (device const float4*) (x + key * a.s);
        device const float4* k = (device const float4*) (x + (a.h_k + key) * a.s);
        const float v = x[(2 * a.h_k + h) * a.s + j];
        const float g = decay[t * a.h_v + h];
        float mk = 0.0f;
        for (ushort i = 0; i < n; ++i) {
            m[i] *= g;
            mk += dot(m[i], k[lane + 32 * i]);
        }
        const float delta = (v - simd_sum(mk)) * beta[t * a.h_v + h];
        float mq = 0.0f;
        for (ushort i = 0; i < n; ++i) {
            m[i] += k[lane + 32 * i] * delta;
            mq += dot(m[i], q[lane + 32 * i]);
        }
        const float o = simd_sum(mq) * q_scale;
        if (lane == 0)
            out[(ulong(t) * a.h_v + h) * a.s + j] = o;
    }
    for (ushort i = 0; i < n; ++i)
        row[lane + 32 * i] = m[i];
}

// the delta net's output: each head's RMS norm times silu(z)
kernel void gdn_out(constant GdnArgs& a [[buffer(0)]], device const float4* x [[buffer(1)]],
                    device const float4* w [[buffer(2)]], device const float4* z [[buffer(3)]],
                    device float4* y [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
                    ushort lane [[thread_index_in_simdgroup]]) {
    const uint s4 = a.s / 4;
    const ulong at = ulong(row) * s4;
    float s = 0.0f;
    for (uint i = lane; i < s4; i += 32)
        s += dot(x[at + i], x[at + i]);
    const float scale = 1.0f / sqrt(simd_sum(s) / float(a.s) + a.eps);
    for (uint i = lane; i < s4; i += 32)
        y[at + i] = x[at + i] * scale * w[i] * silu(z[at + i]);
}

// ---- attention ------------------------------------------------------------------------------------------------------

// RoPE on element i of a head: the pairs are (i, i + n_rot / 2), as in GPT-NeoX.  The three M-RoPE sections share one
// position in text, which makes the interleaved M-RoPE of the model this plain rotation.
static inline float rope_at(device const float* x, device const float* w, float scale, uint i, uint n_rot,
                            device const float2* cs) {
    const float v = x[i] * scale * w[i];
    if (i >= n_rot)
        return v;
    const uint half_ = n_rot / 2;
    if (i < half_)
        return v * cs[i].x - x[i + half_] * scale * w[i + half_] * cs[i].y;
    return x[i - half_] * scale * w[i - half_] * cs[i - half_].y + v * cs[i - half_].x;
}

// q = rope(norm(q)); `qg` holds a query head and its output gate side by side
kernel void attn_query(constant AttnArgs& a [[buffer(0)]], device const float* qg [[buffer(1)]],
                       device const float* w [[buffer(2)]], device const float2* cs [[buffer(3)]],
                       device float* q [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                       ushort lane [[thread_index_in_simdgroup]]) {
    const uint d = a.head_dim, t = tg.y;
    device const float* x = qg + (ulong(t) * a.n_head + tg.x) * 2 * d;
    device float* o = q + (ulong(t) * a.n_head + tg.x) * d;
    float s = 0.0f;
    for (uint i = lane; i < d; i += 32)
        s += x[i] * x[i];
    const float scale = 1.0f / sqrt(simd_sum(s) / float(d) + a.eps);
    for (uint i = lane; i < d; i += 32)
        o[i] = rope_at(x, w, scale, i, a.n_rot, cs + ulong(t) * (a.n_rot / 2));
}

// The new cells of the K/V cache: k = rope(norm(k)) and v, as half floats, [head][position][head_dim].
kernel void attn_append(constant AttnArgs& a [[buffer(0)]], device const float* k [[buffer(1)]],
                        device const float* v [[buffer(2)]], device const float* w [[buffer(3)]],
                        device const float2* cs [[buffer(4)]], device half* k_cache [[buffer(5)]],
                        device half* v_cache [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
                        ushort lane [[thread_index_in_simdgroup]]) {
    const uint d = a.head_dim, t = tg.y;
    const ulong from = (ulong(t) * a.n_head_kv + tg.x) * d, to = (ulong(tg.x) * a.cap + a.pos + t) * d;
    float s = 0.0f;
    for (uint i = lane; i < d; i += 32)
        s += k[from + i] * k[from + i];
    const float scale = 1.0f / sqrt(simd_sum(s) / float(d) + a.eps);
    for (uint i = lane; i < d; i += 32) {
        k_cache[to + i] = half(rope_at(k + from, w, scale, i, a.n_rot, cs + ulong(t) * (a.n_rot / 2)));
        v_cache[to + i] = half(v[from + i]);
    }
}

enum { kHeadDim = 256 };

// Attention of kHeads query heads that read one key/value head, over every cached position up to their token's own,
// times the sigmoid of each head's gate.
//
// Each of the n_sg SIMD groups takes every n_sg-th position and keeps a running softmax per query head: the largest
// score so far, the sum of exp(score - largest), and the values weighted the same way, rescaled whenever the largest
// grows.  One pass over the cache, no score buffer.  Each lane holds eight neighbouring dimensions, so a cached row is
// two four-wide loads a lane, and the sizes of all arrays are fixed when this is compiled, so the running values stay
// in registers: on an M6 that took 0.8 ms for one token over 32000 positions, where strided loads into indexed arrays
// took 30.  Two heads to a pass was the fastest of one, two, four and eight.
template <int kHeads>
kernel void attn_heads(constant AttnArgs& a [[buffer(0)]], device const float4* q [[buffer(1)]],
                       device const float4* qg [[buffer(2)]], device const half4* k_cache [[buffer(3)]],
                       device const half4* v_cache [[buffer(4)]], device float4* out [[buffer(5)]],
                       threadgroup float4* part [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]],
                       ushort sg [[simdgroup_index_in_threadgroup]], ushort n_sg [[simdgroups_per_threadgroup]],
                       ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int kRow = kHeadDim / 4; // float4 in a head
    const uint t = tg.y, n = a.pos + t + 1, first = tg.x * kHeads, kv = first / (a.n_head / a.n_head_kv);
    const ulong head = ulong(t) * a.n_head + first;
    device const half4* k = k_cache + ulong(kv) * a.cap * kRow + 2 * lane;
    device const half4* v = v_cache + ulong(kv) * a.cap * kRow + 2 * lane;
    const float scale = 1.0f / sqrt(float(kHeadDim));
    float4 q0[kHeads], q1[kHeads], sum0[kHeads], sum1[kHeads];
    float top[kHeads], total[kHeads];
    for (int h = 0; h < kHeads; ++h) {
        q0[h] = q[(head + h) * kRow + 2 * lane] * scale;
        q1[h] = q[(head + h) * kRow + 2 * lane + 1] * scale;
        sum0[h] = sum1[h] = 0.0f;
        top[h] = -INFINITY;
        total[h] = 0.0f;
    }
    for (uint p = sg; p < n; p += n_sg) {
        const ulong at = ulong(p) * kRow;
        const float4 k0 = float4(k[at]), k1 = float4(k[at + 1]), v0 = float4(v[at]), v1 = float4(v[at + 1]);
        for (int h = 0; h < kHeads; ++h) {
            const float s = simd_sum(dot(q0[h], k0) + dot(q1[h], k1));
            const float new_top = max(top[h], s);
            const float keep = exp(top[h] - new_top), add = exp(s - new_top); // exp(-inf) = 0 on the first position
            top[h] = new_top;
            total[h] = total[h] * keep + add;
            sum0[h] = sum0[h] * keep + add * v0;
            sum1[h] = sum1[h] * keep + add * v1;
        }
    }
    // One query head after the other, the groups' partial results meet in threadgroup memory: the values, then the
    // group's largest score and its sum.  SIMD group h joins them.
    threadgroup float4* mine = part + sg * (kRow + 1);
    const uint groups = min(uint(n_sg), n);
    for (int h = 0; h < kHeads; ++h) {
        threadgroup_barrier(mem_flags::mem_threadgroup); // the previous head has been read
        mine[2 * lane] = sum0[h];
        mine[2 * lane + 1] = sum1[h];
        if (lane == 0)
            mine[kRow] = float4(top[h], total[h], 0.0f, 0.0f);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg != h)
            continue;
        float best = -INFINITY, sum = 0.0f;
        for (uint g = 0; g < groups; ++g)
            best = max(best, part[g * (kRow + 1) + kRow].x);
        float4 all0 = 0.0f, all1 = 0.0f;
        for (uint g = 0; g < groups; ++g) {
            threadgroup const float4* from = part + g * (kRow + 1);
            const float f = exp(from[kRow].x - best);
            sum += f * from[kRow].y;
            all0 += f * from[2 * lane];
            all1 += f * from[2 * lane + 1];
        }
        device const float4* gate = qg + (head + h) * 2 * kRow + kRow + 2 * lane;
        device float4* to = out + (head + h) * kRow + 2 * lane;
        to[0] = all0 / sum / (1.0f + exp(-gate[0]));
        to[1] = all1 / sum / (1.0f + exp(-gate[1]));
    }
}

#define GUILD_ATTENTION(name, kHeads)                                                                                  \
    template [[host_name(name)]] kernel void attn_heads<kHeads>(                                                       \
        constant AttnArgs&, device const float4*, device const float4*, device const half4*, device const half4*,      \
        device float4*, threadgroup float4*, uint2, ushort, ushort, ushort);
GUILD_ATTENTION("attn_heads_1", 1)
GUILD_ATTENTION("attn_heads_2", 2)

// ---- mixture of experts ---------------------------------------------------------------------------------------------

enum { kMaxExperts = 1024 };

// The k experts with the largest router scores (the lower index first on a tie) and their softmax weights,
// renormalised over the k.
kernel void moe_route(constant RouteArgs& a [[buffer(0)]], device const float* logits [[buffer(1)]],
                      device int* ids [[buffer(2)]], device float* weights [[buffer(3)]],
                      uint t [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    logits += ulong(t) * a.n_expert;
    ids += ulong(t) * a.k;
    weights += ulong(t) * a.k;
    float v[kMaxExperts / 32];
    ushort n = 0;
    float top = -INFINITY;
    for (uint e = lane; e < a.n_expert; e += 32) {
        v[n] = logits[e];
        top = max(top, v[n++]);
    }
    top = simd_max(top);
    float all = 0.0f;
    for (ushort i = 0; i < n; ++i)
        all += exp(v[i] - top);
    all = simd_sum(all);
    float chosen = 0.0f;
    for (uint j = 0; j < a.k; ++j) {
        float best = -INFINITY;
        ushort where = 0;
        for (ushort i = 0; i < n; ++i)
            if (v[i] > best) {
                best = v[i];
                where = i;
            }
        const float top_j = simd_max(best);
        const uint mine = (n > 0 && best == top_j) ? lane + 32u * where : 0xffffffffu;
        const uint id = simd_min(mine); // 0 when every score is a NaN: best is -INFINITY in all lanes
        if (mine == id && n > 0)
            v[where] = -INFINITY;
        const float p = exp(top_j - top) / all;
        chosen += p;
        if (lane == 0) {
            ids[j] = int(id);
            weights[j] = p;
        }
    }
    if (lane == 0)
        for (uint j = 0; j < a.k; ++j)
            weights[j] /= max(chosen, 6.103515625e-5f); // 2^-14, the reference's floor
}

// h += sum_j weights[j] * experts[j] + sigmoid(gate) * shared, then the next layer's norm of h
kernel void moe_combine(constant CombineArgs& a [[buffer(0)]], device float4* h [[buffer(1)]],
                        device const float4* experts [[buffer(2)]], device const float* weights [[buffer(3)]],
                        device const float4* shared [[buffer(4)]], device const float* gate [[buffer(5)]],
                        device const float4* w [[buffer(6)]], device float4* y [[buffer(7)]],
                        uint t [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint n4 = a.n_embd / 4;
    h += ulong(t) * n4;
    y += ulong(t) * n4;
    shared += ulong(t) * n4;
    experts += ulong(t) * a.k * n4;
    weights += ulong(t) * a.k;
    const float g = a.has_shared ? sigmoid(gate[t]) : 0.0f;
    float s = 0.0f;
    for (uint i = lane; i < n4; i += 32) {
        float4 v = 0.0f;
        for (uint j = 0; j < a.k; ++j)
            v += experts[j * n4 + i] * weights[j];
        if (a.has_shared)
            v += shared[i] * g;
        v += h[i];
        h[i] = v;
        s += dot(v, v);
    }
    const float scale = 1.0f / sqrt(simd_sum(s) / float(a.n_embd) + a.eps);
    for (uint i = lane; i < n4; i += 32)
        y[i] = h[i] * scale * w[i];
}
