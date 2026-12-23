// src/metal/kernels/formats.metal - GGUF weight formats, read sixteen weights at a time.
//
// Every matrix kernel is a template over one of the Fmt* structs: `block` is the format's block as it lies in the
// file, `kChunks` the number of 16-weight chunks in it, and read() returns chunk `c` as floats.  The bit layouts are
// those of include/guild/artifact/dequant.hpp (transcribed from ggml, MIT); tests/metal/metal_kernels_test.cpp
// compares each one with that file's scalar code.
#include <metal_stdlib>
using namespace metal;
using namespace guild_mtl;

static inline uchar4 load4(device const uchar* p) {
    return uchar4(*(device const packed_uchar4*) p);
}

struct FmtF32 {
    struct block {
        packed_float4 v[4];
    };
    enum { kChunks = 1 };
    static inline void read(device const block& b, ushort, thread float4* w) {
        for (ushort i = 0; i < 4; ++i)
            w[i] = float4(b.v[i]);
    }
};

struct FmtF16 {
    struct block {
        packed_half4 v[4];
    };
    enum { kChunks = 1 };
    static inline void read(device const block& b, ushort, thread float4* w) {
        for (ushort i = 0; i < 4; ++i)
            w[i] = float4(half4(b.v[i]));
    }
};

struct FmtBF16 {
    struct block {
        packed_bfloat4 v[4];
    };
    enum { kChunks = 1 };
    static inline void read(device const block& b, ushort, thread float4* w) {
        for (ushort i = 0; i < 4; ++i)
            w[i] = float4(bfloat4(b.v[i]));
    }
};

struct FmtQ8_0 {
    struct block {
        half d;
        char qs[32];
    };
    enum { kChunks = 2 };
    static inline void read(device const block& b, ushort c, thread float4* w) {
        const float d = b.d;
        device const packed_char4* q = (device const packed_char4*) (b.qs + 16 * c);
        for (ushort i = 0; i < 4; ++i)
            w[i] = float4(char4(q[i])) * d;
    }
};

struct FmtQ4_0 {
    struct block {
        half d;
        uchar qs[16];
    };
    enum { kChunks = 2 };
    static inline void read(device const block& b, ushort c, thread float4* w) {
        const float d = b.d;
        const uchar shift = c * 4;
        for (ushort i = 0; i < 4; ++i)
            w[i] = (float4((load4(b.qs + 4 * i) >> shift) & 15) - 8.0f) * d;
    }
};

struct FmtQ4_1 {
    struct block {
        half d;
        half m;
        uchar qs[16];
    };
    enum { kChunks = 2 };
    static inline void read(device const block& b, ushort c, thread float4* w) {
        const float d = b.d, m = b.m;
        const uchar shift = c * 4;
        for (ushort i = 0; i < 4; ++i)
            w[i] = float4((load4(b.qs + 4 * i) >> shift) & 15) * d + m;
    }
};

// the fifth bits of a Q5_0 / Q5_1 chunk: bit j of the 16 is element j's
static inline float4 high_bits(uint bits, ushort i) {
    return select(float4(0.0f), float4(16.0f), (uint4(bits >> (4 * i)) & uint4(1, 2, 4, 8)) != 0u);
}

struct FmtQ5_0 {
    struct block {
        half d;
        uchar qh[4];
        uchar qs[16];
    };
    enum { kChunks = 2 };
    static inline void read(device const block& b, ushort c, thread float4* w) {
        const float d = b.d;
        const uchar shift = c * 4;
        const uint bits = uint(b.qh[2 * c]) | (uint(b.qh[2 * c + 1]) << 8);
        for (ushort i = 0; i < 4; ++i)
            w[i] = (float4((load4(b.qs + 4 * i) >> shift) & 15) + high_bits(bits, i) - 16.0f) * d;
    }
};

struct FmtQ5_1 {
    struct block {
        half d;
        half m;
        uchar qh[4];
        uchar qs[16];
    };
    enum { kChunks = 2 };
    static inline void read(device const block& b, ushort c, thread float4* w) {
        const float d = b.d, m = b.m;
        const uchar shift = c * 4;
        const uint bits = uint(b.qh[2 * c]) | (uint(b.qh[2 * c + 1]) << 8);
        for (ushort i = 0; i < 4; ++i)
            w[i] = (float4((load4(b.qs + 4 * i) >> shift) & 15) + high_bits(bits, i)) * d + m;
    }
};

struct FmtQ2_K {
    struct block {
        uchar scales[16];
        uchar qs[64];
        half d;
        half dmin;
    };
    enum { kChunks = 16 };
    static inline void read(device const block& b, ushort c, thread float4* w) {
        const float d = float(b.d) * float(b.scales[c] & 15), m = float(b.dmin) * float(b.scales[c] >> 4);
        const uchar shift = 2 * ((c & 7) >> 1);
        device const uchar* q = b.qs + 32 * (c >> 3) + 16 * (c & 1);
        for (ushort i = 0; i < 4; ++i)
            w[i] = float4((load4(q + 4 * i) >> shift) & 3) * d - m;
    }
};

struct FmtQ3_K {
    struct block {
        uchar hmask[32];
        uchar qs[64];
        uchar scales[12];
        half d;
    };
    enum { kChunks = 16 };
    static inline void read(device const block& b, ushort c, thread float4* w) {
        // sixteen 6-bit scales: the low four bits are the nibbles of bytes 0..7, the high two are in bytes 8..11
        const uchar lo = c < 8 ? (b.scales[c] & 15) : (b.scales[c - 8] >> 4);
        const uchar hi = (b.scales[8 + (c & 3)] >> (2 * (c >> 2))) & 3;
        const float d = float(b.d) * float(short(lo | (hi << 4)) - 32);
        const ushort half_ = c >> 3, plane = (c & 7) >> 1, part = 16 * (c & 1);
        const uchar shift = 2 * plane, mask = 1 << (4 * half_ + plane);
        for (ushort i = 0; i < 4; ++i) {
            const float4 low = float4((load4(b.qs + 32 * half_ + part + 4 * i) >> shift) & 3);
            const uchar4 h = load4(b.hmask + part + 4 * i) & mask;
            w[i] = (low - select(float4(4.0f), float4(0.0f), h != 0)) * d;
        }
    }
};

// scale and min of 32-weight group `j` (0..7), six bits each, packed into twelve bytes (Q4_K and Q5_K)
static inline uchar2 scale_min(device const uchar* q, ushort j) {
    if (j < 4)
        return uchar2(q[j] & 63, q[j + 4] & 63);
    return uchar2((q[j + 4] & 15) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4));
}

struct FmtQ4_K {
    struct block {
        half d;
        half dmin;
        uchar scales[12];
        uchar qs[128];
    };
    enum { kChunks = 16 };
    static inline void read(device const block& b, ushort c, thread float4* w) {
        const uchar2 sm = scale_min(b.scales, c >> 1);
        const float d = float(b.d) * float(sm.x), m = float(b.dmin) * float(sm.y);
        const uchar shift = 4 * ((c >> 1) & 1);
        device const uchar* q = b.qs + 32 * (c >> 2) + 16 * (c & 1);
        for (ushort i = 0; i < 4; ++i)
            w[i] = float4((load4(q + 4 * i) >> shift) & 15) * d - m;
    }
};

struct FmtQ5_K {
    struct block {
        half d;
        half dmin;
        uchar scales[12];
        uchar qh[32];
        uchar qs[128];
    };
    enum { kChunks = 16 };
    static inline void read(device const block& b, ushort c, thread float4* w) {
        const uchar2 sm = scale_min(b.scales, c >> 1);
        const float d = float(b.d) * float(sm.x), m = float(b.dmin) * float(sm.y);
        const uchar shift = 4 * ((c >> 1) & 1), mask = 1 << (c >> 1);
        device const uchar* q = b.qs + 32 * (c >> 2) + 16 * (c & 1);
        for (ushort i = 0; i < 4; ++i) {
            const uchar4 h = load4(b.qh + 16 * (c & 1) + 4 * i) & mask;
            const float4 code = float4((load4(q + 4 * i) >> shift) & 15) + select(float4(0.0f), float4(16.0f), h != 0);
            w[i] = code * d - m;
        }
    }
};

struct FmtQ6_K {
    struct block {
        uchar ql[128];
        uchar qh[64];
        char scales[16];
        half d;
    };
    enum { kChunks = 16 };
    static inline void read(device const block& b, ushort c, thread float4* w) {
        const float d = float(b.d) * float(b.scales[c]);
        const ushort half_ = c >> 3, quarter = (c & 7) >> 1, part = 16 * (c & 1);
        device const uchar* l = b.ql + 64 * half_ + 32 * (quarter & 1) + part;
        device const uchar* h = b.qh + 32 * half_ + part;
        const uchar ls = 4 * (quarter >> 1), hs = 2 * quarter;
        for (ushort i = 0; i < 4; ++i) {
            const uchar4 code = ((load4(l + 4 * i) >> ls) & 15) | (((load4(h + 4 * i) >> hs) & 3) << 4);
            w[i] = (float4(code) - 32.0f) * d;
        }
    }
};

// Q2_0: 64 weights a block, codes 0..3 stand for -1, 0, +1, +2
struct FmtQ2_0 {
    struct block {
        half d;
        uchar qs[16];
    };
    enum { kChunks = 4 };
    static inline void read(device const block& b, ushort c, thread float4* w) {
        const float d = b.d;
        for (ushort i = 0; i < 4; ++i) {
            const uint4 code = (uint4(b.qs[4 * c + i]) >> uint4(0, 2, 4, 6)) & 3u;
            w[i] = (float4(code) - 1.0f) * d;
        }
    }
};

constant float kIq4Nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

static inline float4 iq4nl(uchar4 code) {
    return float4(kIq4Nl[code.x], kIq4Nl[code.y], kIq4Nl[code.z], kIq4Nl[code.w]);
}

struct FmtIQ4_NL {
    struct block {
        half d;
        uchar qs[16];
    };
    enum { kChunks = 2 };
    static inline void read(device const block& b, ushort c, thread float4* w) {
        const float d = b.d;
        const uchar shift = c * 4;
        for (ushort i = 0; i < 4; ++i)
            w[i] = iq4nl((load4(b.qs + 4 * i) >> shift) & 15) * d;
    }
};

struct FmtIQ4_XS {
    struct block {
        half d;
        ushort scales_h;
        uchar scales_l[4];
        uchar qs[128];
    };
    enum { kChunks = 16 };
    static inline void read(device const block& b, ushort c, thread float4* w) {
        const ushort g = c >> 1; // 32-weight group
        const short s = ((b.scales_l[g >> 1] >> (4 * (g & 1))) & 15) | (((b.scales_h >> (2 * g)) & 3) << 4);
        const float d = float(b.d) * float(s - 32);
        const uchar shift = 4 * (c & 1);
        for (ushort i = 0; i < 4; ++i)
            w[i] = iq4nl((load4(b.qs + 16 * g + 4 * i) >> shift) & 15) * d;
    }
};

// Thirty-two weights of a row at once, from weight 32 * pair on, for the batched products (matmul.metal).  The two
// formats a Q4_K_M file is made of read theirs with fewer and wider loads: an eighth less time for a whole product.
template <typename F> struct Pair {
    static inline void read(device const typename F::block* row, uint pair, thread float4* w) {
        for (ushort i = 0; i < 2; ++i) {
            const uint c = 2 * pair + i;
            F::read(row[c / F::kChunks], c % F::kChunks, w + 4 * i);
        }
    }
};

template <> struct Pair<FmtQ4_K> {
    static inline void read(device const FmtQ4_K::block* row, uint pair, thread float4* w) {
        device const FmtQ4_K::block& b = row[pair / 8];
        const ushort g = pair % 8, at = 8 * (g & 3);
        const uint3 s = uint3(*(device const packed_uint3*) b.scales) >> at; // scale_min() on whole words
        const uint scale = g < 4 ? s.x & 63 : (s.z & 15) | ((s.x >> 2) & 48);
        const uint low = g < 4 ? s.y & 63 : ((s.z >> 4) & 15) | ((s.y >> 2) & 48);
        const float d = float(b.d) * float(scale), m = float(b.dmin) * float(low);
        device const packed_uint4* q = (device const packed_uint4*) (b.qs + 32 * (g >> 1));
        for (ushort i = 0; i < 2; ++i) {
            const uint4 codes = (uint4(q[i]) >> (4 * (g & 1))) & 0x0F0F0F0Fu;
            for (ushort j = 0; j < 4; ++j)
                w[4 * i + j] = float4(as_type<uchar4>(codes[j])) * d - m;
        }
    }
};

template <> struct Pair<FmtQ6_K> {
    static inline void read(device const FmtQ6_K::block* row, uint pair, thread float4* w) {
        device const FmtQ6_K::block& b = row[pair / 8];
        const ushort g = pair % 8, half_ = g >> 2, quarter = g & 3, ls = 4 * (quarter >> 1), hs = 2 * quarter;
        const float d[2] = {float(b.d) * float(b.scales[2 * g]), float(b.d) * float(b.scales[2 * g + 1])};
        // a block has 210 bytes, so nothing in it is aligned to more than two
        device const packed_ushort4* l = (device const packed_ushort4*) (b.ql + 64 * half_ + 32 * (quarter & 1));
        device const packed_ushort4* h = (device const packed_ushort4*) (b.qh + 32 * half_);
        for (ushort i = 0; i < 4; ++i) {
            const ushort4 codes =
                ((ushort4(l[i]) >> ls) & 0x0F0F) | (((ushort4(h[i]) >> hs) & 0x0303) << 4);
            w[2 * i] = (float4(as_type<uchar4>(codes.xy)) - 32.0f) * d[i / 2];
            w[2 * i + 1] = (float4(as_type<uchar4>(codes.zw)) - 32.0f) * d[i / 2];
        }
    }
};
