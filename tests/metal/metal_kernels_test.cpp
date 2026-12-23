// tests/metal/metal_kernels_test.cpp - each Metal kernel whose arithmetic can go wrong on its own, against plain CPU
// code.  The whole model is compared in metal_engine_test.cpp; what this file adds is every weight format with every
// code value, and the edges a small model does not reach.  Exit 77: no GPU the engine runs on.
#include "guild/metal/device.hpp"
#include "kernels/args.h"
#include "../check.hpp"

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace guild::metal;
using namespace guild_mtl;

namespace {

std::unique_ptr<Device> device;

Slice memory(size_t bytes) {
    std::string err;
    const Slice s = device->allocate(bytes, "test", err);
    CHECK(s);
    return s;
}
Pipeline pipeline(const std::string& name, bool ids = false) {
    std::string err;
    const Pipeline p = device->pipeline(name, err, ids);
    if (!p)
        std::fprintf(stderr, "%s\n", err.c_str());
    CHECK(p);
    return p;
}
template <class F> void run(F&& encode) {
    Commands c(*device);
    encode(c);
    std::string err;
    CHECK(c.wait(err));
}

/// A format, and where its blocks keep half-precision scales: random bytes there could be infinite or NaN.
struct Format {
    const char* name;
    ggml_type type;
    std::vector<int> halves;
};
const Format kFormats[] = {
    {"f32", GGML_TYPE_F32, {}},      {"f16", GGML_TYPE_F16, {}},        {"bf16", GGML_TYPE_BF16, {}},
    {"q8_0", GGML_TYPE_Q8_0, {0}},   {"q4_0", GGML_TYPE_Q4_0, {0}},     {"q4_1", GGML_TYPE_Q4_1, {0, 2}},
    {"q5_0", GGML_TYPE_Q5_0, {0}},   {"q5_1", GGML_TYPE_Q5_1, {0, 2}},  {"q2_k", GGML_TYPE_Q2_K, {80, 82}},
    {"q3_k", GGML_TYPE_Q3_K, {108}}, {"q4_k", GGML_TYPE_Q4_K, {0, 2}},  {"q5_k", GGML_TYPE_Q5_K, {0, 2}},
    {"q6_k", GGML_TYPE_Q6_K, {208}}, {"iq4_nl", GGML_TYPE_IQ4_NL, {0}}, {"iq4_xs", GGML_TYPE_IQ4_XS, {0}},
    {"q2_0", (ggml_type) 42, {0}},
};

/// Rows of random blocks: every code and every packed scale occurs, which quantized real weights do not give.
void fill_blocks(uint8_t* to, const Format& f, int64_t cols, int64_t rows, std::mt19937& bits) {
    const size_t row = ggml_row_size(f.type, cols), block = ggml_type_size(f.type);
    if (f.halves.empty()) {
        std::vector<float> v((size_t) cols);
        for (int64_t r = 0; r < rows; ++r, to += row) {
            for (float& x : v)
                x = (float) ((int) (bits() % 20001) - 10000) / 7919.0f;
            if (f.type == GGML_TYPE_F32)
                std::memcpy(to, v.data(), row);
            else if (f.type == GGML_TYPE_F16)
                ggml_fp32_to_fp16_row(v.data(), (ggml_fp16_t*) to, cols);
            else
                ggml_fp32_to_bf16_row(v.data(), (ggml_bf16_t*) to, cols);
        }
        return;
    }
    for (size_t i = 0; i < row * (size_t) rows; ++i)
        to[i] = (uint8_t) bits();
    for (size_t at = 0; at < row * (size_t) rows; at += block)
        for (int h : f.halves) {
            const ggml_fp16_t d = ggml_fp32_to_fp16((float) ((int) (bits() % 2001) - 1000) / 65536.0f);
            std::memcpy(to + at + h, &d, 2);
        }
}

std::vector<float> decode(const Format& f, const uint8_t* blocks, int64_t n) {
    std::vector<float> out((size_t) n);
    if (f.type == GGML_TYPE_F32)
        std::memcpy(out.data(), blocks, out.size() * 4);
    else
        ggml_get_type_traits(f.type)->to_float(blocks, out.data(), n);
    return out;
}

// y = W x for each format: rows that do not fill a threadgroup, several vectors, expert ids that share vectors
void test_products(const Format& f) {
    std::mt19937 bits(17);
    constexpr int kIn = 512, kOut = 37, kExperts = 5, kSlots = 3, kTokens = 2;
    const size_t row = ggml_row_size(f.type, kIn);
    const Slice w = memory(row * kOut * kExperts), x = memory(kIn * kTokens * 4),
                y = memory(kOut * kTokens * kSlots * 4), ids = memory(kTokens * kSlots * 4), rows = memory(kIn * 3 * 4);
    fill_blocks(w.cpu, f, kIn, kOut * kExperts, bits);
    for (int i = 0; i < kIn * kTokens; ++i)
        x.as<float>()[i] = (float) ((int) (bits() % 2001) - 1000) / 400.0f;
    const int chosen[kTokens * kSlots] = {4, 0, 2, 2, 3, 1};
    std::memcpy(ids.cpu, chosen, sizeof chosen);
    const std::vector<float> v = decode(f, w.cpu, (int64_t) kIn * kOut * kExperts);

    const auto compare = [&](int count, int x_div, auto&& expert) {
        for (int r = 0; r < count; ++r)
            for (int o = 0; o < kOut; ++o) {
                double want = 0, size = 0;
                for (int i = 0; i < kIn; ++i) {
                    const double p =
                        (double) v[(size_t) ((expert(r) * kOut + o) * kIn + i)] * x.as<float>()[r / x_div * kIn + i];
                    want += p;
                    size += std::fabs(p);
                }
                const double got = y.as<float>()[r * kOut + o];
                if (!(std::fabs(got - want) <= 1e-6 * size + 1e-12))
                    std::fprintf(stderr, "%s row %d output %d: %.9g, want %.9g\n", f.name, r, o, got, want);
                CHECK(std::fabs(got - want) <= 1e-6 * size + 1e-12);
            }
    };
    const std::string name = std::string("mul_mv_") + f.name;
    const MvArgs plain{kIn, kOut, (uint32_t) row, 1, kIn, kOut, 0};
    run([&](Commands& c) { c.groups(pipeline(name), 3, kTokens, 128, plain, w, x, y); });
    compare(kTokens, 1, [](int) { return 0; });
    const MvArgs experts{kIn, kOut, (uint32_t) row, kSlots, kIn, kOut, row * kOut};
    run([&](Commands& c) { c.groups(pipeline(name, true), 3, kTokens * kSlots, 128, experts, w, x, y, ids); });
    compare(kTokens * kSlots, kSlots, [&](int r) { return chosen[r]; });

    // embedding rows are the decoded weights themselves
    const int tokens[3] = {7, 0, 36};
    std::memcpy(ids.cpu, tokens, sizeof tokens);
    run([&](Commands& c) {
        c.threads(pipeline(std::string("embed_rows_") + f.name), kIn / 16, 3, EmbedArgs{kIn, (uint32_t) row}, w, ids,
                  rows);
    });
    for (int t = 0; t < 3; ++t)
        for (int i = 0; i < kIn; ++i) {
            const float want = v[(size_t) (tokens[t] * kIn + i)], got = rows.as<float>()[t * kIn + i];
            CHECK(std::fabs(got - want) <= 2e-7f * std::fabs(want) + 1e-9f);
        }
}

// The batched products of kernels/matmul.metal: token counts below, at and above a tile, outputs that end inside one,
// and experts whose rows fill several runs, one run in part, or none.  The rows of x are up to 1e13 apart in size, or
// zero, which their halves must not show.  They also lie apart, with NaNs between them and guards between those of y.
void test_batched_products(const Format& f) {
    std::mt19937 bits(23);
    constexpr int kIn = 256, kOut = 150, kExperts = 6, kMost = 130, kInStride = kIn + 4, kOutStride = kOut + 3;
    const size_t row = ggml_row_size(f.type, kIn);
    const Slice w = memory(row * kOut * kExperts), x = memory(kInStride * kMost * 4),
                y = memory(kOutStride * (kMost + 1) * 4), halves = memory(split_stride(kIn) * kMost * 2);
    fill_blocks(w.cpu, f, kIn, kOut * kExperts, bits);
    constexpr float kSize[] = {1.0f, 3e5f, 1.0f, 1e-8f, 0.0f, 40.0f};
    for (int i = 0; i < kInStride * kMost; ++i)
        x.as<float>()[i] = i % kInStride < kIn ? (float) ((int) (bits() % 2001) - 1000) / 400.0f *
                                                     kSize[i / kInStride % std::size(kSize)]
                                               : NAN;
    // for `rows` rows of x; what is not written stays NaN, so a product that reads it shows
    const auto split = [&](int rows) {
        std::fill_n(halves.as<uint16_t>(), halves.bytes / 2, (uint16_t) 0x7E00);
        run([&](Commands& c) {
            c.groups(pipeline("split_rows"), (uint32_t) rows, 1, 32, SplitArgs{kIn, kInStride}, x, halves);
        });
    };
    const std::vector<float> v = decode(f, w.cpu, (int64_t) kIn * kOut * kExperts);
    constexpr float kUntouched = 12345.0f;
    const auto compare = [&](int rows, int x_div, auto&& expert) {
        for (int r = 0; r < rows; ++r)
            for (int o = 0; o < kOut; ++o) {
                double want = 0, size = 0;
                for (int i = 0; i < kIn; ++i) {
                    const double p = (double) v[(size_t) ((expert(r) * kOut + o) * kIn + i)] *
                                     x.as<float>()[r / x_div * kInStride + i];
                    want += p;
                    size += std::fabs(p);
                }
                const double got = y.as<float>()[r * kOutStride + o];
                if (!(std::fabs(got - want) <= 1e-6 * size + 1e-12))
                    std::fprintf(stderr, "%s of %d rows, row %d output %d: %.9g, want %.9g\n", f.name, rows, r, o, got,
                                 want);
                CHECK(std::fabs(got - want) <= 1e-6 * size + 1e-12);
            }
        for (int i = 0; i < kOutStride * (rows + 1); ++i) // nothing beside a row or past the last one
            CHECK((i < kOutStride * rows && i % kOutStride < kOut) || y.as<float>()[i] == kUntouched);
    };
    const auto clear = [&] { std::fill_n(y.as<float>(), kOutStride * (kMost + 1), kUntouched); };

    // the last matrix, so that a row read past its end is one past the buffer's, which validation reports
    for (const int tokens : {1, 8, 33, 64, kMost}) {
        clear();
        split(tokens);
        const MvArgs a{kIn, kOut, (uint32_t) row, (uint32_t) tokens, split_stride(kIn), kOutStride, 0};
        run([&](Commands& c) {
            c.groups(pipeline(std::string("mul_mm_") + f.name), 3, (uint32_t) (tokens + 63) / 64, 128, a,
                     w.from(row * kOut * (kExperts - 1)), halves, y, Scratch{16 << 10});
        });
        compare(tokens, 1, [](int) { return kExperts - 1; });
    }
    // expert 4 is never chosen; expert 0 gets a row of most tokens
    constexpr int kSlots = 2, kTokens = 60, kRows = kSlots * kTokens;
    const Slice ids = memory(kRows * 4), order = memory(kRows * 4), counts = memory(24),
                runs = memory((kExperts + kRows / 32) * sizeof(ExpertRun));
    for (int t = 0; t < kTokens; ++t) {
        ids.as<int32_t>()[2 * t] = t % 7 == 0 ? 5 : 0;
        ids.as<int32_t>()[2 * t + 1] = 1 + (int) (bits() % 3);
    }
    clear();
    split(kTokens);
    const MvArgs a{kIn, kOut, (uint32_t) row, kSlots, split_stride(kIn), kOutStride, row * kOut};
    run([&](Commands& c) {
        c.groups(pipeline("expert_runs"), 1, 1, kExperts, RunArgs{kRows, kExperts, 700, kOut}, ids, order, runs, counts,
                 Scratch{kExperts * 4});
        c.barrier();
        c.groups_from(pipeline(std::string("mul_mm_experts_") + f.name), counts.from(12, 12), 128, a, w, halves, y,
                      order, runs, Scratch{20 << 10});
    });
    compare(kRows, kSlots, [&](int r) { return ids.as<int32_t>()[r]; });
}

// The rows of a window grouped by expert: each row once, in a run of its own expert, for the sizes of a real model. Its
// 256 threads are more than one SIMD group, so what one writes reaches the others only through the barriers.
void test_expert_runs() {
    constexpr uint32_t kExperts = 256, kRows = 4096;
    std::mt19937 bits(9);
    const Slice ids = memory(kRows * 4), order = memory(kRows * 4), counts = memory(24),
                runs = memory((kExperts + kRows / 32) * sizeof(ExpertRun));
    for (const uint32_t used : {kExperts, 40u, 1u, kExperts, 40u, kExperts}) {
        for (uint32_t r = 0; r < kRows; ++r)
            ids.as<int32_t>()[r] = (int32_t) (bits() % used);
        std::fill_n(order.as<int32_t>(), kRows, -1);
        run([&](Commands& c) {
            c.groups(pipeline("expert_runs"), 1, 1, kExperts, RunArgs{kRows, kExperts, 2048, 512}, ids, order, runs,
                     counts, Scratch{kExperts * 4});
        });
        const uint32_t* grid = counts.as<uint32_t>(); // threadgroups for 2048 outputs, then for 512, and one per run
        CHECK(grid[0] == 16 && grid[3] == 4 && grid[1] == grid[4] && grid[2] == 1 && grid[5] == 1);
        std::vector<int> covered(kRows);
        uint32_t next = 0;
        for (uint32_t i = 0; i < grid[1]; ++i) {
            const ExpertRun& e = runs.as<ExpertRun>()[i];
            CHECK(e.begin == next && e.count >= 1 && e.count <= 32);
            for (uint32_t j = e.begin; j < e.begin + e.count; ++j) {
                const int r = order.as<int32_t>()[j];
                CHECK(r >= 0 && ids.as<int32_t>()[r] == (int) e.expert && covered[(size_t) r]++ == 0);
            }
            next += e.count;
        }
        CHECK(next == kRows);
    }
}

// The three RMS norms of rows whose mean square is far above the epsilon, about as large, far below, and zero.
void test_norms() {
    constexpr int kN = 320, kRows = 4, kSlots = 2;
    constexpr float kEps = 1e-6f, kSize[kRows] = {1.0f, 1e-3f, 1e-5f, 0.0f};
    std::mt19937 bits(4);
    const auto value = [&] { return (float) (bits() % 2001) / 1000.0f - 1.0f; };
    const auto rows = [&](int per_row) {
        const Slice s = memory((size_t) kN * kRows * per_row * 4);
        for (int i = 0; i < kN * kRows * per_row; ++i)
            s.as<float>()[i] = kSize[i / (kN * per_row)] * value();
        return s;
    };
    const Slice w = memory(kN * 4), y = memory(kN * kRows * 4), weight = memory(kRows * kSlots * 4),
                gate = memory(kRows * 4);
    for (int i = 0; i < kN; ++i)
        w.as<float>()[i] = 1.0f + 0.3f * value();
    std::vector<double> sum((size_t) (kN * kRows));
    const auto check = [&] {
        for (int r = 0; r < kRows; ++r) {
            const double* row = &sum[(size_t) (r * kN)];
            const double scale = 1.0 / std::sqrt(std::inner_product(row, row + kN, row, 0.0) / kN + kEps);
            for (int i = 0; i < kN; ++i) {
                const double want = row[i] * scale * w.as<float>()[i];
                CHECK(std::fabs(y.as<float>()[r * kN + i] - want) <= 1e-5 * (std::fabs(want) + kSize[r] * scale));
            }
        }
    };
    const Slice x = rows(1), h = rows(1), r = rows(1);
    std::copy_n(x.as<float>(), sum.size(), sum.begin());
    run([&](Commands& c) { c.groups(pipeline("rms_norm"), kRows, 1, 32, NormArgs{kN, kEps}, x, w, y); });
    check();
    for (size_t i = 0; i < sum.size(); ++i)
        sum[i] = (double) h.as<float>()[i] + r.as<float>()[i];
    run([&](Commands& c) { c.groups(pipeline("add_rms_norm"), kRows, 1, 32, NormArgs{kN, kEps}, h, w, y, r); });
    check();
    for (const uint32_t shared : {1u, 0u}) {
        const Slice hidden = rows(1), experts = rows(kSlots), extra = rows(1);
        for (int t = 0; t < kRows; ++t) {
            gate.as<float>()[t] = value();
            for (int k = 0; k < kSlots; ++k)
                weight.as<float>()[t * kSlots + k] = k == 0 ? 0.75f : 0.25f;
            const double g = shared != 0 ? 1.0 / (1.0 + std::exp(-(double) gate.as<float>()[t])) : 0.0;
            for (int i = 0; i < kN; ++i) {
                const float* e = experts.as<float>() + t * kSlots * kN + i;
                sum[(size_t) (t * kN + i)] =
                    hidden.as<float>()[t * kN + i] + 0.75 * e[0] + 0.25 * e[kN] + g * extra.as<float>()[t * kN + i];
            }
        }
        run([&](Commands& c) {
            c.groups(pipeline("moe_combine"), kRows, 1, 32, CombineArgs{kN, kSlots, kEps, shared}, hidden, experts,
                     weight, extra, gate, w, y);
        });
        check();
    }
}

// ties go to the lower index, the weights are a softmax over all experts renormalised over the chosen ones, and a row
// shorter than a SIMD group works
void test_route() {
    for (const int n : {12, 32, 100, 1000}) {
        constexpr int kTokens = 3, kChosen = 8;
        std::mt19937 bits((uint32_t) n);
        const Slice logits = memory((size_t) n * kTokens * 4), ids = memory(kTokens * kChosen * 4),
                    weights = memory(kTokens * kChosen * 4);
        for (int i = 0; i < n * kTokens; ++i) // few distinct values: many ties, some at the k-th place
            logits.as<float>()[i] = (float) (bits() % 7) * 0.75f - 40.0f;
        run([&](Commands& c) {
            c.groups(pipeline("moe_route"), kTokens, 1, 32, RouteArgs{(uint32_t) n, kChosen}, logits, ids, weights);
        });
        for (int t = 0; t < kTokens; ++t) {
            const float* l = logits.as<float>() + t * n;
            std::vector<int> order((size_t) n);
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return l[a] > l[b]; });
            double sum = 0;
            for (int j = 0; j < kChosen; ++j)
                sum += std::exp((double) l[order[(size_t) j]] - l[order[0]]);
            for (int j = 0; j < kChosen; ++j) {
                CHECK(ids.as<int32_t>()[t * kChosen + j] == order[(size_t) j]);
                const double want = std::exp((double) l[order[(size_t) j]] - l[order[0]]) / sum;
                CHECK(std::fabs(weights.as<float>()[t * kChosen + j] - want) < 1e-6);
            }
        }
    }
}

// decay = exp(log(1 + exp(alpha + dt)) * a) over the whole range of alpha.  Where 1 + exp(x) rounds to 1, a plain
// log(1 + exp(x)) gives no decay at all; the true gate is small but not zero.
void test_gates() {
    constexpr int kHeads = 4, kTokens = 64;
    const Slice alpha = memory(kHeads * kTokens * 4), beta = memory(kHeads * kTokens * 4), dt = memory(kHeads * 4),
                a = memory(kHeads * 4);
    std::vector<float> in((size_t) (kHeads * kTokens));
    for (int i = 0; i < kHeads * kTokens; ++i)
        in[(size_t) i] = alpha.as<float>()[i] = beta.as<float>()[i] = -30.0f + 0.25f * (float) i;
    for (int h = 0; h < kHeads; ++h) {
        dt.as<float>()[h] = -0.5f * (float) h;
        a.as<float>()[h] = h == 0 ? -1e5f : -(float) h; // the first makes the smallest gates visible
    }
    run([&](Commands& c) {
        c.threads(pipeline("gdn_gates"), kHeads * kTokens, 1, GdnArgs{kTokens, 128, 2, kHeads, 4, 1e-6f}, alpha, beta,
                  dt, a);
    });
    for (int i = 0; i < kHeads * kTokens; ++i) {
        const int h = i % kHeads;
        const double x = (double) in[(size_t) i] + dt.as<float>()[h];
        const double gate = std::log1p(std::exp(x)) * a.as<float>()[h];
        CHECK(std::fabs(alpha.as<float>()[i] - std::exp(gate)) <=
              3e-6 * (1.0 + std::fabs(gate)) * std::exp(gate) + 1e-9);
        CHECK(std::fabs(beta.as<float>()[i] - 1.0 / (1.0 + std::exp(-(double) in[(size_t) i]))) < 1e-6);
    }
}

// Query heads over a cache of 1 to 40 positions: fewer than, exactly and more than the SIMD groups that split it, which
// are sixteen or as many as an older GPU allows; and key/value heads that one query head reads, or several, one or two
// at a time.
void test_attention(int heads, int kv_heads, int at_once) {
    constexpr int kDim = 256, kCap = 48, kTokens = 3;
    std::mt19937 bits(5);
    const auto value = [&] { return (float) ((int) (bits() % 2001) - 1000) / 500.0f; };
    const int rows = kTokens * heads, cells = kv_heads * kCap * kDim;
    const Slice q = memory((size_t) rows * kDim * 4), qg = memory((size_t) rows * 2 * kDim * 4),
                k = memory((size_t) cells * 2), v = memory((size_t) cells * 2), out = memory((size_t) rows * kDim * 4);
    for (int i = 0; i < rows * kDim; ++i)
        q.as<float>()[i] = value();
    for (int i = 0; i < rows * 2 * kDim; ++i)
        qg.as<float>()[i] = value();
    for (int i = 0; i < cells; ++i) {
        k.as<uint16_t>()[i] = ggml_fp32_to_fp16(value() * 8.0f); // scores far apart, so the running rescale matters
        v.as<uint16_t>()[i] = ggml_fp32_to_fp16(value());
    }
    const int sharing = heads / kv_heads;
    for (const int pos : {0, 13, 14, 37}) {
        const AttnArgs a{(uint32_t) heads, (uint32_t) kv_heads, kDim, 16, (uint32_t) pos, kCap, kTokens, 1e-6f};
        std::fill_n(out.as<float>(), rows * kDim, 777.0f);
        const uint32_t threads = pos == 13 ? 96 : 512;
        run([&](Commands& c) {
            c.groups(pipeline("attn_heads_" + std::to_string(at_once)), (uint32_t) (heads / at_once), kTokens, threads,
                     a, q, qg, k, v, out, Scratch{16 * (kDim + 4) * 4});
        });
        for (int r = 0; r < rows; ++r) {
            const float* query = q.as<float>() + r * kDim;
            const int n = pos + r / heads + 1, from = r % heads / sharing * kCap * kDim;
            std::vector<double> s((size_t) n);
            for (int p = 0; p < n; ++p)
                for (int i = 0; i < kDim; ++i)
                    s[(size_t) p] +=
                        (double) query[i] * ggml_fp16_to_fp32(k.as<uint16_t>()[from + p * kDim + i]) / std::sqrt(kDim);
            const double top = *std::max_element(s.begin(), s.end());
            double sum = 0;
            for (double& x : s)
                sum += (x = std::exp(x - top));
            for (int i = 0; i < kDim; ++i) {
                double o = 0;
                for (int p = 0; p < n; ++p)
                    o += s[(size_t) p] / sum * ggml_fp16_to_fp32(v.as<uint16_t>()[from + p * kDim + i]);
                o /= 1.0 + std::exp(-(double) qg.as<float>()[(r * 2 + 1) * kDim + i]);
                CHECK(std::fabs(out.as<float>()[r * kDim + i] - o) < 2e-5);
            }
        }
    }
}

void test_errors() {
    std::string err;
    CHECK(!device->pipeline("no_such_kernel", err) && err.find("no_such_kernel") != std::string::npos);
    err.clear();
    CHECK(!device->allocate(1ull << 60, "too much", err) && err.find("too much") != std::string::npos);
    err.clear();
    static const char unaligned[3] = {};
    CHECK(!device->wrap(unaligned + 1, 1, "unaligned", err) && !err.empty());

    // more threads than the GPU gives a kernel: an error, where Metal would go on with undefined results
    const Slice x = memory(16), y = memory(16);
    const Pipeline p = pipeline("silu_mul");
    bool refused = false;
    try {
        Commands c(*device);
        c.groups(p, 1, 1, p.max_threads + 32, x, x, y);
    } catch (const std::runtime_error& e) {
        refused = std::string(e.what()).find("silu_mul") != std::string::npos;
    }
    CHECK(refused);
}

// GUILD_METAL_PROFILE runs every dispatch in a command buffer of its own: the time of each counts, and so does a
// failure.
void test_profile() {
    for (const bool fail : {false, true}) {
        setenv("GUILD_METAL_PROFILE", "1", 1);
        if (fail)
            setenv("GUILD_TEST_METAL_FAIL", "1", 1);
        std::string err;
        const auto profiled = Device::open(err);
        unsetenv("GUILD_METAL_PROFILE");
        unsetenv("GUILD_TEST_METAL_FAIL");
        CHECK(profiled);
        const Slice x = profiled->allocate(1 << 20, "x", err), y = profiled->allocate(1 << 20, "y", err);
        x.as<float>()[5] = 2.0f;
        Commands c(*profiled);
        c.threads(profiled->pipeline("silu_mul", err), (1 << 20) / 16, 1, x, x, y);
        CHECK(c.gpu_ms() > 0); // the dispatch is done already
        c.groups(profiled->pipeline("rms_norm", err), 1, 1, 32, NormArgs{16, 1e-6f}, x, x, x.from(4096));
        CHECK(std::fabs(y.as<float>()[5] - 4.0 / (1.0 + std::exp(-2.0))) < 1e-6);
        CHECK(c.wait(err) != fail && (!fail || err.find("GPU stopped in silu_mul") != std::string::npos));
    }
}

} // namespace

int main() {
    DeviceInfo info;
    std::string err;
    if (!describe_device(info, err)) {
        std::fprintf(stderr, "metal_kernels_test skipped: %s\n", err.c_str());
        return 77;
    }
    device = Device::open(err);
    if (!device)
        std::fprintf(stderr, "%s\n", err.c_str());
    CHECK(device);
    for (const Format& f : kFormats)
        test_products(f);
    // A shader that does not compile would only make prompts slow, so its absence is checked where it should be there.
    // Family 10 is the M5; a system before macOS 26 has no tensor operations.
    if (__builtin_available(macOS 26.0, *))
        CHECK(device->has_fast_matmul() == (device->info().metal4 && device->info().apple_family >= 10));
    if (device->has_fast_matmul()) {
        for (const Format& f : kFormats)
            test_batched_products(f);
        test_expert_runs();
    }
    test_norms();
    test_route();
    test_gates();
    test_attention(4, 4, 1);
    test_attention(6, 2, 1);
    test_attention(4, 2, 2);
    test_attention(16, 2, 2);
    test_errors();
    test_profile();
    std::printf("metal_kernels_test: %zu weight formats%s, norms, routing, gates, attention PASS\n",
                std::size(kFormats), device->has_fast_matmul() ? " (batched too)" : "");
    return 0;
}
