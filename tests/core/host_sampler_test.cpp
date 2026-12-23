// tests/core/host_sampler_test.cpp - runtime::sample_on_host against the serial chain of src/kernels/sampler_parity.cpp
// (the reference the CUDA sampler is held to), restated here without its device types: same penalties, cuts and draw.
#include "guild/runtime/host_sampler.hpp"
#include "guild/runtime/types.hpp"
#include "../check.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <set>
#include <utility>
#include <vector>

using guild::runtime::GenerationRequest;

namespace {

int plain(const std::vector<float>& l, const std::vector<int32_t>& hist, const GenerationRequest& p, uint64_t seed,
          uint64_t counter) {
    std::vector<int32_t> window;
    if (p.penalty_last_n > 0)
        window.assign(hist.end() - std::min<std::ptrdiff_t>(p.penalty_last_n, (std::ptrdiff_t) hist.size()),
                      hist.end());
    std::vector<std::pair<float, int>> all;
    for (int v = 0; v < (int) l.size(); ++v) {
        const int count = (int) std::count(window.begin(), window.end(), v);
        float x = l[(size_t) v];
        if (count > 0) {
            x = x <= 0.0f ? x * p.penalty_repeat : x / p.penalty_repeat;
            x -= (float) count * p.penalty_freq + p.penalty_present;
        }
        all.emplace_back(x, v);
    }
    std::stable_sort(all.begin(), all.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    if (p.temperature <= 0.0f)
        return all[0].second;
    size_t n = std::min<size_t>(all.size(), p.top_k > 0 && p.top_k < 64 ? (size_t) p.top_k : 64);
    if (p.top_p < 1.0f) {
        double sum = 0, cum = 0;
        for (size_t i = 0; i < n; ++i)
            sum += std::exp((double) all[i].first - all[0].first);
        for (size_t i = 0; i < n; ++i) {
            cum += std::exp((double) all[i].first - all[0].first) / sum;
            if (cum >= (double) p.top_p) {
                n = i + 1;
                break;
            }
        }
    }
    if (p.min_p > 0.0f)
        while (n > 1 && all[n - 1].first < all[0].first + std::log(p.min_p))
            --n;
    double sum = 0, cum = 0;
    const float inv = 1.0f / p.temperature;
    for (size_t i = 0; i < n; ++i)
        sum += std::exp((double) (all[i].first * inv) - (double) (all[0].first * inv));
    for (size_t i = 0; i < n; ++i) {
        cum += std::exp((double) (all[i].first * inv) - (double) (all[0].first * inv)) / sum;
        if ((double) guild::runtime::philox_uniform(seed, counter) < cum)
            return all[i].second;
    }
    return all[n - 1].second;
}

} // namespace

int main() {
    std::mt19937 bits(1);
    int sampled = 0;
    for (int round = 0; round < 400; ++round) {
        const int n = 1 + (int) (bits() % 300);
        std::vector<float> l((size_t) n);
        for (float& x : l) // coarse values: ties at every rank
            x = (float) ((int) (bits() % 81) - 40) * 0.25f;
        std::vector<int32_t> hist;
        for (int i = 0; i < 50; ++i)
            hist.push_back((int32_t) (bits() % (uint32_t) n));
        GenerationRequest r;
        r.temperature = round % 5 == 0 ? 0.0f : 0.1f + 0.3f * (float) (bits() % 7);
        r.top_k = (int) (bits() % 4) * 21;
        r.top_p = bits() % 2 ? 1.0f : 0.3f + 0.1f * (float) (bits() % 7);
        r.min_p = bits() % 2 ? 0.0f : 0.05f * (float) (bits() % 5);
        if (round % 8 == 0)
            r.min_p += 1.0f; // no candidate is that good: the best one is taken
        r.penalty_last_n = (int) (bits() % 3) * 20;
        r.penalty_repeat = bits() % 2 ? 1.0f : 1.3f;
        r.penalty_freq = bits() % 2 ? 0.0f : 0.4f;
        r.penalty_present = bits() % 2 ? 0.0f : 0.7f;
        const uint64_t seed = bits(), counter = bits() % 5000;
        const int got = guild::runtime::sample_on_host(l.data(), n, r, hist, seed, counter);
        CHECK(got == plain(l, hist, r, seed, counter));
        sampled += r.temperature > 0.0f;
    }
    // the caps of the device sampler: of 200 equal scores only the first 64 can come out, whatever top_k says, and a
    // penalty looks back 4096 tokens at most
    {
        const std::vector<float> equal(200, 1.0f);
        GenerationRequest r;
        r.temperature = 1.0f;
        for (const int k : {0, 64, 100, 1000}) {
            r.top_k = k;
            std::set<int32_t> seen;
            for (uint64_t c = 0; c < 2000; ++c)
                seen.insert(guild::runtime::sample_on_host(equal.data(), 200, r, {}, 7, c));
            CHECK(seen.size() == 64 && *seen.rbegin() == 63);
        }
        std::vector<float> l(10, 0.0f);
        l[3] = 5.0f;
        GenerationRequest p;
        p.penalty_last_n = 100000;
        p.penalty_present = 10.0f;
        std::vector<int32_t> hist(5000, 1);
        hist[5000 - 4096] = 3; // the oldest token inside
        CHECK(guild::runtime::sample_on_host(l.data(), 10, p, hist, 0, 0) != 3);
        std::swap(hist[5000 - 4096], hist[5000 - 4097]); // now just outside
        CHECK(guild::runtime::sample_on_host(l.data(), 10, p, hist, 0, 0) == 3);
    }
    // the CUDA sampler's draws (philox_uniform in guild-kernels-cuda's sampler.cu), as the 24-bit integers they are
    const auto draw = [](uint64_t seed, uint64_t counter) {
        return (int) (guild::runtime::philox_uniform(seed, counter) * 16777216.0f);
    };
    CHECK(draw(0, 0) == 16079353 && draw(1234, 19) == 15245632);
    CHECK(draw(0xDEADBEEFCAFEF00Dull, (1ull << 32) + 7) == 16347758);
    // the draw is uniform enough to use, and depends on both the seed and the counter
    double mean = 0;
    for (uint64_t i = 0; i < 4096; ++i) {
        const float u = guild::runtime::philox_uniform(9, i);
        CHECK(u >= 0.0f && u < 1.0f);
        mean += u / 4096.0;
    }
    CHECK(std::fabs(mean - 0.5) < 0.02);
    CHECK(guild::runtime::philox_uniform(9, 1) != guild::runtime::philox_uniform(10, 1));
    std::printf("host_sampler_test: 400 requests (%d sampled) match the serial reference PASS\n", sampled);
    return 0;
}
