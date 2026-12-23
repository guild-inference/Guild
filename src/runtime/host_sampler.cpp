#include "guild/runtime/host_sampler.hpp"
#include "guild/runtime/types.hpp"

#include <algorithm>
#include <cmath>
#include <unordered_map>
#include <utility>

namespace guild::runtime {

float philox_uniform(uint64_t seed, uint64_t counter) {
    uint32_t c0 = (uint32_t) counter, c1 = (uint32_t) (counter >> 32);
    uint32_t c2 = (uint32_t) seed, c3 = (uint32_t) (seed >> 32);
    for (uint32_t k = 0; k < 10; ++k) {
        const uint64_t p0 = (uint64_t) 0x9E3779B9u * c0, p1 = (uint64_t) 0xBB67AE85u * c2;
        const uint32_t n0 = (uint32_t) (p1 >> 32) ^ c1 ^ k, n2 = (uint32_t) (p0 >> 32) ^ c3;
        c1 = (uint32_t) p1;
        c3 = (uint32_t) p0;
        c0 = n0;
        c2 = n2;
    }
    return (float) (c0 >> 8) * (1.0f / 16777216.0f);
}

int32_t sample_on_host(const float* logits, int32_t n_vocab, const GenerationRequest& req,
                       const std::vector<int32_t>& history, uint64_t seed, uint64_t counter) {
    constexpr int kWidest = 64;      // the device sampler's longest candidate list
    constexpr size_t kWindow = 4096; // and its longest penalty window

    std::unordered_map<int32_t, int> seen;
    if (req.penalty_last_n > 0 &&
        (req.penalty_repeat != 1.0f || req.penalty_freq != 0.0f || req.penalty_present != 0.0f)) {
        const size_t n = std::min({(size_t) req.penalty_last_n, kWindow, history.size()});
        for (size_t i = history.size() - n; i < history.size(); ++i)
            ++seen[history[i]];
    }
    const auto score = [&](int32_t id) {
        float l = logits[id];
        const auto it = seen.empty() ? seen.end() : seen.find(id);
        if (it != seen.end()) {
            l = l <= 0.0f ? l * req.penalty_repeat : l / req.penalty_repeat;
            l -= (float) it->second * req.penalty_freq + req.penalty_present;
        }
        return l;
    };
    if (!(req.temperature > 0.0f)) {
        int32_t best = 0;
        float top = score(0);
        for (int32_t id = 1; id < n_vocab; ++id)
            if (const float s = score(id); s > top) {
                top = s;
                best = id;
            }
        return best;
    }

    // the k best, best first, the lower id first among equals
    using Entry = std::pair<float, int32_t>;
    const auto before = [](const Entry& a, const Entry& b) {
        return a.first > b.first || (a.first == b.first && a.second < b.second);
    };
    const int k = std::min(n_vocab, req.top_k > 0 && req.top_k < kWidest ? req.top_k : kWidest);
    std::vector<Entry> top; // a heap whose front is the worst entry kept
    top.reserve((size_t) k + 1);
    for (int32_t id = 0; id < n_vocab; ++id) {
        const Entry e{score(id), id};
        if ((int) top.size() == k && !before(e, top.front()))
            continue;
        top.push_back(e);
        std::push_heap(top.begin(), top.end(), before);
        if ((int) top.size() > k) {
            std::pop_heap(top.begin(), top.end(), before);
            top.pop_back();
        }
    }
    std::sort(top.begin(), top.end(), before);

    size_t keep = top.size();
    const double best = top[0].first;
    if (req.top_p < 1.0f) {
        double sum = 0.0, cum = 0.0;
        for (const Entry& e : top)
            sum += std::exp((double) e.first - best);
        for (size_t i = 0; i < top.size(); ++i) {
            cum += std::exp((double) top[i].first - best) / sum;
            if (cum >= (double) req.top_p) {
                keep = i + 1;
                break;
            }
        }
    }
    if (req.min_p > 0.0f) {
        const float floor = top[0].first + std::log(req.min_p);
        for (size_t i = 1; i < keep; ++i) // the best one stays, whatever min_p asks for
            if (top[i].first < floor) {
                keep = i;
                break;
            }
    }
    const float inv_t = 1.0f / req.temperature;
    const double hottest = top[0].first * inv_t;
    double sum = 0.0, cum = 0.0;
    for (size_t i = 0; i < keep; ++i)
        sum += std::exp((double) (top[i].first * inv_t) - hottest);
    const double u = philox_uniform(seed, counter);
    for (size_t i = 0; i < keep; ++i) {
        cum += std::exp((double) (top[i].first * inv_t) - hottest) / sum;
        if (u < cum)
            return top[i].second;
    }
    return top[keep - 1].second;
}

} // namespace guild::runtime
