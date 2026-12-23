// tests/metal/metal_engine_test.cpp - the Metal engine on small random qwen35moe models, against the plain double
// precision model of qwen35_reference.hpp: token by token, in windows of uneven sizes, and across snapshots.
// Exit 77: no GPU the engine runs on.
#include "guild/artifact/gguf_reader.hpp"
#include "guild/metal/device.hpp"
#include "guild/metal/qwen35.hpp"
#include "../check.hpp"
#include "qwen35_reference.hpp"
#include "temp_dir.hpp"
#include "tiny_qwen35moe.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fcntl.h>
#include <filesystem>
#include <initializer_list>
#include <libproc.h>
#include <random>
#include <string>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

namespace fs = std::filesystem;
using guild::metal::Qwen35Engine;
using guild::metal::Qwen35Options;
using Logits = std::vector<float>;
using Cut = std::vector<size_t>; ///< a prompt's windows

template <class A, class B> double worst(const A& a, const B& b) {
    CHECK(a.size() == b.size());
    double d = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        CHECK(std::isfinite((double) a[i]));
        d = std::max(d, std::fabs((double) a[i] - (double) b[i]));
    }
    return d;
}

void load(Qwen35Engine& e, const std::string& path, const Qwen35Options& o) {
    std::string err;
    const bool ok = e.load(path, o, err);
    if (!ok)
        std::fprintf(stderr, "%s: %s\n", path.c_str(), err.c_str());
    CHECK(ok);
}

Qwen35Options context(int64_t tokens) {
    Qwen35Options o;
    o.max_context = tokens;
    return o;
}

Logits read(Qwen35Engine& e, const std::vector<int32_t>& ids, size_t from, size_t to) {
    std::string err;
    Logits l((size_t) e.geometry().n_vocab);
    const bool ok = e.forward(&ids[from], (int) (to - from), l.data(), err);
    if (!ok)
        std::fprintf(stderr, "%s\n", err.c_str());
    CHECK(ok);
    return l;
}

// The logits reach about 17 in these models.  The bound leaves room for single precision through a few layers - 0.0004
// was the most seen on an M6 - and is far below what a wrong kernel gives.
constexpr double kClose = 2e-3;

/// The most the logits of the model at `path` differ from the reference's: after every token, read one at a time, and
/// after every window of each cut of the prompt.
double from_reference(const std::string& path, const std::vector<int32_t>& ids, const std::vector<Cut>& cuts) {
    reference::Qwen35 plain(path);
    std::vector<reference::Row> want;
    for (int32_t id : ids)
        want.push_back(plain.next(id));
    Qwen35Engine e;
    load(e, path, context((int64_t) ids.size())); // the last cell of the cache is used too
    double most = 0;
    for (size_t i = 0; i < ids.size(); ++i)
        most = std::max(most, worst(read(e, ids, i, i + 1), want[i]));
    CHECK(e.position() == (int64_t) ids.size());
    for (const Cut& cut : cuts) {
        e.reset();
        size_t at = 0;
        for (size_t n : cut) {
            const Logits l = read(e, ids, at, at + n);
            at += n;
            most = std::max(most, worst(l, want[at - 1]));
        }
        CHECK(at == ids.size());
    }
    return most;
}

void close(const std::string& what, double difference) {
    std::printf("  %-34s worst difference %.2g\n", what.c_str(), difference);
    CHECK(difference < kClose);
}

// Each weight format from the file's type number to the logits: the usual ones in windows shorter than, equal to and
// longer than the convolution, the others on a smaller model.  (Q2_0 is left to the kernel test: ggml cannot write it.)
void test_formats(const fs::path& dir) {
    const auto check = [&](tiny::Config c, int type, int tokens, const std::vector<Cut>& cuts) {
        c.weights = (ggml_type) type;
        const std::string name = ggml_type_name(c.weights), path = (dir / (name + ".gguf")).string();
        tiny::write_model(path, c);
        close(name, from_reference(path, tiny::prompt(tokens, c.n_vocab), cuts));
    };
    for (const int type : {0, 8, 12, 14})
        check({}, type, 40, {{1, 2, 3, 4, 7, 23}, {33, 1, 6}, {8, 32}, {9, 31}, {40}});
    tiny::Config small;
    small.n_layer = small.interval = 2;
    small.n_expert = 4;
    small.n_active = 2;
    for (const int type : {1, 2, 3, 6, 7, 10, 11, 13, 20, 23, 30})
        check(small, type, 33, {{33}});
}

// Dimensions drawn one by one: query heads that share a key head by one to four, layers of either kind only, no shared
// expert, convolutions of one token to eight, widths that fill no SIMD group.  A real model has none of them, but the
// engine takes such files, and each kernel has its edges there.
void test_shapes(const fs::path& dir) {
    const std::string path = (dir / "shape.gguf").string();
    double most = 0;
    for (uint32_t seed = 0; seed < 12; ++seed) {
        std::mt19937 bits(seed);
        const auto pick = [&](std::initializer_list<int> of) { return of.begin()[bits() % of.size()]; };
        tiny::Config c;
        c.weights = seed % 2 == 0 ? GGML_TYPE_F32 : GGML_TYPE_BF16;
        c.n_embd = pick({16, 48, 64, 208});
        c.n_vocab = pick({300, 384});
        c.n_head_kv = pick({1, 2, 3});
        c.n_head = c.n_head_kv * pick({1, 2, 3, 4});
        c.rot = pick({2, 62, 64, 256});
        c.n_expert = pick({1, 5, 31, 33, 100});
        c.n_active = 1 + (int) (bits() % (uint32_t) std::min(c.n_expert, 9));
        c.n_ff = pick({16, 48, 64, 128});
        c.n_ff_shared = pick({0, 16, 112, 128});
        c.state = pick({16, 48, 128, 144});
        c.h_k = pick({1, 2, 3});
        c.h_v = c.h_k * pick({1, 2, 3});
        c.conv = pick({1, 2, 4, 5, 8});
        c.n_layer = pick({1, 2, 3, 5});
        c.interval = pick({1, 2, 3, 4});
        c.seed = seed;
        tiny::write_model(path, c);
        const std::vector<int32_t> ids = tiny::prompt(40, c.n_vocab, seed);
        Cut cut;
        for (size_t left = ids.size(); left > 0; left -= cut.back())
            cut.push_back(std::min((size_t) pick({1, 3, 7, 16, 17, 33}), left));
        const double d = from_reference(path, ids, {cut});
        if (d >= kClose)
            std::fprintf(stderr, "shape %u is off by %.2g\n", seed, d);
        most = std::max(most, d);
    }
    close("12 random shapes", most);
}

// What else a file may hold: small tensors as half floats, an even number of query heads that do not pair up over their
// key heads, a layer pattern of its own, a draft layer that is not run, and activations so small that the epsilon of
// every norm shows.
void test_variants(const fs::path& dir) {
    const std::string path = (dir / "variant.gguf").string();
    const auto check = [&](const char* what, auto&& change) {
        tiny::Config c;
        change(c);
        tiny::write_model(path, c);
        close(what, from_reference(path, tiny::prompt(20, c.n_vocab), {{20}, {3, 17}}));
    };
    check("norms in F16", [](tiny::Config& c) { c.small = GGML_TYPE_F16; });
    check("norms in BF16", [](tiny::Config& c) { c.small = GGML_TYPE_BF16; });
    check("three query heads a key head", [](tiny::Config& c) { c.n_head = 6; });
    check("a flag per layer", [](tiny::Config& c) { c.recurrent = {1, 0, 0, 1}; });
    check("a draft layer", [](tiny::Config& c) { c.draft_layers = 1; });
    check("both", [](tiny::Config& c) { c.draft_layers = 1, c.recurrent = {1, 0, 0, 1}; });
    check("small projections", [](tiny::Config& c) { c.projection_gain = 0.0005; });
}

// The same weights in two files, in several overlapping buffers as a file past Metal's largest is read, and without the
// optional width keys: the same bits.
void test_files(const fs::path& dir) {
    tiny::Config c;
    const std::string path = (dir / "whole.gguf").string();
    tiny::write_model(path, c);
    const std::vector<int32_t> ids = tiny::prompt(20, c.n_vocab);
    const auto logits = [&](const std::string& file, const Qwen35Options& o) {
        Qwen35Engine e;
        load(e, file, o);
        CHECK(e.geometry().n_ff == c.n_ff && e.geometry().n_ff_shared == c.n_ff_shared);
        return read(e, ids, 0, ids.size());
    };
    const Logits want = logits(path, context(32));
    CHECK(logits(tiny::write_split_model((dir / "split").string(), c), context(32)) == want);
    Qwen35Options pieces = context(32);
    for (const uint64_t view : {4u << 20, 8u << 20, 20u << 20}) {
        pieces.largest_view = view;
        CHECK(logits(path, pieces) == want);
    }
    pieces.largest_view = 1 << 20; // less than the largest tensor
    Qwen35Engine e;
    std::string err;
    CHECK(!e.load(path, pieces, err) && err.find("largest buffer") != std::string::npos);
    c.width_keys = false;
    const std::string bare = (dir / "bare.gguf").string();
    tiny::write_model(bare, c);
    CHECK(logits(bare, context(32)) == want);
}

// The file is locked in memory while the engine is used, given back when it is not, and locked again with the next
// token.  The scores do not depend on it, nor on whether the file was in memory to begin with.
void test_memory(const fs::path& dir) {
    tiny::Config c;
    const std::vector<int32_t> ids = tiny::prompt(20, c.n_vocab);
    const std::string whole = (dir / "memory.gguf").string();
    tiny::write_model(whole, c);
    const auto soon = [](auto&& so) {
        for (int i = 0; i < 3000 && !so(); ++i)
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        return so();
    };
    Logits want;
    for (const std::string& path : {whole, tiny::write_split_model((dir / "memory").string(), c)}) {
        uint64_t bytes = 0;
        for (const std::string& shard : guild::gguf_split_paths(path)) {
            const guild::GgufFile f(shard);
            bytes += f.file_size();
            // out of the page cache, which takes until what was just written has reached the disk
            const int fd = open(shard.c_str(), O_RDONLY);
            CHECK(fd >= 0 && fsync(fd) == 0 && ::close(fd) == 0);
            std::vector<char> state(f.file_size() / (size_t) getpagesize() + 1);
            CHECK(soon([&] {
                return msync((void*) f.mapping(), f.file_size(), MS_INVALIDATE) == 0 &&
                       mincore((void*) f.mapping(), f.file_size(), state.data()) == 0 &&
                       std::none_of(state.begin(), state.end(), [](char c) { return (c & MINCORE_INCORE) != 0; });
            }));
        }
        const auto locked = [] {
            rusage_info_v4 r{};
            CHECK(proc_pid_rusage(getpid(), RUSAGE_INFO_V4, (rusage_info_t*) &r) == 0);
            return r.ri_wired_size;
        };
        CHECK(soon([&] { return locked() < bytes / 4; })); // the GPU's memory of closed engines is let go late
        Qwen35Options o = context(32);
        o.keep_seconds = 0.4;
        Qwen35Engine e;
        load(e, path, o);
        CHECK(locked() >= bytes); // it had to be read from the disk, so load() has done it
        for (int turn = 0; turn < 2; ++turn) {
            e.reset();
            const Logits l = read(e, ids, 0, ids.size());
            if (want.empty())
                want = l;
            CHECK(l == want);
            CHECK(soon([&] { return locked() >= bytes; }));
            CHECK(soon([&] { return locked() < bytes / 4; }));
        }
    }
}

// Windows on both sides of the lengths from which products are batched and experts grouped, against one token at a
// time: the logits after them, and after ten more tokens, which only the state they left can explain.  More experts
// than a SIMD group has lanes, for one thread counts the rows of each.
void test_long_windows(const fs::path& dir) {
    const auto compare = [&](const char* what, const tiny::Config& c, size_t tokens, const Qwen35Options& o,
                             std::initializer_list<size_t> firsts) {
        const std::string path = (dir / "long.gguf").string();
        tiny::write_model(path, c);
        const std::vector<int32_t> ids = tiny::prompt((int) tokens + 10, c.n_vocab, 31);
        Qwen35Engine e;
        load(e, path, o);
        Logits single;
        for (size_t i = 0; i < tokens; ++i)
            single = read(e, ids, i, i + 1);
        const Logits after = read(e, ids, tokens, tokens + 10);
        double most = 0;
        for (const size_t first : firsts) {
            e.reset();
            Logits l;
            for (size_t at = 0; at < tokens;) {
                const size_t n = std::min({at == 0 ? first : tokens - at, (size_t) e.max_window(), tokens - at});
                l = read(e, ids, at, at + n);
                at += n;
            }
            most = std::max({most, worst(l, single), worst(read(e, ids, tokens, tokens + 10), after)});
        }
        close(what, most);
    };
    tiny::Config c;
    c.weights = GGML_TYPE_Q8_0;
    c.n_embd = 128;
    c.n_ff = 64;
    c.n_expert = 100;
    c.n_layer = 3;
    c.interval = 2;
    compare("330 tokens at once", c, 330, context(512), {330, 7, 8, 31, 32, 256});
    // every expert has rows and the window is full: the list of runs at its longest
    c.n_expert = 256;
    c.n_active = 8;
    c.n_layer = 1;
    Qwen35Options full = context(512);
    full.window = 256;
    compare("a full window, 256 experts", c, 256, full, {256});
}

void test_state(const fs::path& dir) {
    const std::string path = (dir / "state.gguf").string();
    tiny::Config c;
    tiny::write_model(path, c);
    const std::vector<int32_t> ids = tiny::prompt(40, c.n_vocab), other = tiny::prompt(40, c.n_vocab, 99);
    Qwen35Engine e;
    Qwen35Options o = context(32);
    o.window = 16;
    std::string err;
    load(e, path, o);
    CHECK(e.max_window() == 16 && e.max_context() == 32 && e.position() == 0);
    CHECK(!e.restore(err));

    // back to a snapshot after reading something else: the same bits as never having left
    read(e, ids, 0, 10);
    e.snapshot();
    const Logits straight = read(e, ids, 10, 20);
    CHECK(e.restore(err) && e.position() == 10);
    read(e, other, 0, 16);
    CHECK(e.restore(err));
    CHECK(read(e, ids, 10, 20) == straight);
    // a reset forgets both the state and the snapshot
    e.reset();
    CHECK(e.position() == 0 && !e.restore(err));
    read(e, ids, 0, 10);
    CHECK(read(e, ids, 10, 20) == straight);

    // what does not fit is refused and changes nothing
    const int32_t past = c.n_vocab, before = -1;
    CHECK(!e.forward(ids.data(), 0, nullptr, err));
    CHECK(!e.forward(ids.data(), 17, nullptr, err));
    CHECK(!e.forward(ids.data(), 13, nullptr, err) && err.find("context") != std::string::npos);
    CHECK(!e.forward(&past, 1, nullptr, err) && err.find("vocabulary") != std::string::npos);
    CHECK(!e.forward(&before, 1, nullptr, err) && err.find("vocabulary") != std::string::npos);
    CHECK(e.position() == 20);
    CHECK(e.forward(&ids[20], 12, nullptr, err) && e.position() == 32); // up to the last cell

    // the hidden state is the head's input: multiplying it by the head gives the logits
    e.reset();
    const Logits l = read(e, ids, 0, 5);
    std::vector<float> hidden((size_t) c.n_embd);
    e.last_hidden(hidden.data());
    const guild::GgufFile f(path);
    const float* head = (const float*) f.tensor_data(*f.find("output.weight"));
    for (int v = 0; v < c.n_vocab; ++v) {
        double s = 0;
        for (int i = 0; i < c.n_embd; ++i)
            s += (double) head[(size_t) v * c.n_embd + i] * hidden[(size_t) i];
        CHECK(std::fabs(s - l[(size_t) v]) < 1e-4);
    }
}

// A model the engine cannot run is refused with the reason, not run wrongly.
void test_refusals(const fs::path& dir) {
    const auto refused = [&](const char* part, int64_t tokens, auto&& change) {
        const std::string path = (dir / "refused.gguf").string();
        tiny::Config c;
        change(c);
        tiny::write_model(path, c);
        Qwen35Engine e;
        std::string err;
        const bool loaded = e.load(path, context(tokens), err);
        if (loaded || err.find(part) == std::string::npos)
            std::fprintf(stderr, "expected '%s': %s\n", part, loaded ? "loaded" : err.c_str());
        CHECK(!loaded && err.find(part) != std::string::npos);
    };
    using C = tiny::Config;
    using W = tiny::Writer;
    refused("RoPE scaling", 32, [](C& c) { c.extra = [](W& w) { w.str("qwen35moe.rope.scaling.type", "yarn"); }; });
    refused("expert weights", 32, [](C& c) { c.extra = [](W& w) { w.f32("qwen35moe.expert_weights_scale", 2.0f); }; });
    refused("shape", 32, [](C& c) { c.extra = [](W& w) { w.u32("qwen35moe.attention.head_count_kv", 4); }; });
    refused("recurrent_layers", 32, [](C& c) {
        c.extra = [](W& w) { w.bools("qwen35moe.attention.recurrent_layers", {1, 0, 1}); }; // of four layers
    });
    refused("do not read yet", 32, [](C& c) { c.weights = GGML_TYPE_IQ3_XXS; });
    // a cache no GPU can hold, before anything is allocated
    refused("exceed", 1 << 30, [](C& c) { c.context_length = 1 << 30; });
    Qwen35Engine e;
    std::string err;
    CHECK(!e.load((dir / "missing.gguf").string(), context(32), err) && !err.empty());
}

// Activations that are not numbers: the logits say so.  No kernel may turn a NaN into an address, which the validated
// run of this test would stop at, and nothing of it outlives a reset.
void test_not_a_number(const fs::path& dir) {
    const std::string path = (dir / "nan.gguf").string();
    tiny::Config c;
    std::vector<int32_t> ids = tiny::prompt(300, 256);
    c.nan_token = 300;
    tiny::write_model(path, c);
    Qwen35Engine e;
    load(e, path, context(512));
    const Logits want = read(e, ids, 0, 20);
    std::string err;
    Logits l((size_t) c.n_vocab);
    ids[0] = c.nan_token;
    for (const int n : {1, 20, std::min(300, e.max_window())}) {
        e.reset();
        CHECK(e.forward(ids.data(), n, l.data(), err));
        CHECK(std::isnan(l[0]));
    }
    ids[0] = tiny::prompt(1, 256)[0];
    e.reset();
    CHECK(read(e, ids, 0, 20) == want);
}

} // namespace

int main() {
    guild::metal::DeviceInfo info;
    std::string reason;
    if (!guild::metal::describe_device(info, reason)) {
        std::fprintf(stderr, "metal_engine_test skipped: %s\n", reason.c_str());
        return 77;
    }
    static const TempDir dir("metal-engine");
    test_formats(dir.path());
    test_shapes(dir.path());
    test_variants(dir.path());
    test_files(dir.path());
    test_long_windows(dir.path());
    test_memory(dir.path());
    test_state(dir.path());
    test_refusals(dir.path());
    test_not_a_number(dir.path());
    std::printf("metal_engine_test PASS on %s\n", info.name.c_str());
    return 0;
}
