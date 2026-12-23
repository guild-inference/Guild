// tests/metal/metal_runtime_test.cpp - GuildModel and GuildSession on the Metal engine: what the commands and the
// server rely on, on a small random model.  Exit 77: no GPU the engine runs on.
#include "guild/artifact/gguf_reader.hpp"
#include "guild/metal/device.hpp"
#include "guild/model/archetype.hpp"
#include "guild/runtime/host_sampler.hpp"
#include "guild/runtime/model.hpp"
#include "guild/runtime/session.hpp"
#include "guild/server/native_engine.hpp"
#include "../check.hpp"
#include "temp_dir.hpp"
#include "tiny_qwen35moe.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

using namespace guild;
using runtime::GenerationRequest;
using runtime::GuildModel;
using runtime::GuildSession;
using runtime::RuntimeTelemetry;
namespace fs = std::filesystem;

namespace {

struct Run {
    std::vector<int32_t> ids;
    std::vector<std::string> pieces; ///< the text each event brought
    std::string text;
    RuntimeTelemetry tel;
};

Run generate(GuildSession& s, const GenerationRequest& req) {
    Run r;
    std::string err;
    const bool ok = s.generate(
        req,
        [&](const runtime::TokenEvent& e) {
            if (e.token_id >= 0)
                r.ids.push_back(e.token_id);
            r.pieces.push_back(e.text);
            r.text += e.text;
            return true;
        },
        r.tel, err);
    if (!ok)
        std::fprintf(stderr, "generate: %s\n", err.c_str());
    CHECK(ok && err.empty());
    CHECK((int) r.ids.size() == r.tel.completion_tokens);
    return r;
}

/// How far the scores after `prompt`, read from whatever the session holds, are from a cold start's.  What a tiny
/// random model generates hardly depends on its context, so equal tokens do not show that a warm start was right;
/// scores do.
double from_cold(GuildSession& s, const std::vector<int32_t>& prompt, int64_t& cached) {
    runtime::ScoreRequest req;
    runtime::ScoreResult warm, cold;
    std::string err;
    req.tokens = prompt;
    CHECK(s.score(req, warm, err));
    cached = warm.cached_tokens;
    s.reset();
    CHECK(s.score(req, cold, err) && cold.cached_tokens == 0);
    double d = 0;
    for (size_t i = 0; i < cold.logits.size(); ++i)
        d = std::max(d, (double) std::fabs(warm.logits[i] - cold.logits[i]));
    return d;
}

std::string refusal(GuildSession& s, const GenerationRequest& req) {
    RuntimeTelemetry tel;
    std::string err;
    CHECK(!s.generate(req, nullptr, tel, err) && tel.finish_reason == "error" && !err.empty());
    return err;
}

std::unique_ptr<GuildModel> load(const std::string& path, std::string& err, int64_t context = 128) {
    runtime::ModelPaths paths;
    paths.primary_model_path = path;
    memory::ExecutionPlan plan;
    plan.context_length = context;
    return GuildModel::load(paths, model::ModelDescriptor{}, plan, err);
}

void test_load_failures(const fs::path& dir) {
    const auto refused = [](const std::string& path, const std::string& part, int64_t context = 128) {
        std::string err;
        const auto m = load(path, err, context);
        if (m || err.find(part) == std::string::npos)
            std::fprintf(stderr, "load of '%s' said: %s\n", path.c_str(), err.c_str());
        CHECK(!m && err.find(part) != std::string::npos);
    };
    refused("", "path is required");
    refused((dir / "none.gguf").string(), "cannot open");
    refused((dir / "model-00001-of-00002.gguf").string(), "shard");
    const std::string text = (dir / "text.gguf").string();
    std::ofstream(text) << "this is not a model, but it is long enough to look for a header in";
    refused(text, "not a GGUF");
    refused((dir / "good.gguf").string(), "context length", 0);
    // a file cut short: the tensor is named instead of read past the end
    const std::string cut = (dir / "cut.gguf").string();
    fs::copy_file(dir / "good.gguf", cut);
    fs::resize_file(cut, fs::file_size(cut) / 2);
    refused(cut, "does not fit its file");
    // another model's tokenizer
    tiny::Config c;
    c.n_tokens = 380;
    const std::string other = (dir / "other.gguf").string();
    tiny::write_model(other, c);
    refused(other, "380 tokens");
}

void test_generation(GuildModel& m) {
    const auto s = m.create_session();
    CHECK(s && s->max_context() == 128 && m.is_ready());
    CHECK(!m.create_session(129));

    GenerationRequest req;
    req.prompt_tokens = tiny::prompt(20, 256);
    req.max_new_tokens = 12;
    const Run first = generate(*s, req);
    CHECK(first.tel.prompt_tokens == 20 && first.tel.cached_prompt_tokens == 0);
    CHECK(first.ids.size() == 12 && first.tel.finish_reason == "length");

    // the same request again reads nothing and gives the same tokens; so does a cold one, which reads everything
    const Run again = generate(*s, req);
    CHECK(again.ids == first.ids && again.tel.cached_prompt_tokens == 20);
    s->reset();
    const Run cold = generate(*s, req);
    CHECK(cold.ids == first.ids && cold.tel.cached_prompt_tokens == 0);

    // a prompt that goes on from the last one and its answer reads only the new tokens: the answer's last one, which
    // was never fed, and what follows it
    std::vector<int32_t> next = req.prompt_tokens;
    next.insert(next.end(), first.ids.begin(), first.ids.end());
    next.push_back(42);
    int64_t cached = 0;
    CHECK(from_cold(*s, next, cached) < 1e-3 && cached == 20 + 11);
    // one that parts from it at the last token held goes back to the snapshot
    generate(*s, req);
    next.resize(20 + 11);
    next.back() = (next.back() + 1) % 256;
    next.insert(next.end(), {4, 5, 6});
    CHECK(from_cold(*s, next, cached) < 1e-3 && cached == 20);
    // and after a reset nothing is held, not even for a prompt that goes on
    generate(*s, req);
    s->reset();
    GenerationRequest longer = req;
    longer.prompt_tokens.push_back(first.ids[0]);
    CHECK(generate(*s, longer).tel.cached_prompt_tokens == 0);

    // sampling: a seed fixes the draw, another seed changes it
    req.temperature = 1.0f;
    req.seed = 5;
    const Run drawn = generate(*s, req);
    CHECK(generate(*s, req).ids == drawn.ids);
    req.seed = 6;
    CHECK(generate(*s, req).ids != drawn.ids);
    req.temperature = 0.0f;

    // no limit named: the rest of the context, or of the session's own shorter one, not an error
    req.max_new_tokens = 32768;
    const Run full = generate(*s, req);
    CHECK(full.tel.finish_reason == "stop" || full.ids.size() == 128 - 20);
    const auto brief = m.create_session(40);
    CHECK(generate(*brief, req).ids.size() == 40 - 20);
    req.prompt_tokens = tiny::prompt(40, 256);
    CHECK(refusal(*brief, req).find("context") != std::string::npos);
}

// Each token is the sampler's pick from the scores after the text so far, drawn at the position of its last token and
// penalised for all of it.
void test_draws(GuildModel& m) {
    const auto s = m.create_session();
    for (const bool penalties : {false, true}) {
        GenerationRequest req;
        req.prompt_tokens = tiny::prompt(60, 256, 1);
        req.max_new_tokens = 10;
        req.seed = 1234;
        if (penalties) { // on a prompt with most of the vocabulary: a pick that does not see it repeats something
            for (int32_t id = 0; id < 330; ++id)
                req.prompt_tokens.push_back(id * 7 % 384);
            req.penalty_last_n = 4096;
            req.penalty_present = 40.0f;
        } else {
            req.temperature = 2.0f;
        }
        s->reset();
        const Run r = generate(*s, req);
        CHECK(r.ids.size() == 10);
        runtime::ScoreRequest so_far;
        so_far.tokens = req.prompt_tokens;
        for (const int32_t id : r.ids) {
            runtime::ScoreResult scores;
            std::string err;
            CHECK(s->score(so_far, scores, err));
            CHECK(id == runtime::sample_on_host(scores.logits.data(), 384, req, so_far.tokens, req.seed,
                                                so_far.tokens.size() - 1));
            CHECK(!penalties || std::find(so_far.tokens.begin(), so_far.tokens.end(), id) == so_far.tokens.end());
            so_far.tokens.push_back(id);
        }
    }
}

void test_chat(GuildModel& m) {
    const auto s = m.create_session();
    const auto& tok = m.tokenizer();
    CHECK(tok.is_loaded() && tok.vocab_size() == 384 && tok.chat_template().is_loaded());
    GenerationRequest req;
    req.prompt = "<|im_start|>user\nthe other<|im_end|>\n<|im_start|>assistant\n";
    req.max_new_tokens = 16;
    const Run one = generate(*s, req);

    // the next turn renders the answer in its own way; the tokens up to the assistant marker are still not read again
    std::vector<int32_t> held, all;
    std::string err;
    CHECK(tok.encode("<|im_start|>user\nthe other<|im_end|>\n<|im_start|>", held, true, err));
    req.prompt += "rewritten<|im_end|>\n<|im_start|>user\nand then<|im_end|>\n<|im_start|>assistant\n";
    CHECK(tok.encode(req.prompt, all, true, err));
    const Run two = generate(*s, req);
    CHECK(two.tel.cached_prompt_tokens == (int) held.size() && two.tel.prompt_tokens == (int) all.size());
    s->reset();
    CHECK(generate(*s, req).ids == two.ids);

    // a stop string ends the answer with the piece that completes it
    size_t last = 1;
    while (last < one.ids.size() && one.pieces[last].empty())
        ++last;
    CHECK(last + 1 < one.ids.size());
    req.prompt = "<|im_start|>user\nthe other<|im_end|>\n<|im_start|>assistant\n";
    req.stop = {"never said", one.pieces[last]};
    const Run stopped = generate(*s, req);
    CHECK(stopped.tel.finish_reason == "stop" && stopped.ids.size() <= last + 1);
    CHECK(stopped.pieces.back() == one.pieces[last]);
    // also one that begins in one piece and ends in the next
    size_t second = 1;
    while (second < one.ids.size() && (one.pieces[second].empty() || one.pieces[second - 1].empty()))
        ++second;
    CHECK(second < one.ids.size());
    const std::string across = one.pieces[second - 1] + one.pieces[second];
    req.stop = {across};
    const Run spanned = generate(*s, req);
    CHECK(spanned.tel.finish_reason == "stop" && spanned.ids.size() <= second + 1);
    CHECK(spanned.text.size() >= across.size() &&
          spanned.text.compare(spanned.text.size() - across.size(), across.size(), across) == 0);
}

// The pieces add up to the answer's text, down to the bytes of a character its last token left unfinished.
void test_unfinished_text(GuildModel& m) {
    const auto s = m.create_session();
    int unfinished = 0;
    for (uint64_t seed = 0; seed < 40; ++seed) {
        GenerationRequest req;
        req.prompt_tokens = tiny::prompt(5, 256);
        req.max_new_tokens = 3;
        req.temperature = 8.0f;
        req.seed = seed;
        const Run r = generate(*s, req);
        if (r.tel.finish_reason == "stop")
            continue;
        const auto d = m.tokenizer().create_incremental_decoder(false);
        std::string want;
        for (const int32_t id : r.ids)
            want += d->add(id);
        const std::string rest = d->flush();
        unfinished += !rest.empty();
        CHECK(r.text == want + rest);
    }
    CHECK(unfinished > 0);
}

void test_cancel(GuildModel& m) {
    const auto s = m.create_session();
    GenerationRequest req;
    req.prompt_tokens = tiny::prompt(8, 256);
    req.max_new_tokens = 64;
    RuntimeTelemetry tel;
    std::string err;
    int seen = 0;
    CHECK(s->generate(req, [&](const runtime::TokenEvent&) { return ++seen < 3; }, tel, err));
    CHECK(seen == 3 && tel.finish_reason == "cancel" && tel.completion_tokens == 3);
    seen = 0;
    CHECK(s->generate(
        req,
        [&](const runtime::TokenEvent&) {
            if (++seen == 2)
                std::thread([&] { s->cancel(); }).join();
            return true;
        },
        tel, err));
    CHECK(seen == 2 && tel.finish_reason == "cancel");
    // a cancelled prompt leaves a state the next request can go on from
    req.prompt_tokens = tiny::prompt(100, 256, 8);
    req.cancel_flag = std::make_shared<std::atomic<bool>>(true);
    req.max_new_tokens = 4;
    CHECK(s->generate(req, nullptr, tel, err) && tel.finish_reason == "cancel" && tel.completion_tokens == 0);
    req.cancel_flag.reset();
    // and the cancel was that request's alone
    const Run resumed = generate(*s, req);
    CHECK(resumed.ids.size() == 4);
    s->reset();
    CHECK(generate(*s, req).ids == resumed.ids);
}

// A prompt of several windows: its progress, and stopping it between two of them.
void test_long_prompt(GuildModel& m) {
    const auto s = m.create_session();
    const int window = (int) m.config().prefill_chunk;
    GenerationRequest req;
    req.max_new_tokens = 1;
    RuntimeTelemetry tel;
    std::string err;
    std::vector<int64_t> at;
    const auto note = [&](const auto& p) {
        CHECK(p.total == (int64_t) req.prompt_tokens.size());
        at.push_back(p.pos);
    };
    req.prompt_tokens = tiny::prompt(2 * window + 50, 256, 8);
    CHECK(s->generate(req, nullptr, tel, err, note));
    CHECK(at == std::vector<int64_t>({window, 2 * window, 2 * window + 50}));
    at.clear();
    req.prompt_tokens.push_back(7); // the tokens held count as read
    CHECK(s->generate(req, nullptr, tel, err, note));
    CHECK(at == std::vector<int64_t>({2 * window + 51}));

    // stopped after the second window, the next request goes on from exactly there
    const auto stop_after = [&](int windows) {
        s->reset();
        int calls = 0;
        req.between_chunks = [&](int64_t, int64_t, bool) { return ++calls < windows; };
        CHECK(s->generate(req, nullptr, tel, err));
        CHECK(calls == windows && tel.finish_reason == "cancel" && tel.completion_tokens == 0);
        req.between_chunks = nullptr;
    };
    req.prompt_tokens = tiny::prompt(3 * window + 50, 256, 8);
    stop_after(2);
    int64_t cached = 0;
    CHECK(from_cold(*s, req.prompt_tokens, cached) < 1e-3 && cached == 2 * window);
    // a prompt that is exactly the part that was read: the scores after it are not known, so it is read again
    stop_after(1);
    req.prompt_tokens.resize((size_t) window);
    CHECK(from_cold(*s, req.prompt_tokens, cached) < 1e-3 && cached == 0);
}

// Two sessions of one model asked at the same time answer as they do one after the other, which the server counts on.
void test_two_sessions(GuildModel& m) {
    GenerationRequest req[2];
    Run want[2];
    for (int k = 0; k < 2; ++k) {
        req[k].prompt_tokens = tiny::prompt(20, 256, k == 0 ? 3 : 9);
        req[k].max_new_tokens = 12;
        want[k] = generate(*m.create_session(), req[k]);
    }
    std::atomic<int> wrong{0};
    std::vector<std::thread> threads;
    for (int k = 0; k < 2; ++k)
        threads.emplace_back([&, k] {
            const auto s = m.create_session();
            for (int i = 0; i < 12; ++i)
                wrong += generate(*s, req[k]).ids != want[k].ids;
        });
    for (std::thread& t : threads)
        t.join();
    CHECK(wrong == 0);
}

void test_refusals(GuildModel& m) {
    const auto s = m.create_session();
    GenerationRequest good;
    good.prompt_tokens = tiny::prompt(20, 256);
    good.max_new_tokens = 4;
    generate(*s, good);
    const auto with = [](auto&& change) {
        GenerationRequest r;
        r.prompt_tokens = {1, 2, 3};
        change(r);
        return r;
    };
    CHECK(refusal(*s, with([](auto& r) { r.prompt_tokens.clear(); })).find("empty") != std::string::npos);
    CHECK(refusal(*s, with([](auto& r) { r.prompt_tokens[1] = 384; })).find("vocabulary") != std::string::npos);
    CHECK(refusal(*s, with([](auto& r) { r.prompt_tokens[1] = -1; })).find("vocabulary") != std::string::npos);
    CHECK(refusal(*s, with([](auto& r) { r.prompt_tokens = tiny::prompt(128, 256); })).find("context") !=
          std::string::npos);
    refusal(*s, with([](auto& r) { r.max_new_tokens = 0; }));
    refusal(*s, with([](auto& r) { r.temperature = -1.0f; }));
    refusal(*s, with([](auto& r) { r.top_p = 0.0f; }));
    refusal(*s, with([](auto& r) { r.top_k = -1; }));
    refusal(*s, with([](auto& r) { r.decode_strategy = "psychic"; }));
    // a refused request is not a failure of the model, and what it held is still there
    CHECK(m.is_ready() && generate(*s, good).tel.cached_prompt_tokens == 20);
}

void test_score(GuildModel& m) {
    const auto s = m.create_session();
    s->reset();
    runtime::ScoreRequest req;
    runtime::ScoreResult whole, some;
    std::string err;
    req.tokens = tiny::prompt(30, 256, 21);
    req.want_hidden = true;
    CHECK(s->score(req, whole, err) && whole.logits.size() == 384 && whole.hidden.size() == 256 &&
          whole.read_tokens == 30);
    // asked again, the same answer from what is held, and from the snapshot once something else was read after it
    GenerationRequest more;
    more.prompt_tokens = req.tokens;
    more.max_new_tokens = 3;
    for (int i = 0; i < 2; ++i) {
        CHECK(s->score(req, some, err) && some.read_tokens == 0);
        CHECK(some.logits == whole.logits && some.hidden == whole.hidden);
        s->reset();
        generate(*s, more);
    }
    req.want_hidden = false;
    req.candidates = {9, 300, 9};
    req.keep_prefix = 25;
    CHECK(s->score(req, some, err) && some.logits.size() == 3);
    CHECK(some.logits[0] == some.logits[2] && std::fabs(some.logits[1] - whole.logits[300]) < 1e-3f);
    req.tokens.resize(25); // another ending after the kept prefix
    req.tokens.push_back(77);
    CHECK(s->score(req, some, err) && some.cached_tokens == 25 && some.read_tokens == 1);
    req.keep_prefix = 26;
    CHECK(!s->score(req, some, err) && !err.empty());
}

// The memory plan for a file on this machine goes by the file: its geometry, its experts and all the bytes it holds.
void test_local_description(const std::string& path) {
    model::ModelDescriptor d;
    d.name = "mine";
    d.file_path = path;
    const uint64_t bytes = model::describe_local_gguf(d);
    const GgufFile f(path);
    CHECK(bytes == f.file_size() - f.data_start());
    CHECK(d.name == "mine" && d.file_path == path && d.arch_name == "qwen35moe");
    CHECK(d.attn.n_layers == 4 && d.attn.n_embd == 256 && d.moe.n_routed_experts == 12);
    CHECK(d.moe.expert_blob_bytes == 3 * 256 * 128 / 32 * 34); // three matrices of Q8_0
    // the experts of a draft layer, which is not run, count as the rest of the file
    tiny::Config c;
    c.weights = GGML_TYPE_Q8_0;
    c.draft_layers = 1;
    d.file_path = path + ".draft.gguf";
    tiny::write_model(d.file_path, c);
    CHECK(model::describe_local_gguf(d) > bytes && d.attn.n_layers == 4);
    CHECK(d.moe.expert_blob_bytes == 3 * 256 * 128 / 32 * 34);
    d.file_path = path + ".missing";
    d.attn.n_layers = 7;
    CHECK(model::describe_local_gguf(d) == 0 && d.attn.n_layers == 7);
}

// The file's end token ends an answer, and its text stays inside.  Without a tokenizer too, where a prompt has to be
// token ids and text is refused.
void test_end_token(const fs::path& dir) {
    const std::string path = (dir / "end.gguf").string();
    GenerationRequest req;
    req.prompt_tokens = tiny::prompt(20, 256);
    req.max_new_tokens = 12;
    std::string err;
    for (const bool vocabulary : {true, false}) {
        tiny::Config c;
        c.vocabulary = vocabulary;
        c.end_token = c.n_vocab - 1;
        const auto run = [&] {
            tiny::write_model(path, c);
            const auto m = load(path, err);
            CHECK(m && m->tokenizer().is_loaded() == vocabulary);
            const auto s = m->create_session();
            GenerationRequest text;
            text.prompt = "the other";
            text.max_new_tokens = 1;
            if (vocabulary)
                generate(*s, text);
            else
                CHECK(refusal(*s, text).find("tokenizer") != std::string::npos);
            return generate(*s, req);
        };
        const Run free = run();
        CHECK(free.ids.size() == 12 && free.tel.finish_reason == "length");
        size_t at = 1; // a token that did not come before, and has a text to keep back
        while (at < 12 && ((vocabulary && free.pieces[at].empty()) ||
                           std::count(free.ids.begin(), free.ids.begin() + (std::ptrdiff_t) at, free.ids[at]) != 0))
            ++at;
        CHECK(at < 12);
        c.end_token = free.ids[at];
        const Run ended = run();
        CHECK(ended.tel.finish_reason == "stop" && ended.ids.size() == at + 1 && ended.pieces.back().empty());
    }
}

// Scores that are not numbers end the request with an error, in the prompt or while decoding, and never an answer made
// of them.  The next request is answered as if nothing had been.
void test_not_a_number(const fs::path& dir) {
    const std::string path = (dir / "nan.gguf").string();
    tiny::Config c;
    c.nan_token = 300;
    tiny::write_model(path, c);
    std::string err;
    GenerationRequest req;
    req.prompt_tokens = tiny::prompt(20, 256);
    req.max_new_tokens = 4;
    auto m = load(path, err);
    CHECK(m);
    auto s = m->create_session();
    const Run want = generate(*s, req);
    GenerationRequest bad = req;
    bad.max_new_tokens = 1;
    bad.prompt_tokens[3] = 300;
    for (int i = 0; i < 4; ++i) { // often, but never twice in a row
        CHECK(refusal(*s, bad).find("logits") != std::string::npos && m->is_ready());
        CHECK(generate(*s, req).ids == want.ids);
    }
    s.reset();
    m.reset();
    c.nan_token = want.ids[0]; // which the prompt does not have: it is fed as the answer's first token
    CHECK(std::find(req.prompt_tokens.begin(), req.prompt_tokens.end(), c.nan_token) == req.prompt_tokens.end());
    tiny::write_model(path, c);
    m = load(path, err);
    CHECK(m && refusal(*m->create_session(), req).find("logits") != std::string::npos);
}

// A GPU failure ends the request it hits.  The next one starts from an empty state and is answered as by a model that
// never failed; a GPU that fails every time is reported.
void test_gpu_failure(const std::string& path) {
    std::string err;
    const auto failing = [&](const char* at) {
        setenv("GUILD_TEST_METAL_FAIL", at, 1);
        auto m = load(path, err);
        unsetenv("GUILD_TEST_METAL_FAIL");
        CHECK(m);
        return m;
    };
    const auto sound = load(path, err);
    CHECK(sound);
    const auto healthy = sound->create_session();
    GenerationRequest req;
    req.prompt_tokens = tiny::prompt(20, 256);
    req.max_new_tokens = 12;
    const Run want = generate(*healthy, req);
    CHECK(want.ids.size() > 2);
    GenerationRequest next = req; // goes on from what a failure in the third pass leaves behind
    next.prompt_tokens.push_back(want.ids[0]);
    next.prompt_tokens.push_back(42);
    const Run want_next = generate(*healthy, next);
    for (const char* at : {"1", "9"}) { // while the prompt is read; in the second token's last command buffer
        const auto m = failing(at);
        const auto s = m->create_session();
        CHECK(refusal(*s, req).find("GPU stopped") != std::string::npos);
        CHECK(m->is_ready());
        CHECK(generate(*s, next).ids == want_next.ids && generate(*s, req).ids == want.ids);
    }
    const auto broken = failing("1+");
    const auto s = broken->create_session();
    for (int i = 0; i < 3; ++i) {
        CHECK(broken->is_ready());
        refusal(*s, req);
    }
    CHECK(!broken->is_ready() && !broken->create_session());
}

// the server's adapter reports the context the model holds, not the one the plan asked for
void test_server_adapter(const std::string& path) {
    server::NativeInferenceEngineOptions o;
    o.paths.primary_model_path = path;
    o.plan.context_length = 262144;
    server::NativeInferenceEngine e(o);
    std::string err;
    CHECK(e.init(err) && e.is_ready());
    CHECK(e.max_context() == 4096); // the small model's own
    server::InferenceRequest req;
    req.prompt = "in the";
    server::GenerationResult res;
    CHECK(e.generate(req, res) && res.completion_tokens > 0); // no max_tokens
    // and never more than the engine's limit, however long the model says its context is
    tiny::Config c;
    c.context_length = 262144;
    const std::string longer = path + ".long.gguf";
    tiny::write_model(longer, c);
    std::string why;
    const auto m = load(longer, why, 262144);
    CHECK(m && m->config().max_context == 32768);
}

} // namespace

int main() {
    metal::DeviceInfo info;
    std::string reason, err;
    if (!metal::describe_device(info, reason)) {
        std::fprintf(stderr, "metal_runtime_test skipped: %s\n", reason.c_str());
        return 77;
    }
    static const TempDir temp("metal-runtime");
    const fs::path& dir = temp.path();
    const std::string path = (dir / "good.gguf").string();
    tiny::Config c;
    c.weights = GGML_TYPE_Q8_0;
    tiny::write_model(path, c);
    test_load_failures(dir);
    auto m = load(path, err);
    const auto large = load(path, err, 4096);
    if (!m || !large)
        std::fprintf(stderr, "%s\n", err.c_str());
    CHECK(m && large && err.empty() && m->descriptor().attn.vocab_size == 384);
    test_generation(*m);
    test_draws(*large);
    test_chat(*m);
    test_unfinished_text(*m);
    test_cancel(*m);
    test_long_prompt(*large);
    test_two_sessions(*m);
    test_refusals(*m);
    test_score(*m);
    test_local_description(path);
    test_end_token(dir);
    test_not_a_number(dir);
    test_gpu_failure(path);
    test_server_adapter(path);
    // a session may outlive its model: it is refused, not a crash
    const auto orphan = m->create_session();
    m.reset();
    GenerationRequest req;
    req.prompt_tokens = {1};
    CHECK(refusal(*orphan, req).find("not ready") != std::string::npos);
    std::printf("metal_runtime_test PASS\n");
    return 0;
}
