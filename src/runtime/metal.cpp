// src/runtime/metal.cpp - GuildModel and GuildSession on the Metal engine (src/metal/qwen35.cpp runs the model).
//
// A Metal build compiles this file where a CUDA build has model.cpp and session.cpp.  It is their contract without the
// stages that exist because a graphics card has its own memory: no pack, expert tiers, pinned RAM, K/V staging or
// calibration - the engine reads a GGUF where it is mapped.
//
// The model's recurrent layers cannot be rewound to a shorter context.  So a request continues the live context when
// its prompt extends that, goes back to the snapshot when it extends the snapshot (a chat's next turn, whose rendering
// of the last answer differs from the tokens generated), and reads its prompt from the start otherwise.
#include "guild/artifact/gguf_reader.hpp"
#include "guild/artifact/gpack.hpp"
#include "guild/core/validation.hpp"
#include "guild/memory/planner.hpp"
#include "guild/metal/qwen35.hpp"
#include "guild/model/runner.hpp"
#include "guild/runtime/host_sampler.hpp"
#include "guild/runtime/model.hpp"
#include "guild/runtime/session.hpp"
#include "guild/spec/adaptive_scheduler.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <mutex>

namespace guild::runtime {
namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

double per_second(int64_t tokens, double ms) {
    return tokens > 0 ? (double) tokens * 1000.0 / std::max(1e-3, ms) : 0.0;
}

bool starts_with(const std::vector<int32_t>& prompt, const std::vector<int32_t>& prefix) {
    return prefix.size() <= prompt.size() && std::equal(prefix.begin(), prefix.end(), prompt.begin());
}

} // namespace

struct GuildModel::Impl {
    metal::Qwen35Engine engine;
    std::shared_ptr<Tokenizer> tokenizer;
    std::shared_ptr<std::atomic<bool>> ready;
    RuntimeConfig config;
    std::mutex generation; ///< the engine holds one sequence: one request at a time

    /// The tokens the engine's state and its snapshot hold, the scores that follow them and the head's input those come
    /// from (both empty: not known).
    std::vector<int32_t> context, kept;
    std::vector<float> context_logits, kept_logits, context_hidden, kept_hidden;
    int32_t turn_id = -1; ///< <|im_start|>, after whose last occurrence a prompt's snapshot is taken; -1: none
    int failures = 0;     ///< since the last pass that worked

    void forget() {
        engine.reset();
        context.clear();
        context_logits.clear();
        context_hidden.clear();
        kept.clear();
        kept_logits.clear();
        kept_hidden.clear();
    }

    /// A failed pass leaves the state undefined, so it is dropped: the next request reads its prompt from the start.
    /// The model stays ready, for macOS also discards the commands in flight when another program crashes the GPU.
    /// Failing every time is another matter.
    void failed(const std::string& why) {
        std::fprintf(stderr, "guild: %s\n", why.c_str());
        forget();
        if (++failures == 3) {
            std::fprintf(stderr, "guild: three failures in a row; the model has to be loaded again\n");
            ready->store(false);
        }
    }

    /// One pass of the engine.  With `scores`, those after its last token land in context_logits.
    bool forward(const int32_t* ids, int n, bool scores, std::string& err) {
        const metal::Qwen35Geometry& g = engine.geometry();
        context_logits.resize(scores ? (size_t) g.n_vocab : 0);
        context_hidden.resize(scores ? (size_t) g.n_embd : 0);
        if (!engine.forward(ids, n, scores ? context_logits.data() : nullptr, err) ||
            (scores && !core::validate_finite(context_logits.data(), context_logits.size(), "logits", err))) {
            failed(err);
            return false;
        }
        failures = 0;
        if (scores)
            engine.last_hidden(context_hidden.data());
        return true;
    }

    /// Puts the engine where reading `prompt` can start and returns how many of its tokens are already held.  The whole
    /// prompt counts only when the scores after it are known.
    bool resume(const std::vector<int32_t>& prompt, size_t& start, std::string& err) {
        static const bool reuse = [] {
            const char* off = std::getenv("GUILD_NO_KV_CACHE");
            return off == nullptr || std::atoi(off) == 0;
        }();
        const auto usable = [&](const std::vector<int32_t>& held, const std::vector<float>& scores) {
            return reuse && !held.empty() && starts_with(prompt, held) &&
                   (held.size() < prompt.size() || !scores.empty());
        };
        if (usable(context, context_logits)) {
            start = context.size();
        } else if (usable(kept, kept_logits)) {
            if (!engine.restore(err))
                return false;
            context = kept;
            context_logits = kept_logits;
            context_hidden = kept_hidden;
            start = kept.size();
        } else {
            forget();
            start = 0;
        }
        return true;
    }

    enum class Read {
        Done,
        Stopped,
        Failed
    };
    /// Reads prompt[start..] in windows, one of which ends at `cut`, where the snapshot is taken.  `between` runs
    /// after each window and ends the read by returning false.  The scores after the prompt land in context_logits.
    Read read(const std::vector<int32_t>& prompt, size_t start, size_t cut,
              const std::function<bool(size_t at)>& between, std::string& err) {
        for (size_t at = start; at < prompt.size();) {
            const size_t end = at < cut ? cut : prompt.size();
            const int n = (int) std::min<size_t>((size_t) engine.max_window(), end - at);
            if (!forward(&prompt[at], n, at + (size_t) n == prompt.size(), err))
                return Read::Failed;
            at += (size_t) n;
            context.assign(prompt.begin(), prompt.begin() + (std::ptrdiff_t) at);
            if (at == cut) {
                engine.snapshot();
                kept = context;
                kept_logits = context_logits;
                kept_hidden = context_hidden;
            }
            if (!between(at))
                return Read::Stopped;
        }
        return Read::Done;
    }
};

struct GuildSession::Impl {
    std::shared_ptr<GuildModel::Impl> model; ///< keeps the engine for a session that outlives its GuildModel
    std::atomic<bool> cancelled{false};
};

GuildModel::GuildModel() : impl_(std::make_shared<Impl>()) {
    impl_->tokenizer = tokenizer_;
    impl_->ready = ready_;
}

GuildModel::~GuildModel() {
    if (ready_)
        ready_->store(false);
}

std::unique_ptr<GuildModel> GuildModel::load(const ModelPaths& paths, const model::ModelDescriptor&,
                                             const memory::ExecutionPlan& plan, std::string& error_msg) try {
    const auto t0 = Clock::now();
    error_msg.clear();
    if (paths.primary_model_path.empty()) {
        error_msg = "model load: primary model path is required";
        return nullptr;
    }
    if (!paths.drama3_dir.empty()) {
        error_msg = "model load: the Metal engine does not run speech models";
        return nullptr;
    }
    if (artifact::GPackReader::is_gpack_file(paths.primary_model_path)) {
        error_msg = "model load: the Metal engine reads GGUF files, not .gpack containers; pass the model's GGUF";
        return nullptr;
    }
    if (plan.context_length <= 0) {
        error_msg = "model load: the context length must be positive";
        return nullptr;
    }
    auto model = std::unique_ptr<GuildModel>(new GuildModel());
    Impl& m = *model->impl_;
    m.config.eos_token_ids.clear();
    StartupProfile& sp = model->startup_profile_;
    {
        const GgufModel gguf = GgufModel::open(paths.primary_model_path);
        std::shared_ptr<const model::IModelRunner> runner;
        if (model::ModelRunnerRegistry::instance().resolve_for_gguf(gguf.meta(), &runner, error_msg) !=
                GUILD_STATUS_OK ||
            !runner || !runner->validate_and_describe(gguf, model->desc_, error_msg)) {
            error_msg = "model load: " + (error_msg.empty() ? "no runner takes this model" : error_msg);
            return nullptr;
        }
        if (!metal::qwen35_is_model(gguf.meta())) {
            error_msg =
                "model load: the Metal engine runs qwen35moe (Ornith) models; this one is " + model->desc_.arch_name;
            return nullptr;
        }
        const auto t1 = Clock::now();
        std::string why;
        if (!paths.tokenizer_dir.empty()) {
            if (!model->tokenizer_->load(paths.tokenizer_dir, why)) {
                error_msg = "model load: tokenizer: " + why;
                return nullptr;
            }
        } else if (!model->tokenizer_->load_gguf(gguf.meta(), why)) {
            // token ids still work, and still end where the file says; text requests are refused where they need it
            std::fprintf(stderr, "guild: no tokenizer: %s\n", why.c_str());
            if (const MetaValue* eos = gguf.meta().get("tokenizer.ggml.eos_token_id"); eos != nullptr && eos->is_num())
                m.config.eos_token_ids.push_back((int64_t) eos->num());
        }
        if (model->tokenizer_->is_loaded() && !model->tokenizer_->chat_template().is_loaded())
            std::fprintf(stderr, "guild: chats are rendered as plain ChatML: %s\n", why.c_str());
        sp.tokenizer_load_ms = ms_since(t1);
    }
    metal::Qwen35Options options;
    options.max_context = std::min(plan.context_length, memory::MemoryPlanner::kUnifiedContextLimit);
    // twenty gigabytes take a while when they come from the disk
    std::fprintf(stderr, "guild metal: loading %s\n", paths.primary_model_path.c_str());
    if (!m.engine.load(paths.primary_model_path, options, error_msg)) {
        error_msg = "model load: " + error_msg;
        return nullptr;
    }
    const Tokenizer& tok = *model->tokenizer_;
    if (tok.is_loaded() && (int64_t) tok.vocab_size() != m.engine.geometry().n_vocab) {
        // another model's tokenizer would encode every prompt wrongly
        error_msg = "model load: the tokenizer has " + std::to_string(tok.vocab_size()) + " tokens, this model " +
                    std::to_string(m.engine.geometry().n_vocab);
        return nullptr;
    }
    std::fprintf(stderr, "guild %s\n", m.engine.placement().c_str());

    m.config.max_context = m.engine.max_context();
    m.config.kv_host_only = false;
    m.config.decode_strategy = "normal"; // no drafts yet: every strategy decodes one token at a time
    m.config.spec = 1;
    m.config.prefill_chunk = m.engine.max_window();
    if (tok.is_loaded()) {
        m.config.eos_token_ids.assign(tok.eos_token_ids().begin(), tok.eos_token_ids().end());
        std::vector<int32_t> ids;
        std::string ignored;
        if (tok.encode("<|im_start|>", ids, true, ignored) && ids.size() == 1)
            m.turn_id = ids[0];
    }
    model->config_ = m.config;
    model->paths_ = paths;
    model->plan_ = plan;
    model->plan_.context_length = m.config.max_context; // what is held, which callers size their sessions by
    model->plan_.kv_mode = memory::KvMode::Resident;
    sp.container_format = "gguf";
    sp.dense_vram_bytes = m.engine.weight_bytes();
    sp.kv_device_bytes = m.engine.kv_bytes();
    sp.expert_zero_copy = true;
    sp.total_load_ms = ms_since(t0);
    model->ready_->store(true);
    return model;
} catch (const std::exception& e) {
    error_msg = std::string("model load: ") + e.what();
    return nullptr;
}

std::unique_ptr<GuildSession> GuildModel::create_session(int64_t max_context) {
    if (!is_ready() || max_context < 0 || max_context > config_.max_context)
        return nullptr;
    return std::make_unique<GuildSession>(this, max_context == 0 ? config_.max_context : max_context);
}

bool GuildModel::synthesize(const SpeechRequest&, const SpeechCallback&, SpeechTelemetry&, std::string& error_msg) {
    error_msg = "the Metal engine does not run speech models";
    return false;
}

bool GuildModel::is_speech_model() const {
    return false;
}

bool GuildModel::encode_voice(const float*, size_t, int, std::vector<int32_t>&, std::string& error_msg) {
    error_msg = "the Metal engine does not run speech models";
    return false;
}

GuildSession::GuildSession(GuildModel* model, int64_t max_context)
    : model_(model),
      max_context_(max_context),
      impl_(std::make_unique<Impl>()) {
    if (model != nullptr)
        impl_->model = model->impl_;
}

GuildSession::~GuildSession() = default;

void GuildSession::reset() {
    if (!impl_->model)
        return;
    std::lock_guard<std::mutex> lock(impl_->model->generation);
    impl_->model->forget();
}

void GuildSession::cancel() { // from another thread: nothing but the flag
    impl_->cancelled.store(true);
}

// The retrieval corpus feeds a drafter, and this engine has none yet.
void GuildSession::ingest_retrieval_tokens(const int32_t*, size_t) {
}
void GuildSession::clear_retrieval_corpus() {
}
size_t GuildSession::retrieval_corpus_tokens() const {
    return 0;
}

bool GuildSession::generate(const GenerationRequest& req, TokenStreamCallback on_token, RuntimeTelemetry& telemetry,
                            std::string& error_msg, PrefillProgressCallback on_prefill) try {
    telemetry = RuntimeTelemetry{};
    telemetry.finish_reason = "error";
    error_msg.clear();
    if (!impl_->model) {
        error_msg = "generation: the session has no model";
        return false;
    }
    GuildModel::Impl& m = *impl_->model;
    const std::lock_guard<std::mutex> lock(m.generation);
    if (!m.ready->load()) {
        error_msg = "generation: the model is not ready";
        return false;
    }
    impl_->cancelled.store(false);
    const auto t0 = Clock::now();
    const auto cancelled = [&] { return impl_->cancelled.load() || (req.cancel_flag && req.cancel_flag->load()); };

    std::vector<int32_t> prompt = req.prompt_tokens;
    if (prompt.empty() && !req.prompt.empty()) {
        std::string why = "no tokenizer is loaded";
        if (!m.tokenizer->is_loaded() || !m.tokenizer->encode(req.prompt, prompt, true, why)) {
            error_msg = "generation: cannot tokenize the prompt: " + why;
            return false;
        }
    }
    const int64_t n_vocab = m.engine.geometry().n_vocab, room = max_context_ - (int64_t) prompt.size();
    spec::DecodeStrategyMode strategy;
    if (prompt.empty())
        error_msg = "generation: the prompt is empty";
    else if (req.max_new_tokens <= 0)
        error_msg = "generation: max_new_tokens must be positive";
    else if (!std::isfinite(req.temperature) || req.temperature < 0.0f || !(req.top_p > 0.0f && req.top_p <= 1.0f) ||
             req.top_k < 0)
        error_msg = "generation: invalid sampling parameters";
    else if (std::any_of(prompt.begin(), prompt.end(), [&](int32_t id) { return id < 0 || id >= n_vocab; }))
        error_msg = "generation: a prompt token is outside the vocabulary";
    else if (!req.decode_strategy.empty() && !spec::parse_decode_strategy_mode(req.decode_strategy, strategy))
        error_msg = "generation: unknown decode strategy '" + req.decode_strategy + "'";
    else if (room <= 0)
        error_msg = "generation: a prompt of " + std::to_string(prompt.size()) +
                    " tokens does not fit the context of " + std::to_string(max_context_);
    if (!error_msg.empty())
        return false;
    // a request that names no limit asks for more than any context: it gets what is left of this one
    const int64_t max_new = std::min<int64_t>(req.max_new_tokens, room);

    size_t start = 0;
    if (!m.resume(prompt, start, error_msg))
        return false;
    telemetry.prompt_tokens = (int) prompt.size();
    telemetry.cached_prompt_tokens = (int) start;
    telemetry.prefill_chunk = m.engine.max_window();

    // The snapshot is taken after the prompt's last <|im_start|>: the next turn's prompt repeats this one up to there,
    // and may render the reply after it otherwise than it was generated (without its reasoning, for one).
    size_t cut = prompt.size();
    if (m.turn_id >= 0) {
        const auto turn = std::find(prompt.rbegin(), prompt.rend(), m.turn_id);
        if (turn != prompt.rend())
            cut = (size_t) (prompt.rend() - turn);
    }
    const auto between = [&](size_t at) {
        if (on_prefill) {
            const double ms = ms_since(t0);
            on_prefill({(int64_t) at, (int64_t) prompt.size(), ms, per_second((int64_t) (at - start), ms)});
        }
        if (at == prompt.size())
            return true;
        return !cancelled() && (!req.between_chunks || req.between_chunks((int64_t) at, (int64_t) prompt.size(), true));
    };
    const auto finish = [&](const char* reason) {
        telemetry.finish_reason = reason;
        telemetry.current_context_length = (int64_t) m.context.size();
        telemetry.request_latency_s = ms_since(t0) / 1000.0;
        telemetry.decode_strategy_mode = telemetry.decode_strategy_initial = telemetry.decode_strategy_final = "normal";
        return true;
    };
    switch (m.read(prompt, start, cut, between, error_msg)) {
    case GuildModel::Impl::Read::Failed: return false;
    case GuildModel::Impl::Read::Stopped: telemetry.prompt_ms = ms_since(t0); return finish("cancel");
    case GuildModel::Impl::Read::Done: break;
    }
    telemetry.prompt_ms = telemetry.ttft_ms = ms_since(t0);
    telemetry.prompt_tok_s = per_second((int64_t) (prompt.size() - start), telemetry.prompt_ms);

    // decode: `token` is sampled and sent, but in the context only once the next step feeds it
    std::unique_ptr<IncrementalDecoder> decoder;
    if (m.tokenizer->is_loaded())
        decoder = m.tokenizer->create_incremental_decoder(false);
    const auto t1 = Clock::now();
    std::vector<int32_t> history = prompt;
    std::string text;
    bool stopped = false, left = false;
    int64_t produced = 0;
    while (true) {
        if (cancelled()) {
            left = true;
            break;
        }
        const int32_t token = sample_on_host(m.context_logits.data(), (int32_t) n_vocab, req, history, req.seed,
                                             (uint64_t) m.context.size() - 1);
        history.push_back(token);
        ++produced;
        stopped = std::find(m.config.eos_token_ids.begin(), m.config.eos_token_ids.end(), (int64_t) token) !=
                  m.config.eos_token_ids.end();
        const std::string piece = !stopped && decoder ? decoder->add(token) : std::string();
        text += piece;
        for (const std::string& stop : req.stop)
            stopped = stopped || (!stop.empty() && text.size() >= stop.size() &&
                                  text.compare(text.size() - stop.size(), stop.size(), stop) == 0);
        if (on_token && !on_token({token, piece, stopped})) {
            left = true;
            break;
        }
        if (stopped || produced >= max_new)
            break;
        if (!m.forward(&token, 1, true, error_msg))
            return false;
        m.context.push_back(token);
        ++telemetry.decode_windows;
    }
    if (decoder && !left) // the bytes of a character the last token left unfinished
        if (const std::string rest = decoder->flush(); !rest.empty() && on_token)
            on_token({-1, rest, false});
    telemetry.completion_tokens = (int) produced;
    telemetry.decode_ms = ms_since(t1);
    telemetry.decode_tok_s = per_second(telemetry.decode_windows, telemetry.decode_ms);
    const metal::Qwen35Geometry& g = m.engine.geometry();
    // every expert is where the GPU reads it, which the counters call a hit
    telemetry.gpu_cache_hits = telemetry.gpu_cache_lookups = telemetry.decode_windows * g.n_layers * g.n_active;
    return finish(left ? "cancel" : stopped ? "stop" : "length");
} catch (const std::exception& e) {
    telemetry.finish_reason = "error";
    error_msg = std::string("generation: ") + e.what();
    if (impl_->model) {
        const std::lock_guard<std::mutex> lock(impl_->model->generation);
        impl_->model->failed(error_msg);
    }
    return false;
}

bool GuildSession::score(const ScoreRequest& req, ScoreResult& result, std::string& error_msg) try {
    result = ScoreResult{};
    error_msg.clear();
    if (!impl_->model) {
        error_msg = "score: the session has no model";
        return false;
    }
    GuildModel::Impl& m = *impl_->model;
    const std::lock_guard<std::mutex> lock(m.generation);
    if (!m.ready->load()) {
        error_msg = "score: the model is not ready";
        return false;
    }
    impl_->cancelled.store(false);
    const int64_t n = (int64_t) req.tokens.size(), n_vocab = m.engine.geometry().n_vocab;
    const auto outside = [&](int32_t id) { return id < 0 || id >= n_vocab; };
    if (n == 0 || n > max_context_)
        error_msg = "score: a prompt of " + std::to_string(n) + " tokens does not fit the context of " +
                    std::to_string(max_context_);
    else if (req.keep_prefix < 0 || req.keep_prefix >= n)
        error_msg = "score: keep_prefix must be shorter than the prompt";
    else if (std::any_of(req.tokens.begin(), req.tokens.end(), outside) ||
             std::any_of(req.candidates.begin(), req.candidates.end(), outside))
        error_msg = "score: a token is outside the vocabulary";
    if (!error_msg.empty())
        return false;

    const auto t0 = Clock::now();
    size_t start = 0;
    if (!m.resume(req.tokens, start, error_msg))
        return false;
    const size_t cut = req.keep_prefix > 0 ? (size_t) req.keep_prefix : 0; // 0: no snapshot
    if (cut != 0 && start > cut && m.kept.size() != cut) { // what is kept is always a prefix of the live context
        // which is already past the prefix to keep, and cannot be rewound: read from the start once
        m.forget();
        start = 0;
    }
    const auto between = [&](size_t at) { return at == req.tokens.size() || !impl_->cancelled.load(); };
    switch (m.read(req.tokens, start, cut, between, error_msg)) {
    case GuildModel::Impl::Read::Failed: return false;
    case GuildModel::Impl::Read::Stopped: error_msg = "cancelled"; return false;
    case GuildModel::Impl::Read::Done: break;
    }
    result.cached_tokens = (int64_t) start;
    result.read_tokens = n - (int64_t) start;
    result.prefill_ms = ms_since(t0);
    if (req.want_hidden)
        result.hidden = m.context_hidden;
    if (req.candidates.empty())
        result.logits = m.context_logits;
    for (int32_t id : req.candidates)
        result.logits.push_back(m.context_logits[(size_t) id]);
    return true;
} catch (const std::exception& e) {
    error_msg = std::string("score: ") + e.what();
    if (impl_->model) {
        const std::lock_guard<std::mutex> lock(impl_->model->generation);
        impl_->model->failed(error_msg);
    }
    return false;
}

} // namespace guild::runtime
