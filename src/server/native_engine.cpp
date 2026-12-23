// The in-process engine: loads the model in this process and serves it through one long-lived session, converting
// between the server's wire types and the runtime's `GenerationRequest`/`TokenEvent`.
//
// It exists so that `guild serve` does not need a second process holding a second copy of the weights, and so a
// streaming response can be produced token by token without IPC.  The trade-off is that a crash in the engine
// takes the HTTP server with it, which is why the subprocess engine remains the default for unattended serving.
//
// `stop()` deliberately cancels the in-flight generation instead of destroying the model: the model is torn down
// only when the engine object dies, after the server has stopped accepting connections, because `GuildSession`
// and the CUDA bridges it pinned are not safe to destroy while another thread is reading their callbacks.

#include "guild/server/native_engine.hpp"
#include <algorithm>
#include <exception>

namespace guild::server {

NativeInferenceEngine::NativeInferenceEngine(NativeInferenceEngineOptions options) : options_(std::move(options)) {
}

NativeInferenceEngine::~NativeInferenceEngine() {
    stop();
}

bool NativeInferenceEngine::init(std::string& error_msg) try {
    ready_ = false;
    error_msg.clear();
    model_ = guild::runtime::GuildModel::load(options_.paths, options_.desc, options_.plan, error_msg);
    if (!model_) {
        ready_ = false;
        return false;
    }

    // a model may hold fewer tokens than planned (GLM and Metal size their own context): sessions and max_context()
    // go by what it holds
    options_.plan.context_length = std::min(options_.plan.context_length, model_->plan().context_length);
    session_ = model_->create_session(options_.plan.context_length);
    if (!session_) {
        error_msg = "failed to create in-process session";
        ready_ = false;
        return false;
    }

    ready_ = true;
    return true;
} catch (const std::exception& e) {
    error_msg = std::string("Native engine initialization failed: ") + e.what();
    return false;
}

void NativeInferenceEngine::stop() {
    if (session_) {
        session_->cancel();
    }
}

bool NativeInferenceEngine::generate(const InferenceRequest& req, GenerationResult& result) {
    return generate_stream(req, nullptr, result);
}

bool NativeInferenceEngine::generate_stream(const InferenceRequest& req, StreamCallback on_token,
                                            GenerationResult& result) {
    result = GenerationResult{};
    if (!is_ready()) {
        return result.fail("Native inference engine is not ready");
    }

    result.text.clear();
    result.tokens.clear();
    result.finish_reason = "stop";

    guild::runtime::GenerationRequest g_req;
    g_req.request_id = req.request_id;
    g_req.prompt = req.prompt;
    g_req.prompt_tokens = req.prompt_tokens;
    g_req.max_new_tokens = req.max_tokens > 0 ? req.max_tokens : 32768;
    g_req.temperature = req.sampling.temperature;
    g_req.top_p = req.sampling.top_p;
    g_req.top_k = req.sampling.top_k;
    g_req.seed = req.sampling.seed;
    g_req.stop = req.sampling.stop;

    auto token_cb = [&](const guild::runtime::TokenEvent& ev) -> bool {
        TokenOutput tok;
        tok.token_id = ev.token_id;
        tok.text = ev.text;
        tok.is_special = ev.is_special;

        result.text += ev.text;
        result.tokens.push_back(tok);

        if (on_token) {
            return on_token(tok);
        }
        return true;
    };

    auto prefill_cb = [&](const guild::runtime::PrefillProgressEvent& pe) {
        result.prompt_tok_s = pe.tok_s;
        result.prompt_ms = pe.ms;
    };

    guild::runtime::RuntimeTelemetry telem;
    std::string gen_err;
    bool ok = false;
    try {
        ok = session_->generate(g_req, token_cb, telem, gen_err, prefill_cb);
    } catch (const std::exception& e) {
        gen_err = std::string("Native generation failed: ") + e.what();
    }

    {
        std::lock_guard<std::mutex> lock(telem_mutex_);
        last_telem_ = telem;
    }
    result.prompt_tokens = telem.prompt_tokens;
    result.reused_tokens = telem.cached_prompt_tokens;
    result.completion_tokens = telem.completion_tokens;
    result.prompt_ms = telem.prompt_ms;
    result.decode_ms = telem.decode_ms;
    result.prompt_tok_s = telem.prompt_tok_s;
    result.decode_tok_s = telem.decode_tok_s;
    result.finish_reason = telem.finish_reason;
    result.drafts_accepted = telem.drafts_accepted;
    result.drafts_offered = telem.drafts_offered;
    result.ram_blobs = telem.ram_expert_hits;
    result.file_blobs = telem.file_expert_reads;
    result.gpu_cache_hits = telem.gpu_cache_hits;
    result.file_mb = double(telem.file_read_bytes) / 1e6;

    if (!ok || telem.finish_reason == "error")
        return result.fail(gen_err);
    return true;
}

bool NativeInferenceEngine::encode(const std::string& text, std::vector<int32_t>& tokens, std::string& err) {
    if (!model_ || !model_->tokenizer().is_loaded()) {
        err = "Native inference engine has no loaded tokenizer";
        return false;
    }
    return model_->tokenizer().encode(text, tokens, true, err);
}

bool NativeInferenceEngine::decode(const std::vector<int32_t>& tokens, std::string& text) const {
    if (!model_ || !model_->tokenizer().is_loaded()) {
        return false;
    }
    text = model_->tokenizer().decode(tokens, true);
    return true;
}

const guild::runtime::ChatTemplate* NativeInferenceEngine::chat_template() const {
    if (!model_ || !model_->tokenizer().is_loaded())
        return nullptr;
    return &model_->tokenizer().chat_template();
}

const guild::runtime::Tokenizer* NativeInferenceEngine::tokenizer() const {
    if (!model_ || !model_->tokenizer().is_loaded())
        return nullptr;
    return &model_->tokenizer();
}

} // namespace guild::server
