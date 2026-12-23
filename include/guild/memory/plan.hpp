#pragma once

#include <cstdint>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

namespace guild::memory {

enum class KvMode {
    Resident,  ///< Full KV resident in GPU VRAM
    Streaming, ///< GPU resident sliding window with host RAM backing
    HostOnly   ///< Full KV in pinned host RAM, bounded GPU staging pool
};

inline const char* kv_mode_to_string(KvMode mode) {
    switch (mode) {
    case KvMode::Resident: return "resident";
    case KvMode::Streaming: return "streaming";
    case KvMode::HostOnly: return "host-only";
    default: return "unknown";
    }
}

inline KvMode kv_mode_from_string(const std::string& str) {
    if (str == "resident")
        return KvMode::Resident;
    if (str == "streaming")
        return KvMode::Streaming;
    if (str == "host-only" || str == "host_only")
        return KvMode::HostOnly;
    return KvMode::HostOnly;
}

enum class KvPrecision {
    FP16,
    INT8,
    Q4_0,
    K8V4
};

inline const char* kv_precision_to_string(KvPrecision prec) {
    switch (prec) {
    case KvPrecision::FP16: return "FP16";
    case KvPrecision::INT8: return "INT8";
    case KvPrecision::Q4_0: return "Q4_0";
    case KvPrecision::K8V4: return "K8V4";
    default: return "FP16";
    }
}

inline KvPrecision kv_precision_from_string(const std::string& str) {
    if (str == "fp16" || str == "FP16")
        return KvPrecision::FP16;
    if (str == "int8" || str == "INT8" || str == "q8_0")
        return KvPrecision::INT8;
    if (str == "q4_0" || str == "Q4_0")
        return KvPrecision::Q4_0;
    if (str == "k8v4" || str == "K8V4")
        return KvPrecision::K8V4;
    return KvPrecision::FP16;
}

struct PlanValidation {
    bool valid = true;
    std::vector<std::string> errors;
    std::vector<std::string> warnings;

    bool ok() const {
        return valid && errors.empty();
    }
};

struct ExecutionPlan {
    // Context and KV configuration
    int64_t context_length = 0;
    KvPrecision kv_format = KvPrecision::FP16;
    KvMode kv_mode = KvMode::HostOnly;
    bool host_only_kv = false;
    int64_t kv_resident = 0;  ///< Per-model resident KV cell cap (0 = full/host-only per kv_mode).
    bool shared_early = true; ///< Per-model MoE shared-expert scheduling policy.

    // KV Cache byte sizing
    uint64_t full_host_kv_bytes = 0;
    uint64_t persistent_gpu_kv_bytes = 0;
    uint64_t kv_staging_bytes = 0;

    // Routed experts tier distribution
    uint64_t routed_expert_total_bytes = 0;
    int64_t total_routed_experts = 0;

    int64_t routed_experts_in_ram = 0;
    uint64_t routed_experts_ram_bytes = 0;
    uint64_t expert_ram_budget_bytes = 0; ///< backing budget independent of the deferred GPU cache estimate

    int64_t routed_experts_in_gpu = 0;
    uint64_t routed_experts_gpu_bytes = 0;
    bool expert_cache_auto = false; ///< finalize after weights, KV, verifier, draft and prompt allocations

    int64_t routed_experts_on_file = 0;
    uint64_t routed_experts_file_bytes = 0;

    // Fraction of missed experts computed on the GPU from pinned RAM, independent of cache slots.
    double pcie_expert_fraction = -1.0; ///< -1 auto (measure supported native formats), 0 off, 0..1 explicit.
    int pool_workers = 0;
    float spec_min_p = 0.5f;

    // Memory footprint components
    uint64_t pinned_host_bytes = 0;
    uint64_t dense_gpu_bytes = 0;

    // Speculative decoding / MTP / Cost-aware scheduling
    uint64_t mtp_bytes = 0;
    int mtp_spec_tokens = 0;
    /// --mtp-optional: a draft layer that leaves too little VRAM for the rest fails the load with "out of memory"
    /// while it still can (guild-generate then loads again without it), instead of an exit later in a kernel.
    bool mtp_optional = false;
    std::string decode_strategy = "auto";
    int spec_max_draft = 0;
    int spec_lookup_window = 65536;
    int spec_cost_window = 16;
    bool spec_trace = false;

    // Prefill scratch and safety margins
    uint64_t prompt_scratch_bytes = 0;
    uint64_t safety_reserve_bytes = 0;
    int64_t prefill_chunk = 512;
    bool prefill_chunk_auto = false; ///< the planner chose prefill_chunk (no --prefill N): the load may grow it
    int prefill_mmq = 0; ///< --prefill-mmq: the prompt's dense products through MMQ (1 dense, 2 + hyper-connection)
    int64_t prefill_rows = 0;  ///< --prefill-rows: the prompt path's chunks computed as chunks of this many (0: off)
    int dense_type = 0;        ///< --dense: the GPU's Q8_0 dense matrices of 2048+ rows as this ggml type (0: as is)
    std::string dense_map;     ///< --dense-map: a type per matrix kind over dense_type
    std::string dense_imatrix; ///< --dense-imatrix: the importance matrix weighting the re-quantization
    bool hc_q8 = false;        ///< --hc q8_0: the hyper-connection down/up matrices as the GGUF's Q8_0 blocks
    int defer_experts = 0;     ///< --defer-experts: expert deferral's immediate experts (0: off)
    int64_t prefill_batch = 0; ///< Generic layer-wise prompt rows: 0 auto, 1..512 override.
    int batch_slots = 0;       ///< --batch: slot sessions for conversations decoded together (0: none)

    // Warnings and degradations
    std::vector<std::string> warnings;

    // Remaining capacity estimates
    uint64_t remaining_host_ram_bytes = 0;
    uint64_t remaining_vram_bytes = 0;

    // Total detected capacity
    uint64_t total_host_ram_bytes = 0;
    uint64_t total_gpu_vram_bytes = 0;
    bool unified_memory = false; ///< the GPU's bytes are a share of the host's, not a second pool

    std::string to_human_string() const;
    std::string to_json_string() const;
};

} // namespace guild::memory
