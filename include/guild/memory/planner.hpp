#pragma once

#include "guild/hardware/hardware_info.hpp"
#include "guild/memory/expert_budget.hpp"
#include "guild/memory/kv_budget.hpp"
#include "guild/memory/plan.hpp"
#include "guild/model/model_descriptor.hpp"

#include <cstdint>
#include <optional>

namespace guild::memory {

struct PlannerOptions {
    std::optional<int64_t> context_length;
    std::optional<KvPrecision> kv_format;
    std::optional<KvMode> kv_mode;
    std::optional<int64_t> resident_budget_gib;
    std::optional<int64_t> gpu_cache_slots;
    std::optional<int64_t> prefill_chunk;
    std::optional<int> spec_tokens;
    std::optional<double> pcie_expert_fraction;
    /// Unified memory: the bytes of weights in the file to load (model::describe_local_gguf), all of which it holds.
    /// 0: estimated from the geometry.
    uint64_t model_bytes = 0;
    int pool_workers = 0;
    float spec_min_p = 0.5f;
    bool enable_mtp = true;
};

class MemoryPlanner {
public:
    /// The most tokens a plan for unified memory holds: the Metal engine's limit, and the dense attention's on every
    /// backend.  The commands ask for a model's whole context, whose K/V would come out of the weights' memory here.
    static constexpr int64_t kUnifiedContextLimit = 32768;
    /// What a unified plan leaves to the system and other programs.
    static constexpr uint64_t kUnifiedHeadroomBytes = 4ULL << 30;

    static ExecutionPlan plan(const model::ModelDescriptor& desc, const hardware::HardwareInfo& hw,
                              const PlannerOptions& options = {});

    static PlanValidation validate(const ExecutionPlan& plan, const hardware::HardwareInfo& hw,
                                   const model::ModelDescriptor& desc);

    static uint64_t estimate_dense_gpu_bytes(const model::ModelDescriptor& desc);
    static uint64_t calculate_prompt_scratch_bytes(const model::ModelDescriptor& desc, int64_t prefill_chunk);
    static uint64_t calculate_safety_reserve_bytes(const hardware::HardwareInfo& hw);
};

} // namespace guild::memory
