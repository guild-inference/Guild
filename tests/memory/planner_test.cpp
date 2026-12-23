#include "guild/memory/planner.hpp"
#include "guild/core/layout.hpp"

#include <cassert>
#include <cstdio>
#include <cstring>
#include <iostream>

#define CHECK(cond)                                                                                                    \
    do {                                                                                                               \
        if (!(cond)) {                                                                                                 \
            std::fprintf(stderr, "planner_test assertion failed at line %d: %s\n", __LINE__, #cond);                   \
            return 1;                                                                                                  \
        }                                                                                                              \
    } while (0)

using namespace guild::memory;
using namespace guild::model;
using namespace guild::hardware;

ModelDescriptor create_test_qwen_descriptor() {
    ModelDescriptor desc;
    desc.name = "Qwen3.8-Flash-Next-UD-IQ4_XS";
    desc.archetype = ModelArchetype::Qwen4Exp;
    desc.arch_name = "qwen4exp";

    desc.attn.n_embd = 2560;
    desc.attn.n_layers = 48;
    desc.attn.n_heads = 24;
    desc.attn.n_kv_heads = 2;
    desc.attn.head_dim = 256;
    desc.attn.context_length = 262144;
    desc.attn.vocab_size = 151936;
    desc.attn.pattern = AttentionPattern::HybridGDN;
    desc.attn.full_attn_interval = 4;

    desc.moe.n_routed_experts = 512;
    desc.moe.k_active_experts = 10;
    desc.moe.expert_dim_ff = 640;
    desc.moe.n_shared_experts = 1;
    desc.moe.shared_dim_ff = 2560;
    desc.moe.expert_blob_bytes = 2421813; // UD-IQ4_XS: 24576 * 2421813 = 59,518,476,288 B (~55.43 GiB)

    return desc;
}

int main() {
    const auto desc = create_test_qwen_descriptor();

    // =========================================================================
    // Test 1: Synthetic 8 GiB VRAM / 377 GiB RAM chooses host-only KV for 262K FP16
    // =========================================================================
    {
        HardwareInfo hw;
        hw.ram_total_bytes = 377ULL * 1024ULL * 1024ULL * 1024ULL; // 377 GiB
        hw.gpu_vram_bytes = 8ULL * 1024ULL * 1024ULL * 1024ULL;    // 8.0 GiB
        hw.has_cuda = true;
        hw.sync_gib();

        PlannerOptions opts;
        opts.context_length = 262144;
        opts.kv_format = KvPrecision::FP16;

        ExecutionPlan plan = MemoryPlanner::plan(desc, hw, opts);

        CHECK(plan.kv_mode == KvMode::HostOnly);
        CHECK(plan.host_only_kv == true);
        CHECK(plan.full_host_kv_bytes == 6442450944ULL); // 6.00 GiB
        CHECK(plan.kv_staging_bytes == 33685504ULL);     // 32.125 MiB
        CHECK(plan.routed_experts_in_ram == 24576);
        CHECK(plan.routed_experts_on_file == 0);
        CHECK(plan.routed_experts_in_gpu == 0);
        CHECK(plan.prefill_chunk == 512);
        CHECK(plan.mtp_spec_tokens == 4);

        PlanValidation val = MemoryPlanner::validate(plan, hw, desc);
        CHECK(val.ok());

        std::cout
            << "[Test 1 Passed] 8 GiB / 377 GiB correctly selected host-only KV (6.00 GiB host, 32.1 MiB staging)\n";
    }

    // =========================================================================
    // Test 2: 56 GiB host expert capacity results in zero file-tier experts for 55.43 GiB model
    // =========================================================================
    {
        HardwareInfo hw;
        hw.ram_total_bytes = 128ULL * 1024ULL * 1024ULL * 1024ULL;
        hw.gpu_vram_bytes = 8ULL * 1024ULL * 1024ULL * 1024ULL;
        hw.has_cuda = true;
        hw.sync_gib();

        PlannerOptions opts;
        opts.resident_budget_gib = 56; // Explicit 56 GiB budget

        ExecutionPlan plan = MemoryPlanner::plan(desc, hw, opts);
        CHECK(plan.routed_expert_total_bytes == 59518476288ULL);
        CHECK(plan.routed_experts_in_ram == 24576);
        CHECK(plan.routed_experts_on_file == 0);
        CHECK(plan.routed_experts_file_bytes == 0);

        std::cout << "[Test 2 Passed] 56 GiB budget results in exactly 0 file-tier experts for 55.43 GiB model\n";
    }

    // =========================================================================
    // Test 3: Insufficient host RAM results in deterministic RAM/file split
    // =========================================================================
    {
        HardwareInfo hw;
        hw.ram_total_bytes = 64ULL * 1024ULL * 1024ULL * 1024ULL;
        hw.gpu_vram_bytes = 8ULL * 1024ULL * 1024ULL * 1024ULL;
        hw.has_cuda = true;
        hw.sync_gib();

        PlannerOptions opts;
        opts.resident_budget_gib = 32; // 32 GiB budget (less than 55.43 GiB)

        ExecutionPlan plan = MemoryPlanner::plan(desc, hw, opts);

        const uint64_t budget_bytes = 32ULL * 1024ULL * 1024ULL * 1024ULL;
        const int64_t expected_ram_slots = budget_bytes / 2421813ULL;   // 14,187
        const int64_t expected_file_slots = 24576 - expected_ram_slots; // 10,389

        CHECK(plan.routed_experts_in_ram == expected_ram_slots);
        CHECK(plan.routed_experts_on_file == expected_file_slots);
        CHECK(plan.routed_experts_in_ram + plan.routed_experts_on_file == 24576);
        CHECK(plan.routed_experts_ram_bytes + plan.routed_experts_file_bytes == plan.routed_expert_total_bytes);

        std::cout << "[Test 3 Passed] 32 GiB budget produced deterministic split: " << plan.routed_experts_in_ram
                  << " RAM / " << plan.routed_experts_on_file << " file\n";
    }

    // =========================================================================
    // Test 4: Large GPU chooses resident KV where preferable
    // =========================================================================
    {
        HardwareInfo hw;
        hw.ram_total_bytes = 512ULL * 1024ULL * 1024ULL * 1024ULL; // 512 GiB
        hw.gpu_vram_bytes = 80ULL * 1024ULL * 1024ULL * 1024ULL;   // 80 GiB A100
        hw.has_cuda = true;
        hw.sync_gib();

        PlannerOptions opts;
        opts.context_length = 262144;
        opts.kv_format = KvPrecision::FP16;

        ExecutionPlan plan = MemoryPlanner::plan(desc, hw, opts);

        CHECK(plan.kv_mode == KvMode::Resident);
        CHECK(plan.host_only_kv == false);
        CHECK(plan.persistent_gpu_kv_bytes == 6442450944ULL);
        CHECK(plan.kv_staging_bytes == 0);
        CHECK(plan.prefill_chunk == 2048);
        CHECK(plan.expert_cache_auto && plan.routed_experts_in_gpu == 0); // finalized after actual allocations

        PlanValidation val = MemoryPlanner::validate(plan, hw, desc);
        CHECK(val.ok());

        std::cout << "[Test 4 Passed] 80 GiB GPU chose resident KV and deferred cache sizing to actual free memory\n";
    }

    // =========================================================================
    // Test 5: Explicit FP16 remains FP16
    // =========================================================================
    {
        HardwareInfo hw;
        hw.ram_total_bytes = 64ULL * 1024ULL * 1024ULL * 1024ULL;
        hw.gpu_vram_bytes = 8ULL * 1024ULL * 1024ULL * 1024ULL;
        hw.sync_gib();

        PlannerOptions opts;
        opts.kv_format = KvPrecision::FP16;

        ExecutionPlan plan = MemoryPlanner::plan(desc, hw, opts);
        CHECK(plan.kv_format == KvPrecision::FP16);

        std::cout << "[Test 5 Passed] Explicit FP16 preserved under tight VRAM\n";
    }

    // =========================================================================
    // Test 6: Explicit context remains unchanged
    // =========================================================================
    {
        HardwareInfo hw;
        hw.ram_total_bytes = 64ULL * 1024ULL * 1024ULL * 1024ULL;
        hw.gpu_vram_bytes = 8ULL * 1024ULL * 1024ULL * 1024ULL;
        hw.sync_gib();

        PlannerOptions opts1;
        opts1.context_length = 131072;
        ExecutionPlan plan1 = MemoryPlanner::plan(desc, hw, opts1);
        CHECK(plan1.context_length == 131072);

        PlannerOptions opts2;
        opts2.context_length = 262144;
        ExecutionPlan plan2 = MemoryPlanner::plan(desc, hw, opts2);
        CHECK(plan2.context_length == 262144);

        std::cout << "[Test 6 Passed] Explicit context length (131072 and 262144) preserved\n";
    }

    // =========================================================================
    // Test 7: Planner never emits a plan whose prompt scratch cannot allocate
    // =========================================================================
    {
        HardwareInfo hw;
        hw.ram_total_bytes = 16ULL * 1024ULL * 1024ULL * 1024ULL;
        // Severe VRAM limit: 4.0 GiB (dense is 3.75 GiB, leaving no room for 512 prefill scratch + reserve)
        hw.gpu_vram_bytes = 4ULL * 1024ULL * 1024ULL * 1024ULL;
        hw.sync_gib();

        PlannerOptions opts;
        opts.context_length = 262144;

        ExecutionPlan plan = MemoryPlanner::plan(desc, hw, opts);
        PlanValidation val = MemoryPlanner::validate(plan, hw, desc);

        // Validation MUST fail because prompt scratch cannot allocate
        CHECK(!val.ok());
        CHECK(!val.valid);
        CHECK(!val.errors.empty());

        std::cout << "[Test 7 Passed] Severely constrained GPU correctly rejected by validation:\n"
                  << "  Error: " << val.errors[0] << "\n";
    }

    // =========================================================================
    // Test 8: JSON serialization is stable and testable
    // =========================================================================
    {
        HardwareInfo hw;
        hw.ram_total_bytes = 377ULL * 1024ULL * 1024ULL * 1024ULL;
        hw.gpu_vram_bytes = 8ULL * 1024ULL * 1024ULL * 1024ULL;
        hw.sync_gib();

        ExecutionPlan plan = MemoryPlanner::plan(desc, hw);
        std::string json = plan.to_json_string();

        CHECK(json.find("\"context_length\": 262144") != std::string::npos);
        CHECK(json.find("\"kv_format\": \"FP16\"") != std::string::npos);
        CHECK(json.find("\"kv_mode\": \"host-only\"") != std::string::npos);
        CHECK(json.find("\"host_only_kv\": true") != std::string::npos);
        CHECK(json.find("\"kv_staging_bytes\": 33685504") != std::string::npos);
        CHECK(json.find("\"routed_experts_in_ram\": 24576") != std::string::npos);
        CHECK(json.find("\"routed_experts_on_file\": 0") != std::string::npos);
        CHECK(json.find("\"prefill_chunk\": 512") != std::string::npos);

        std::cout << "[Test 8 Passed] JSON output validated:\n" << json << "\n";
    }

    // =========================================================================
    // Unified memory (Apple silicon): one pool, counted once
    // =========================================================================
    {
        guild::model::ModelDescriptor ornith;
        ornith.archetype = guild::model::ModelArchetype::Qwen35MoE;
        ornith.arch_name = "qwen35moe";
        ornith.attn.n_embd = 2048;
        ornith.attn.n_layers = 40;
        ornith.attn.n_heads = 16;
        ornith.attn.n_kv_heads = 2;
        ornith.attn.head_dim = 256;
        ornith.attn.context_length = 262144;
        ornith.attn.vocab_size = 248320;
        ornith.attn.full_attn_interval = 4;
        ornith.moe.n_routed_experts = 256;
        ornith.moe.k_active_experts = 8;
        ornith.moe.expert_dim_ff = 512;
        ornith.moe.expert_blob_bytes = 1907936; // 18.20 GiB of experts
        const auto mac = [](uint64_t ram_gib, double gpu_gib) {
            HardwareInfo hw;
            hw.ram_total_bytes = ram_gib << 30;
            hw.gpu_vram_bytes = (uint64_t) (gpu_gib * (double) (1ull << 30));
            hw.has_metal = hw.unified_memory = true;
            hw.sync_gib();
            return hw;
        };
        const auto total = [](const ExecutionPlan& p) {
            return p.dense_gpu_bytes + p.routed_experts_ram_bytes + p.persistent_gpu_kv_bytes + p.prompt_scratch_bytes +
                   p.safety_reserve_bytes;
        };

        // 32 GiB: everything resident, no second copy of anything, at the longest context the engine holds
        const HardwareInfo hw = mac(32, 30.4);
        ExecutionPlan plan = MemoryPlanner::plan(ornith, hw);
        CHECK(plan.unified_memory && plan.context_length == 32768 && plan.kv_mode == KvMode::Resident);
        CHECK(plan.persistent_gpu_kv_bytes == 671088640ULL); // 640 MiB
        CHECK(plan.routed_experts_in_ram == plan.total_routed_experts && plan.total_routed_experts == 10240);
        CHECK(plan.routed_experts_in_gpu == 0 && plan.routed_experts_on_file == 0 && plan.pinned_host_bytes == 0);
        CHECK(!plan.expert_cache_auto && plan.warnings.empty());
        CHECK(MemoryPlanner::validate(plan, hw, ornith).ok());
        CHECK(total(plan) + plan.remaining_vram_bytes == (28ULL << 30)); // 4 GiB stay with the system
        CHECK(plan.to_human_string().find("Unified memory") != std::string::npos);
        CHECK(plan.to_json_string().find("\"unified_memory\": true") != std::string::npos);

        // Qwen3.8's 55 GiB of experts do not fit, and the plan says so instead of counting the same bytes twice
        plan = MemoryPlanner::plan(desc, hw);
        const PlanValidation refused = MemoryPlanner::validate(plan, hw, desc);
        CHECK(!refused.ok() && refused.errors.size() == 1);
        CHECK(plan.context_length == 4096 && plan.warnings.size() == 1); // the context gave way first

        // the context gives way when that is enough
        const HardwareInfo tight = mac(25, 24.0);
        plan = MemoryPlanner::plan(ornith, tight);
        CHECK(plan.context_length < 32768 && plan.context_length >= 4096 && plan.warnings.size() == 1);
        CHECK(MemoryPlanner::validate(plan, tight, ornith).ok());

        // with the file at hand its own size counts, whatever the geometry suggests: Ornith's Q4_K_M fits 32 GiB with
        // the whole context and not 24, and its Q8_0, the same model otherwise, not even 32
        PlannerOptions file;
        file.model_bytes = 21713000000ULL;
        plan = MemoryPlanner::plan(ornith, hw, file);
        CHECK(plan.dense_gpu_bytes + plan.routed_expert_total_bytes == file.model_bytes);
        CHECK(plan.context_length == 32768 && MemoryPlanner::validate(plan, hw, ornith).ok());
        const HardwareInfo small = mac(24, 22.8);
        CHECK(!MemoryPlanner::validate(MemoryPlanner::plan(ornith, small, file), small, ornith).ok());
        // a 32 GiB Mac that gives the GPU two thirds: refused, with the setting that would do
        const HardwareInfo stock = mac(32, 21.33);
        const PlanValidation raise = MemoryPlanner::validate(MemoryPlanner::plan(ornith, stock, file), stock, ornith);
        CHECK(!raise.ok() && raise.errors[0].find("iogpu.wired_limit_mb=28672") != std::string::npos);
        // where the GPU gets less than the RAM short of the headroom, its share is what the plan adds up to
        const HardwareInfo share = mac(32, 24.0);
        plan = MemoryPlanner::plan(ornith, share, file);
        CHECK(total(plan) + plan.remaining_vram_bytes == (24ULL << 30) && plan.prompt_scratch_bytes > 0);
        CHECK(MemoryPlanner::validate(plan, share, ornith).ok());
        file.model_bytes = 37802000000ULL;
        const PlanValidation large = MemoryPlanner::validate(MemoryPlanner::plan(ornith, hw, file), hw, ornith);
        CHECK(!large.ok() && large.errors[0].find("sysctl") == std::string::npos); // no setting makes room for that

        // a shorter request is taken as it is, and a machine without unified memory is planned as before
        PlannerOptions shorter;
        shorter.context_length = 8192;
        CHECK(MemoryPlanner::plan(ornith, hw, shorter).context_length == 8192);
        HardwareInfo card = hw;
        card.unified_memory = card.has_metal = false;
        CHECK(!MemoryPlanner::plan(ornith, card).unified_memory);
        std::cout << "[Unified memory Passed] " << refused.errors[0] << "\n";
    }

    // =========================================================================
    // Test 9: Existing qwen4exp execution behavior remains unchanged
    // =========================================================================
    {
        guild::core::ModelGeometry g;
        g.apply_descriptor(desc);

        CHECK(g.n_layers == 48);
        CHECK(g.qsa_interval == 4);
        CHECK(g.n_qsa_layers() == 12);
        CHECK(g.n_gdn_layers() == 36);
        CHECK(g.n_expert == 512);
        CHECK(g.n_ff == 640);
        CHECK(g.n_embd == 2560);
        CHECK(g.head_dim == 256);
        CHECK(g.n_head_kv == 2);
        CHECK(g.qwen4exp.ssm_state_size == 128);
        CHECK(g.qwen4exp.ssm_conv_channels == 10240);

        std::cout << "[Test 9 Passed] ModelGeometry layout synchronized perfectly with descriptor\n";
    }

    std::cout << "\nAll 9 Memory Planner tests PASSED successfully!\n";
    return 0;
}
