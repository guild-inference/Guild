// src/kernels/cpu/arm64_host.cpp - what the pinned CPU repository's x86 files provide, for an arm64 host.
//
// That repository (cmake/CPUBackend.cmake) is written for x86: its CPU probes execute cpuid and its fast kernels are
// AVX2 and AVX-512.  On arm64 CMake compiles the parts of it that are portable - the ggml-cpu path of
// native_expert.cpp, whose dot products have NEON versions - and this file in place of the rest.  The probes answer
// truthfully that no x86 extension is there, so every dispatcher takes the ggml-cpu path; the x86 kernels behind them
// are defined because the callers link them, and throw if one is ever reached.
#include "guild/kernels/cpu/expert.hpp"
#include "guild/kernels/cpu/features.hpp"
#include "guild/kernels/cpu/iq_avx2.hpp"
#include "guild/kernels/cpu/iq_avx512.hpp"
#include "guild/kernels/cpu/kq_avx1.hpp"
#include "guild/kernels/cpu/kq_avx2.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>

#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif

namespace guild::kernels::cpu {

const char* CpuFeatures::reason() const {
    return "missing AVX512F AVX512BW AVX512DQ AVX512VL AVX512-VNNI AVX512-VBMI FMA F16C OS AVX-512 state: this is an "
           "arm64 CPU";
}

CpuFeatures cpu_features() {
    return {};
}

void cpu_require_expert_support() {
    std::fprintf(stderr, "guild: this CPU cannot run the VNNI expert kernel: %s.\n", cpu_features().reason());
    std::exit(1);
}

int cpu_isa_cap() {
    return 0;
}
bool cpu_avx512_ok() {
    return false;
}
bool cpu_avx512bw_ok() {
    return false;
}
bool cpu_avx2_ok() {
    return false;
}
bool cpu_avx1_ok() {
    return false;
}
bool cpu_sse42_ok() {
    return false;
}
const char* isa_floor_build() {
    return "";
}

std::string cpu_name() {
#if defined(__APPLE__)
    char name[128] = {};
    size_t n = sizeof name - 1;
    if (sysctlbyname("machdep.cpu.brand_string", name, &n, nullptr, 0) == 0 && name[0] != '\0')
        return name;
#endif
    return "unknown";
}

// ---- x86 kernels: linked by dispatchers whose probes above keep them from being called ----
#if GUILD_BUNDLED_CPU_ARITHMETIC // else external_only.cpp has them

namespace {
[[noreturn]] void x86_only(const char* what) {
    throw std::runtime_error(std::string("guild cpu: ") + what + " is an x86 kernel; this is an arm64 build");
}

float bf16(uint16_t v) {
    const uint32_t bits = (uint32_t) v << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}
} // namespace

bool expert_oracle_q8_0_enabled() {
    return false;
}
void expert_set_oracle_q8_0(bool) {
    x86_only("the Q8_0 activation contract");
}
void act_quant_q8_1(const float*, int, ActQ&) {
    x86_only("act_quant_q8_1");
}
void act_quant_q8_1_avx2(const float*, int, ActQ&) {
    x86_only("act_quant_q8_1_avx2");
}
void act_quant_any(const float*, int, ActQ&) {
    x86_only("act_quant_any");
}
void q2_rows_any(const uint8_t*, size_t, int, const ActQ* const*, int, float* const*, int, int) {
    x86_only("q2_rows_any");
}
void q2_0_gguf_rows_multi(const uint8_t*, size_t, int, const ActQ* const*, int, float* const*, int, int) {
    x86_only("q2_0_gguf_rows_multi");
}
void q2_0_gguf_rows_multi_avx2(const uint8_t*, size_t, int, const ActQ* const*, int, float* const*, int, int) {
    x86_only("q2_0_gguf_rows_multi_avx2");
}
void s2_expert_vnni(const uint8_t*, const float*, float*, ExpertScratch&) {
    x86_only("s2_expert_vnni");
}
void s2_expert_vnni_q(const uint8_t*, const ActQ&, float*, ExpertScratch&) {
    x86_only("s2_expert_vnni_q");
}
void s2_expert_vnni_multi(const uint8_t*, const ActQ* const*, int, float* const*, ExpertScratchMulti&) {
    x86_only("s2_expert_vnni_multi");
}
void s2_expert_gu_rows(const uint8_t*, const ActQ&, float*, int, int) {
    x86_only("s2_expert_gu_rows");
}
void s2_expert_down_rows(const uint8_t*, const ActQ&, float*, int, int) {
    x86_only("s2_expert_down_rows");
}
void s2_expert_gu_rows_multi(const uint8_t*, const ActQ* const*, int, float* const*, int, int) {
    x86_only("s2_expert_gu_rows_multi");
}
void s2_expert_down_rows_multi(const uint8_t*, const ActQ* const*, int, float* const*, int, int) {
    x86_only("s2_expert_down_rows_multi");
}
void s2_expert_scalar(const uint8_t*, const float*, float*, bool) {
    x86_only("s2_expert_scalar");
}
void canonical_gu_avx2(const uint8_t*, const ActQ* const*, int, float* const*, int, int) {
    x86_only("canonical_gu_avx2");
}
void canonical_down_avx2(const uint8_t*, const ActQ* const*, int, float* const*, int, int) {
    x86_only("canonical_down_avx2");
}

bool iq256_supported(int) noexcept {
    return false;
}
bool iq512_supported(int) noexcept {
    return false;
}
bool kq256_supported(int) noexcept {
    return false;
}
bool kq512_rows(int, int) noexcept {
    return false;
}
bool iq3s_nl4_repack(const uint8_t*, int, uint8_t*) noexcept {
    return false;
}
void iq256_gu_rows(int, const uint8_t*, size_t, size_t, int, const void* const*, int, float* const*, int, int) {
    x86_only("iq256_gu_rows");
}
void iq256_rows(int, const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int) {
    x86_only("iq256_rows");
}
void iq4nl256_down_rows(const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int) {
    x86_only("iq4nl256_down_rows");
}
void iq3s_nl4_gu_rows(const uint8_t*, size_t, size_t, int, const void* const*, int, float* const*, int, int, bool) {
    x86_only("iq3s_nl4_gu_rows");
}
void iq512_gu_rows(int, const uint8_t*, size_t, size_t, int, const void* const*, int, float* const*, int, int) {
    x86_only("iq512_gu_rows");
}
void iq512_rows(int, const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int) {
    x86_only("iq512_rows");
}
void kq256_gu_rows(int, const uint8_t*, size_t, size_t, int, const void* const*, int, float* const*, int, int) {
    x86_only("kq256_gu_rows");
}
void kq256_rows(int, const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int) {
    x86_only("kq256_rows");
}

// The router lookahead's BF16 products have no ggml-cpu route, so these two compute.
void bf16_rows_dot(const uint16_t* w, int rows, int cols, const float* x, float* out) {
    for (int r = 0; r < rows; ++r) {
        double s = 0;
        for (int c = 0; c < cols; ++c)
            s += (double) bf16(w[(size_t) r * cols + c]) * x[c];
        out[r] = (float) s;
    }
}
void bf16_rows_dot_multi(const uint16_t* w, int rows, int cols, const float* x, int nt, float* out) {
    for (int t = 0; t < nt; ++t)
        bf16_rows_dot(w, rows, cols, x + (size_t) t * cols, out + (size_t) t * rows);
}
void bf16_rows_dot_multi_avx1(const uint16_t* w, int rows, int cols, const float* x, int nt, float* out) {
    bf16_rows_dot_multi(w, rows, cols, x, nt, out);
}
#endif

} // namespace guild::kernels::cpu
