// include/guild/runtime/host_sampler.hpp - the next token from a row of logits, on the CPU.
//
// The CUDA sampler's arithmetic (guild-kernels-cuda, sampler.cu) in serial form, as src/kernels/sampler_parity.cpp
// states it, so a request with a seed draws the same way on every backend: penalties on the raw logits, top-k,
// top-p over that list, min-p over its survivors, the temperature, and one Philox draw at (seed, counter).
#pragma once

#include <cstdint>
#include <vector>

namespace guild::runtime {

struct GenerationRequest;

/// `history`: the tokens so far, for the penalties.  `counter`: the position of the token these logits follow.  The
/// logits must be finite (core::validate_finite).
int32_t sample_on_host(const float* logits, int32_t n_vocab, const GenerationRequest& req,
                       const std::vector<int32_t>& history, uint64_t seed, uint64_t counter);

/// The draw in [0, 1) at (seed, counter).
float philox_uniform(uint64_t seed, uint64_t counter);

} // namespace guild::runtime
