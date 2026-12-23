# Metal backend (Apple silicon)

Guild runs `qwen35moe` (Ornith) models on the GPU of an Apple silicon Mac with an engine written for it. This document
says how that engine is built, why it is not a port of the CUDA one, how it is tested, what was measured, and what it
does not do yet.

**Status: experimental.** It has been checked against an independent reference on small random models, in every weight
format it reads (Q2_0 in the kernels only), and with the released Ornith-1.5-35B in Q4_K_M, on one Mac (see
[The released model](#the-released-model)).

## Build and run

macOS 15 or newer on Apple silicon, CMake and the Command Line Tools. Xcode is not needed: the shaders are compiled when
the engine starts (about a second the first time; macOS caches the result).

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGUILD_ENABLE_METAL=ON
cmake --build build -j"$(sysctl -n hw.ncpu)"
./build/guild run path/to/Ornith-1.5-35B-Q4_K_M.gguf
./build/guild serve path/to/Ornith-1.5-35B-Q4_K_M.gguf
```

The engine reads the GGUF as it is, tokenizer and chat template included. No pack is prepared, and a `.gpack` is refused
with that explanation.

## Why a separate engine

The CUDA engine's shape comes from a graphics card with little memory behind a slow bus. Experts live in system RAM, a
cache of them on the card, the CPU computes the misses, and host and device meet at flags inside a captured graph.
Apple silicon has one memory. The GPU reads every expert where the file is mapped, so all of that would be cost without
use.

HIP could reuse the CUDA sources because AMD's compiler accepts them. Metal's shading language is another language, so
every kernel is written again in any case. A translation of the handoff between CPU and GPU was tried on an M6 while
this was designed: it ran, and it gave wrong data, because ordinary writes are not visible to the other side while a
command buffer runs.

The precedent is GLM-5.3-Flash, which also has an engine of its own behind `GuildModel` and `GuildSession`. The command
line, the server and the terminal interface use the Metal engine through the same two classes.

## Parts

| Part | File |
| --- | --- |
| Memory, pipelines, command encoding, in plain C++ | `include/guild/metal/device.hpp`, `src/metal/device.mm` (the only Objective-C++) |
| Loading, state, the forward pass | `include/guild/metal/qwen35.hpp`, `src/metal/qwen35.cpp` |
| Weight formats, sixteen weights at a time | `src/metal/kernels/formats.metal` |
| Matrix times vector, embedding rows | `src/metal/kernels/matvec.metal` |
| Matrix times many tokens, on the neural accelerators | `src/metal/kernels/matmul.metal` |
| Norms, delta net, attention, routing | `src/metal/kernels/layer.metal` |
| `GuildModel` and `GuildSession`: prefix reuse, sampling, scoring | `src/runtime/metal.cpp`, `src/runtime/host_sampler.cpp` |
| Build option, shader text | `cmake/metal_backend.cmake`, `cmake/MetalSources.cmake` |

Weights are never copied: each shard is mapped and wrapped as a Metal buffer, or as several overlapping ones when it is
larger than the largest buffer Metal makes. A token is a handful of command buffers with nothing for the CPU to do in
the middle; the experts are chosen by the GPU and read by index.

A layer's dispatches between two barriers run at the same time. Each barrier in `qwen35.cpp` stands where a dispatch
reads what an earlier one wrote. A new dispatch needs the same question asked: Metal reports no error for a missing one.

### Prompts

A prompt is read in windows of 512 tokens on GPUs with neural accelerators (Apple family 10, the M5, and newer, with
macOS 26) and of 64 elsewhere. With accelerators, products for 8 tokens or more are batched: a tile of weights is
unpacked once for up to 64 tokens. From 32 tokens on the routed experts' rows are first grouped by expert.

The accelerators multiply numbers of 16 bits at most. With a 32-bit operand Metal's matrix product computes on the
ordinary cores instead, on an M6 at 2.4 trillion multiply-adds a second and not 9.9. Rounding to 16 bits would move each
result by 2e-4 of its size. So every weight and every input is split into two halves, the rounded value and what the
rounding left out, and three products make up one. The result is as exact as with 32 bits throughout, 4e-7 to 1e-6 off
double precision for Ornith's matrices.

A prompt therefore leaves the state its tokens would leave one by one, to within rounding, however it is cut. There is
one exception, which no arithmetic of limited precision avoids. When two experts' scores for a token's last place are as
close as the rounding, two ways of reading may choose differently. Neither choice is wrong, but the logits then differ
visibly for some tokens. In 469 tokens of real text, 18760 such choices, this happened once, with scores 4.5e-5 apart.

### State and prefix reuse

The delta-net layers carry a state that cannot be rewound to a shorter context. A request continues the live context
when its prompt extends it. Otherwise it goes back to one snapshot, taken after the prompt's last `<|im_start|>`, which
is where a chat's next turn still agrees with this one. Otherwise it reads the prompt from the start.

### Failures

A GPU failure, or scores that are not numbers, ends the request it hits and empties the state, so the next request reads
its prompt from the start. The model stays ready, because macOS also discards the commands in flight when another
program crashes the GPU. After three failures in a row it reports that it is not ready and has to be loaded again.

### Memory

Everything has to fit what Metal lets the GPU keep resident, and the plan leaves 4 GiB to the system
(`plan_unified` in `src/memory/planner.cpp`). The context is at most 32768 tokens, and shorter when the model would not
fit otherwise. The plan goes by the size of the file itself.

What the GPU may hold is a system setting, `iogpu.wired_limit_mb`, and by default only a part of the RAM. The M6 used
here has 32 GiB and the limit raised to 30.4 GiB: there Ornith's Q4_K_M (20.2 GiB) is planned at the full 32768 tokens.
With a limit of 21.3 GiB, two thirds of the RAM, it is refused, and the message names the setting that would make room.
On 24 GiB it is refused in any case.

When the model is loaded, the file is read and locked in memory before the GPU takes it over, unless all of it is there
already. The GPU would fetch it by itself, but page by page. On the M6, where Ornith first has to push other programs
out, it was ready after 8.1 s this way and after 11.3 s without (three starts each).

macOS unwires a model about 2.4 s after its last command, and the next token waits until all of it is wired again. The
engine therefore repeats its request for the memory twice a second, until three minutes after the last command, and
keeps the file locked for that time; then the system may have the memory back. The lock is there because the request
alone was not enough: while the programs that had made room fetched their memory back, macOS now and then took the
model's, and a token took 2.7 to 12.5 s. With the lock, the first token after a pause of 5 s took 33 to 50 ms in ten
tries, on a Mac busy with other work. macOS locks no file that is mapped privately, so `GgufFile` maps shared there.

A 32 GiB Mac has little room beside Ornith: 27 GB were wired while it ran. Other programs are swapped out when it loads,
and are slow until they have their memory back.

## Tests

All run without a model download, in about a minute one after the other on an M6 busy with other work:

| Test | What it compares |
| --- | --- |
| `metal_kernels_test` | Every weight format with every code value against ggml's decoder; batched products, routing ties, gates and attention against plain CPU code |
| `metal_engine_test` | Small random models, twelve of them with unusual dimensions, against a double-precision reference (`tests/metal/qwen35_reference.hpp`): token by token, in windows, across snapshots; the file locked and released |
| `metal_runtime_test` | Prefix reuse, chat turns, sampling, stop strings, cancellation, scoring, refusals, recovery from a GPU failure |
| `metal_tui_test` | The terminal interface on the engine: a file, a catalog name, clearing in mid-answer |
| `host_sampler_test`, `tokenizer_gguf_test`, `planner_test` | The parts that need no GPU, in every build without CUDA or HIP |

The first three also run as `*_validated`, with the kernels' memory accesses checked (`MTL_SHADER_VALIDATION`). An
out-of-bounds write goes unreported otherwise. That check does not look into Metal's own matrix product, but here that
reads only tiles the kernels have filled, and every access to a buffer is theirs.

The reference was itself compared with llama.cpp's CPU graph (3cf03257) on four such models. With F32 weights, and F32
K/V caches on both sides, the logits, which reach 19, differed by 1.2e-5 at most. With its usual settings llama.cpp
differs more, for two reasons:

- Half-float caches, which this engine has too, make llama.cpp's attention less exact on this CPU. Its result for its
  own queries, keys and values was off by 0.003 (of 3), against 4e-7 with F32 caches. The logits then differ by up to
  0.006, and by 0.004 between llama.cpp's own two ways to compute attention.
- With quantized weights it rounds the activations to 8 bits, which this engine does not (0.38 in the median row for
  Q4_K). With the reference's activations rounded in the same way, 4e-6 were left.

## The released model

Ornith-1.5-35B, `Ornith-1.5-35B-Q4_K_M.gguf` (21.7 GB, `ornith-ai/Ornith-1.5-35B-A3B-GGUF`), on an Apple M6 (12 GPU
cores, 32 GiB), macOS 27.2.1, December 2026, with other programs running. llama.cpp is 3cf03257 with its Metal backend,
all layers on the GPU, windows of 512 tokens.

### Accuracy

469 tokens of English prose, code and several other languages, one by one, against the reference computed in double
precision. The token ids of both engines were the same.

| | Same best token | KL divergence, median (largest) | Largest logit difference, median (largest) |
| --- | ---: | ---: | ---: |
| Guild | 469 of 469 | 2.6e-10 (2.9e-8) | 0.0004 (0.0017) |
| llama.cpp, Metal | 452 of 469 | 0.0016 (0.27) | 0.83 (4.2) |

llama.cpp computes more in 16 bits. That does not make its text worse: its loss per token was 1.5479, the reference's
and Guild's 1.5519. Read in windows, Guild's logits were within 0.0013 of the reference's for prompts of 1 to 440
tokens, and within 1.1 after the choice of experts described under [Prompts](#prompts).

### Speed

Medians; the text was Guild's own documentation.

| | Guild | llama.cpp |
| --- | ---: | ---: |
| 2048-token prompt | 566 tok/s | 603 to 749 tok/s |
| Reading up to 4096 tokens | 565 tok/s | 803 tok/s |
| from 4096 to 8192 | 452 tok/s | 689 tok/s |
| from 8192 to 12288 | 338 tok/s | 566 tok/s |
| from 12288 to 16384 | 241 tok/s | 494 tok/s |
| One generated token | 24 ms, up to 30 with the Mac busy | 24 ms |

Prompts are where Guild is behind, and more so the longer they are: its attention does not use the accelerators yet. How
long a token takes depends on what else uses the memory; generation is limited by that and not by arithmetic (the
matrix-vector kernel read a 417 MB matrix at 133 GB/s).

A chat's next turn is short. With 512 tokens held, 8 more took 70 ms, 32 took 141 ms and 128 took 305 ms. Without the
accelerators (`GUILD_METAL_MATMUL=0`), which is how older GPUs read, a 1024-token prompt went at 124 tok/s.

`GUILD_METAL_PROFILE=1` runs every dispatch alone and prints the GPU's time per kernel. For the 2048-token prompt that
was 41% for the routed experts' products, 30% for the other batched products, 14% for the delta net's step and 6% for
attention.

## Not done yet

- Qwen3.8-Flash-Next (`qwen4exp`): hyper-connections, the n-gram table and sparse attention. Its experts also need more
  memory than a 32 GiB Mac has, so it needs a tier on the SSD.
- Speculative decoding. Every decode strategy is accepted and decodes one token at a time.
- Batch slots, `.gpack` input, `guild-generate` and the Python server in `serve/`.
- Attention on the accelerators, for long prompts (see [Speed](#speed)).
- Batched products on M1 to M4, whose prompts go through the matrix-vector kernels.
- An entry in the kernel registry: the ABI has no Metal backend (`include/guild/abi/kernel_abi.h`).
