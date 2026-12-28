# C16 native ABI v1: build and integrate

This target fuses the actual C16 preparation, exact four-warp scan schedule,
gate, and reverse update. It reduces launches, not model parameters or
training objectives. Scalar relations are supplied in
`examples/c16_fused.alpha`. The Rust frontend generates the f32 relation
expressions; the target lowering supplies 16-time/128-channel scheduling,
optional history and state storage. No arbitrary CUDA is accepted in the DSL.

## Build an actual cubin

```sh
cargo build --release
python tools/build_c16.py --alpha target/release/alpha.exe --source examples/c16_fused.alpha --out target/c16 --nvrtc PATH_TO_NVRTC_DLL
```

Use NVIDIA's NVRTC from a known installation, with the matching builtins
library available. The build receipt contains hashes of the source,
compiler executable, generated CUDA and cubin, NVRTC binary and flags.
`sm_120` is the tested target; do not silently substitute another device or
floating-point mode. No application weights or data enter code generation.

## Host integration

`include/c16_driver.hpp` is a standalone CUDA Driver API adapter, not the
private model host. Compile with the NVIDIA CUDA headers and driver library
(`cuda.h`, `cuda.lib` on Windows or `-lcuda` on Linux).
The existing real integration loads generated cubin bytes with
`cuModuleLoadData`, looks up the two symbols, and passes identical buffers
on the caller's CUDA stream. The adapter provides the same stable ABI;
it doesn't load weights or own tensors.

```cpp
#include "c16_driver.hpp"
// Establish CUDA context using the host's existing context/stream.
// cubin_bytes points to actual generated cubin from the build step.
alphalang::C16Module module(cubin_bytes);
module.forward(x, prior, prior_stride, history, b, z, out, tail, B, stream);
module.backward(x, prior, prior_stride, b, z, history, dy, dt, dx, dp, dh,
                B, stream);
// Synchronize all streams/graphs before destroying module in same context.
```

The snippet belongs inside an actual tensor host; it is not a freestanding
model runner. All pointers are CUDA device addresses. Host must check
dtype f32, contiguous dimensions below, finite input contract and exact
device/context, buffer sizes (no unsafe alias), valid stride, B, and retain
b/z for backward. Load module before graph capture. No arbitrary external
work executes from AlphaLang source.

| Buffer | Element shape |
|---|---|
| x, dx | B × 16 × 384 (q/k/r) |
| b, z, out, dy | B × 16 × 128 |
| prior, tail, dt, dp | B × 128; prior alone may have explicit positive batch stride |
| history, dh | B × 16 × 64 |
| grid | B × 8 × 1 |
| block | 128 × 1 × 1 |
| static shared bytes | 512 |
| dynamic shared requested by generic loader | 0 |

Null prior, history and dt are allowed; require corresponding dp/dh when
prior/history is present. The measured integration conservatively requested
an extra 512 dynamic bytes in addition to static 512; it is included in the
measured result. The minimal generic loader requests zero dynamic bytes
because the generated kernel uses static shared. This difference needs a
new end-to-end comparison before claiming a different performance number.

## Honest measured result

The anonymous [training ABBA summary](c16_training_abba_summary.json)
contains all four measured durations and exact artifact identifiers.
Here is the result for the tested same-model configuration:

| Metric | Existing CUDA Graph host | Generated C16 candidate | Change |
|---|---:|---:|---:|
| 32-step process wall (mean, seconds) | 5.3221 | 5.1643 | −2.96% |
| Hot compute (mean, ms/step) | 69.7752 | 69.0346 | −1.06% |
| CUDA Graph nodes | 33,878 | 32,726 | −1,152 |
| Allocated peak (bytes) | 857,360,384 | 857,360,384 | unchanged |

The same 693,376-parameter host, initial model, batch and optimizer were
used for all four runs. All four final weight files were byte-identical.
A preceding actual three-step comparison matched 613 files byte-for-byte,
including logits, gradients, optimizer moments and weights.

These are end-to-end training measurements on one RTX 5060 Ti with CUDA
Graph enabled; they are not a universal speed or memory claim, inference
result, or proof of improved accuracy. No synthetic timing was substituted
for the actual model. Raw private evidence is retained locally, not in
this repository; the summary retains the complete original receipt digest.
To independently reproduce a new claim, use authorized real data and
weights, preserve exact source/flags/shape/optimizer, freeze both runs,
compare raw outputs/gradients/weights, and time alternating A/B arms under
the same workload.

Current deployed model is unchanged. The generic adapter is separately
compile-tested; actual bitwise and timing validation was performed with
the existing model's independent C16 integration, not the small header.

## Incremental generation (negative result)

Separate synchronized ABBA real generation, same batch 2/prefix 640
and same seeded samples, reproduced 14 files byte-for-byte. The candidate
was **4.0% slower**, 0.782736→0.814041 seconds mean. Allocator peak
83,685,376→83,639,296 bytes, a small decrease. We do not enable it by default.
For the independently verified model host, training is opt-in via
the generated cubin path; inference requires a separate explicit switch.
Do not interpret this generation test as an inference speedup.
[Actual anonymous result](c16_generation_abba_summary.json).
