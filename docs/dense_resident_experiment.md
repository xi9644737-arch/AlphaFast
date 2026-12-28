# Resident batch scheduling experiment (not enabled)

The existing dense runtime captures a single forward/backward graph after two
real eager steps. AdamW remains host-enqueued. Every original step builds a
batch from the exact fixed CPU randperm, source rows and per-step binding seed;
the four i64 tensors are uploaded and copied to static graph buffers. AdamW
uses the actual host f64 bias corrections
`1-0.9^step`, `sqrt(1-0.999^step)` and identical ATen operations, then
`norm.item()`. Four loss scalar reads and explicit device synchronization
follow. These are actual boundaries, not permission to combine optimizer
updates. Capturing a single constant optimizer graph for all steps would
change those scalar corrections and the sequential state dependence.

## Tested alternative

The checked experimental patch is relative to the existing two-stream dense
stage, not the stable model snapshot. Build the stage using
`tools/prepare_dense_backend.py --out <new-stage> --task-streams`, apply
`tools/dense_resident_experimental.patch` there, and rebuild the native graph
DLL and Rust binary with the original x64 toolchain. For a private existing
checkpoint and stream, run its same train-stream CLI with the existing compiled
C16/pair cubins, `ALPHA_TASK_STREAMS=1`, and compare
`ALPHA_RESIDENT_BATCHES=0` vs `1`. This patch is deliberately NOT included in
the supported launcher. The true model and input are not distributed here.
Use `ALPHA_VERIFY_DUMP=1 ALPHA_FINAL_STATE_DUMP=1` for stepwise exactness; use
only `ALPHA_FINAL_STATE_DUMP=1` for the ABBA endpoint/state audit.

Both paths retain the same source indices, original seeds, graph capture shape,
two real warm-up steps, individual AdamW bias corrections, gradient clipping,
weight/moment update ordering and graph replay count. The experimental path
materializes future batches before training (no outcome-dependent data
selection), reuses the original static input buffers, and after the third step
enqueues each complete graph plus AdamW in the existing main CUDA stream. A
per-step device snapshot preserves the exact five scalars before the next
replay overwrites the graph outputs. CUDA events record completion estimates;
the tail is synchronized once before metrics are read. No multi-step optimizer
kernel, graph cloning or device-side conditional update is used. The original
task-stream join and backward dependency remain. The preexisting AccumulateGrad
stream warning remains visible and was not suppressed.

For one batch, storage is
8 * (12*1025 + 3*512 + 3 + 3) = 110736 bytes.
The extra resident set for 32 steps is 31 batches / 3432816 bytes
(maximum 359 extra batches / 39754224 bytes over the original 360-step schedule).
The same bytes cross PCIe, but before the first step; this does not eliminate
input transfer. A single captured graph is retained, rather than duplicating
roughly 31318 nodes per additional unrolled copy. The cost tradeoff is between
fixed preplanning/allocation, host gaps and queued execution; GPU computation
and AdamW arithmetic are unchanged. The previous combined single-stream
profiling table had 2424 memcpy API calls (295.69 total API ms), four graph
launches (136.057 total API ms), 136 stream synchronizations (1.53 total API ms)
and nine device synchronizations (0.128 total API ms) across the complete
profiled process. These API durations include warm-up/setup and host waiting,
are not exclusive device bottleneck times, and cannot be added as recoverable
hot compute. The same optimizer cannot be safely captured with static
bias-correction scalars across steps.

## Actual result

On RTX 5060 Ti, same real dense training and same compiled two-stream backend:

| Measurement | Original synchronized | Resident/queued | Change |
|---|---:|---:|---:|
| ABBA whole-process mean wall (s) | 7.642963 | 7.696784 | +0.70% |
| 29-step post-capture host tail (ms/step) | 72.389752 | 71.299457 | -1.51% |
| Allocator peak (bytes) | 924207104 | 927683072 | +3475968 |

Whole-process timing includes identical final Adam moment/gradient audit
exports on both sides. The tail comparison measures the actual synchronized
host interval after the third step, not a sum of kernel durations; per-step
candidate event times are explicitly distinguished from original host times.
Preplanning elapsed from train entry was approximately 82–84 ms. The
six-step full audit (including deferred-mode steps 3–5) matched all 1345
files byte for byte. All four ABBA 32-step runs matched all 153 files,
including endpoint, final Adam moments, final gradients and actual batch
plans, and all five scalar metrics on every step. Every process exited
normally. No new capability training or changed model is claimed.
Because whole-process speed did not improve and memory increased, no default
or supported optimization is introduced; do not extrapolate to longer
runs or sweep additional graph sizes. Source and anonymous measurements are
retained as falsifiable evidence.
