# Reproducible compiled backend for the existing dense Alpha runtime

This is the complete, independent native execution candidate for the actual stable 693,376-parameter dense Alpha. It is not E01. Its source derives from the original `model/alpha-modern-rust` snapshot: all80 original source/required-code artifact digests are checked, four reviewed source files are transformed with a local exact patch, and normalized output source hashes must match the previously independently verified C16+pair integration. The build emits a receipt including executable/native DLL/graph DLL hashes. No model weights or data are copied or included, the real stable source and binary are never edited, and the runtime launcher requires a separate existing checkpoint, existing input and new output directory. Explicit rollback is to use the stable original executable or disable the compiled targets. It does not claim a promotion.

## Build and run

From an x64 Visual Studio developer command shell set `TORCH_ROOT` and `CUDA_PATH` to compatible installed Torch and CUDA distributions, use Rust/Cargo and the NVIDIA NVRTC library already compatible with the stable snapshot:

```text
python tools/prepare_dense_backend.py --out <new-stage-dir> --build
cargo build --release
python tools/build_c16.py --alpha target/release/alpha.exe --source examples/c16_fused.alpha --out <c16-build-dir> --nvrtc <nvrtc-library> --target c16
python tools/build_c16.py --alpha target/release/alpha.exe --source examples/pair_history.alpha --out <pair-build-dir> --nvrtc <nvrtc-library> --target pair
python tools/run_dense_backend.py --runtime <new-stage-dir> --backend compiled --c16 <c16-cubin> --pair <pair-cubin> --torch-root <torch-root> --cuda-root <cuda-root> -- <checkpoint> train-stream <data> <new-output-dir> 32
```

Argument placeholders denote externally supplied local paths, not repository files. The build script verifies the full source manifest before copy, requires a new destination outside the stable source, then applies the exact local patch with `git apply --check`. The launcher checks actual built artifact hashes and each generated cubin's digest and symbols against its NVRTC build receipt. `--backend original` selects fallback *within the candidate-built runtime*, not the separately existing original executable. For generation and inference, `compiled` intentionally leaves generated kernels disabled; the preserved default incremental generation path was faster than the earlier optional generated-inference experiment. No implicit mutating deployment takes place. The candidate launcher clears unsupported experimental optimization environment flags and rechecks the input checkpoint digest after execution.

## Direct original-versus-compiled acceptance

The actual stable dense executable SHA256 `05610aec3218c2e1fb7410ff8198543cae2c189c99660edb5d875b9da736f052` was compared with the freshly reproduced candidate binary `8cc43f3895cbd8cb4b092d19ecd3d05f107872594489c163fc605c238755a6e1`, using the same actual original stable model checkpoint, same real data (12×1024 next-byte positions plus3×512 binding), same FP32 math, same optimizer, same RTX5060Ti and native graph mode. The first three actual AdamW steps included bytewise gradients, model weights, optimizer moments, logits, true batches and final checkpoint: all613 files identical between original executable and candidate invoked via the new launcher. Input checkpoint digest unchanged. Four direct 32-step exclusive ABBA runs used the two native executables without wrapper process overhead in the measured wall clock, each 33 batch/endpoint files identical and all32 actual loss and gradient-norm rows equal.

| Metric | Original | Full generated C16+pair | Change |
|---|---:|---:|---:|
| 32-step native process wall | 5.21152 s | 5.14997 s | -1.181% |
| Mean of replay hot-step medians, optimizer included | 69.8779 ms | 67.5547 ms | -3.325% |
| Captured Graph nodes | 33,878 | 31,318 | -7.557% |
| Peak allocator bytes | 857,360,384 | 857,360,384 | unchanged |

The timing result is direct and not compounded from the two earlier separate benchmarks. It describes this dense workload only. It is not the independent E01 fixed projection speedup. On the same actual two-row 640-byte prefix, separate original and candidate executable `sample` (fixed seed) and `generate` each produced32 more bytes. Preserved original generation paths were selected: sampled raw bytes, logits, probabilities, sampled indices and related non-timing files matched14/14, greedy files13/13. Timing files were excluded, no generation speed claim. No hidden model research labels or capability update were produced. [Actual anonymous ABBA and build receipt](dense_backend_direct_abba_summary.json).

## Next evidence-backed target, not a speculative small layout sweep

The earlier actual dense trace had natural forward about11.34ms and binding forward about3.74ms in steady captured graphs, with independent forward branches reading immutable shared weights; backward order is shared and must not be casually parallelized. An explicit two-stream task graph might overlap independent forward workloads, while retaining actual parameter gradient accumulation order via event dependencies. The ideal overlap of these observed forward spans would be bounded by about3.74ms per step (roughly5% in that trace), not a guaranteed gain; resource contention and event dependencies could make it fail. To determine whether this is still useful after both accepted fusions, first acquire an **actual new combined dense** profile including stream/occupancy and branch spans, then implement one reversible separate-stream candidate only when measured idle/underutilized resources support it. True strict verification requires actual same-input full gradients and optimizer endpoints before any timing claim; if autograd stream accumulation differs, abandon the strict claim. The previously measured GEMM-share and register-layout failures remain negative evidence, and the W recompute memory policy is opt-in only, not a speed default. This target explores task topology and physical scheduling rather than changing model mathematics or adding another small pointwise fusion.


### Follow-up task placement

The independent natural/binding stream candidate has now been implemented and measured. It is an optional speed-versus-memory tradeoff, not the default; see [the actual two-stream acceptance and opt-in instructions](dense_task_stream_integration.md).
