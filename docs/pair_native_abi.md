# Pair pointwise CUDA target (ABI v1, experimental)

The compiler accepts a pure scalar relation program with four role functions:
pair_left(a,b), pair_right(a,b), pair_vjp_a(gleft,gright), pair_vjp_b(gleft,gright).
Each may compose other pure scalar relations, which are parsed and lowered
rather than embedded as CUDA text. The two gradient relations must be an
explicitly supplied, reviewed VJP; this version does not automatically derive
or prove them.

```sh
cargo build --release
alpha compile-pair examples/pair_history.alpha target/pair/alphalang_pair.cu
python tools/build_c16.py --target pair --alpha target/release/alpha.exe --source examples/pair_history.alpha --out target/pair --nvrtc PATH_TO_NVRTC_DLL
```

The supplied source is the actual history-write arithmetic:
first = .5*a + .5*b; second = -.5*a + .5*b; left = first + second;
right = first - second. Exact ordered f32 add/mul/sub operations are retained.
We do **not** replace left by b or right by a, because that changes rounding.
The reverse graph similarly uses the actual sum/difference of output
gradients and ordered scaling. Input a is a strided view; b, both outputs
and both gradient output buffers are contiguous.

```text
alphalang_pair_fwd(a,strideA,b,left,right,int n)
alphalang_pair_bwd(gleft,gright,ga,gb,int n)
grid=(ceil(n/256),1,1), block=(256,1,1), shared=0
```

Shape contract: logical [N,64], n=N*64. strideA counts elements between
rows and is checked by host (the target supports the actual 128-element
row stride); no extra row/batch padding beyond the declared stride.
Missing upstream gradient pointers represent zero. Output buffers must
be valid CUDA-owned f32 arrays. The caller validates context and shape.
The source roles can express other two-output scalar graphs using the
same ABI; changing them changes generated CUDA but is not guaranteed to
produce a valid VJP or improve performance.

Compilation to sm_120 cubin has succeeded. Real model integration, exact
numerical/gradient comparison and fair endpoint timing are separate
acceptance steps; do not infer an improvement merely from code generation.


## Actual training ABBA (incremental benefit versus C16-only)

All four 32-step endpoints were byte-identical; prior 3-step actual
equivalence matched 613/613 files. CUDA Graph counts 32,726 → 31,318;
measured allocated peak remained 857,360,384 bytes.

| Metric | Generated C16 only | C16 + generated pair | Time reduction |
|---|---:|---:|---:|
| Mean process wall time (s) | 5.182577 | 5.067147 | 2.23% |
| Mean of run hot-step medians (ms) | 67.136075 | 65.901075 | 1.84% |

This is a distinct controlled comparison, not compounded with the
earlier C16-vs-original run. See the [four-run summary](pair_training_abba_summary.json)
and [profile/logic-traffic analysis](profile_history_pair_analysis.md).
