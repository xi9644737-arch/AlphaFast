# Automatic VJP derivation for pure scalar pair relations (experimental)

This is the next step of F09: the compiler no longer requires a hand-written
VJP for a pure two-input/two-output scalar relation. `compile-pair-auto`
parses the forward `pair_left(a,b)` / `pair_right(a,b)` relation definitions,
builds the actual reverse graph in real arithmetic, and emits either the
existing audited ABI or a new forward-recompute backward ABI. The generated
forward kernels are unchanged in structure; the explicit `compile-pair` path
is untouched and remains the reference.

## What is derived

For each forward operation the reverse graph accumulates cotangents in node
order (input order first, so the resulting f32 add order is deterministic):

| forward | reverse contribution |
|---|---|
| `neg(x)` | `neg(d)` |
| `add(x,y)` | `d, d` |
| `sub(x,y)` | `d, neg(d)` |
| `mul(x,y)` | `d*y, d*x` |
| `div(x,y)` | `d/y, neg(d*x/(y*y))` |
| `tanh(x)` | `d*(1 - tanh(x)^2)` |
| `abs(x)` | `sign_select(x, d)` |
| `exp(x)` | `d*exp(x)` |
| `fma(x,y,z)` | `d*y, d*x, d` |
| `sign_select(x,h)` | `sign_select(x, d)` on the `h` input only |

Gradient accumulation uses the same ordered `add` the explicit source uses.
The compiler then checks whether each gradient expression actually depends on
the forward inputs `a`/`b`:

- **input-independent** (e.g. the linear history write): the old
  `alphalang_pair_fwd` / `alphalang_pair_bwd` ABI is reused, so existing
  compiled callers need no change;
- **input-dependent** (e.g. a `tanh` gate): a new backward kernel is emitted:
  `alphalang_pair_auto_bwd(a, strideA, b, gleft, gright, ga, gb, n)`, which
  reloads `a` (strided view) and `b` and recomputes only the forward nodes the
  gradients need. No activation is saved between forward and backward; the
  cost is extra read + recompute in backward.

Input-dependent gradients are not bitwise-equal to an explicit reference in
general, because the explicit VJP may have been algebraically simplified or
may round in a different order; the contract for them is the real-arithmetic
VJP with a stated tolerance (see below), while the forward stays strictly
identical. The compiler rejects a source that defines explicit
`pair_vjp_a`/`pair_vjp_b` (ambiguous contract), unknown/forward references,
vectors, non-scalar effects and wrong arity.

## Commands

```sh
cargo build --release
alpha compile-pair-auto examples/pair_history_fwd.alpha target/pair_auto_linear.cu
alpha compile-pair-auto examples/alpha_gate_auto.alpha target/pair_auto_gate.cu
python tools/build_c16.py --target pair-auto --alpha target/release/alpha.exe \
  --source examples/pair_history_fwd.alpha --out target/pair_auto_linear_build \
  --nvrtc PATH_TO_NVRTC_DLL --arch sm_120
```

`examples/pair_history_fwd.alpha` is the forward-only form of
`examples/pair_history.alpha` (the actual dense history write).
`examples/alpha_gate_auto.alpha` is a gate with `tanh`, `abs` and a constant
that makes the gradients input-dependent. `tools/build_c16.py` records
`schema`, `abi`, `generator_target=pair-auto`, `vjp_mode=automatic` and
`vjp_input_dependent` in `build_receipt.json`. The linear forward-only source
reuses schema `alphalang_pair_build_v1` and the old ABI, so
`tools/run_dense_backend.py` accepts it with no launcher change; the gate
receipt uses schema `alphalang_pair_auto_build_v1` and is not accepted by the
current launcher (no caller in the dense runtime uses that ABI yet).

## Evidence

Driver-level GPU checks (`tools/verify_pair_auto_gpu.py`, ctypes to the CUDA
driver, RTX 5060 Ti, sm_120):

- linear source: 12 forward+backward cases (batch 6/3/2, stride 128/64/96,
  gradient masks both/left/right/none) are **bitwise identical** to the
  explicit VJP cubin; the edge-value case (signed zeros, subnormals, 1e-20,
  ±3e38) is bitwise identical too. On 1,048,576 elements a 300-iteration
  event timing gave forward 17.66→17.31 μs and backward 25.80→15.66 μs in
  this run; the backward number is dominated by measurement noise (the same
  kernel family measured 16.41 vs 16.96 μs in the first pass) and is not a
  speed claim.
- gate source against float64 analytic VJP: forward left/right max abs error
  3.7e-7/3.6e-7; backward ga/gb max abs error 1.67e-6/3.97e-7, max relative
  1.93e-4/1.91e-4 over random q in [-2,2], k random. At the `q=0` kink
  (`sign(0)=0`) `ga` is bit-equal to `k` with `gleft=1, gright=0` and `gb` is
  exactly zero; at `|q|=20/50` the tanh saturates to ±1 in f32, so the
  q-gradient is exactly zero; null-gradient calls produce zero outputs.

Real dense runtime acceptance (`target/dense_backend_ready`, actual stable
693,376-parameter dense Alpha checkpoint, real `alpha_cachetrain_data.pt`
stream, `train-stream`, CUDA Graph, RTX 5060 Ti, compiled C16 cubin
`9386db2d…` on both sides):

- **strict stepwise audit**: 3 steps with `ALPHA_VERIFY_DUMP=1
  ALPHA_FINAL_STATE_DUMP=1`, explicit VJP pair cubin vs auto-VJP linear pair
  cubin. Both runs exited 0 and wrote 613 files each (batches, logits,
  gradients, weights, Adam moments, endpoint). **613/613 files are bytewise
  identical.**
- **32-step endpoint ABBA**: four runs, 33 files each, all 33 files identical
  across all four runs (endpoint and final Adam moments/gradients). Graph
  nodes 31,318 and peak allocator bytes 857,360,384 on both sides.
- **wall time (whole process, includes Python launcher)**: A1 5,912.3 ms,
  B1 6,398.2 ms, B2 6,426.0 ms, A2 6,337.7 ms. Explicit mean 6,125.0 ms,
  auto mean 6,412.1 ms (+4.7%). The A runs themselves differ by 7% and the
  B runs sit between them, so this is drift/noise, not a regression or a
  speedup. The auto linear cubin is **not promoted as a performance
  optimization**; it is the correctness-equivalent automated path. No claim
  is made for the gate kernel's throughput (no dense caller).

SASS of the linear auto backward differs from the explicit one only in
register naming/ordering (96 instructions each), as expected for the same
arithmetic written from the reverse graph.

## Next targets (not done)

1. Feed an actual input-dependent relation into the dense runtime and compare
   the forward-recompute backward against an explicit save-activation VJP on
   the real gate shape: memory (bytes saved/read) vs tanh/abs recompute.
2. Constant folding of the reverse graph for the linear case, so the auto VJP
   emits the same minimal expression sequence as the hand-written one.
3. `pair_auto` ABI integration in the launcher/runtime for input-dependent
   gradients only after a real relation needs it and a strict/contracted test
   exists.
