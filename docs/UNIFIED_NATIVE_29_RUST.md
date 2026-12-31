# Undefined native relation field — Rust 29

This is the single current Rust implementation of derivation 29. The previous
AlphaLang binary and Python research sources are historical workflows, not
automatic inference/learning fallbacks. The default Cargo executable is
undefined. No actual language course was run in this architecture audit.

## Build

On the audited Windows machine:
- tools/build_native29.ps1 -Backend cpu -Action test
- tools/build_native29.ps1 -Backend gpu-installed -Action test -Arguments @('cuda_actual')
- tools/build_native29.ps1 -Backend gpu-installed -Action test -Arguments @('runtime::tests')
- tools/build_native29.ps1 -Backend gpu-installed -Action test -Arguments @('cuda_batch_parallel_audit')

The Rust implementation directly executes tensor operations and autodiff through
tch 0.26. The CPU audit uses matching official standalone LibTorch 2.13.
The installed GPU route was independently audited against the local 2.14 nightly
CUDA13 C++ numerical libraries. The build script applies two precise
linalg-Cholesky API-name compatibility replacements in an ignored local copy of
the bridge, and the C++20 reserved identifier rename required by MSVC. No
mathematical function in the native model changes. The runtime loads the CUDA
DLL sibling of the *actual loaded* torch_cpu.dll on Windows because MSVC can
omit the CUDA registration DLL from the imports. An explicit CUDA request
cannot silently fallback to CPU. The existing Python installation is not run
for GPU numerical operations; only its pre-installed C++ library distribution
is used. The exact-match CPU backend remains independent. GPU compatibility is
specific to this verified machine/backend, not a guarantee for arbitrary
nightly releases.

Dependencies/downloads, actual weights, fixtures containing weights, optimizer
records, logs and active manifests stay under ignored private/ or target/.
Do not commit them. Nothing changes the old formal checkpoint or 09g raw files.

## Single source and runtime

- src/field.rs: full existing original high-order J matrix endpoint/closed
  relation math, exact derivative chain and separate integrated actual
  observation message, working/persistent state, internal native work;
  all 480 positions and 3840 scalar components retained.
- src/physical.rs: reversible finite raw bits across m/N, learned continuous
  carrier amplitude and phase, compact pair coordinates, actual selected
  sensor acquisition, physical commit blocks and incremental pure mechanical
  inverse. Actual quantized branch does not use fictitious straight-through
  gradient.
- src/runtime.rs: same causal field for actual acquisition, independent
  internal work and actual physical output acknowledgements, midstream input,
  revision of unsent data, pre-action future prediction distinct from real
  state; actual partial/full feedback causality. Exact measured teacher
  demonstrations, only if actual original condition and teacher projection
  were physically acquired. Actual complete feedback is compared with its
  previously recorded causal forecast; a partial acknowledgement's response
  does not score the unfinished whole-block forecast.
- src/learn.rs: full actually sampled continuous/discrete control score,
  real outcome and prediction learning, exact fixed actual event replay,
  candidate finite common descent and rollback; native direct coordinates and
  one-time v7 migration, active tensor-axis covariance.
- src/checkpoint.rs: strict checksummed original payload and immutable
  native checkpoint generations, dual working/persistent state, real event
  clocks, sent physical prefixes and causal lineage. Restart requires a real
  quiescent physical boundary. No midflight restore is claimed.
- src/education.rs, src/runner.rs: real prequential task harness: mixed
  natural-language/math/Rust, first actual action/result log written before
  feedback; only audited bounded Rust arithmetic AST is reconstructed into
  safe compilable code, never execute arbitrary model code. Unsupported code
  is explicitly rejected; richer code execution requires a real sandbox.
  Human listener feedback is external, never fabricated. All current task
  learning goes through the same Session and the same optimizer.
- src/undefined.rs: explicit CLI. Device auto or explicit selection, no
  automatic old runtime. Opt-in real learning command is separate from
  frozen mechanism checks. Candidate checkpoints never silently promoted.

The old 09g original tensor payload has 68 tensors, 52 moments and step189.
The imported bytes remain intact, as do original formal435/09g files and
result. In v7 all 68 parameter values and initial state remain bit identical.
Six dormant legacy moment blocks are archived, 23 changed blocks reset once,
23 exactly compatible blocks retained bitwise; step189 remains. Historical
unused code/sensor/read_norm/extra_language weight values are not used by
the live physical model or mutated through a historical effective chart.

## Acceptance scope

CPU frozen exact prior operator f64 max differences versus original
historical independently evaluated PyTorch mathematical reference:
field 2.78e-17, input gradient 1.53e-16, tensor_target gradient 2.43e-17,
internal time 5.55e-17. Historical Python reads exported weights or runs
one-time frozen mathematical comparison only, not active computation.

Actual selected measurement in a controlled physical mechanism fixture
produced different observed signal, actual transmitted message and
temporary brain differences 1.054918, 0.614706 and 0.139055; zero delivery
identity, no durable-write brain unchanged. Full sampled control and direct
physical-drive actual density replay exact zero error. Physical independent
roundtrip fixtures: 220 m/N/tail cases, 200 bounded noise cases. No word
prediction or next-token search.

Actual controlled interleaved wire fixture on CPU and GPU: 6 real acknowledged
pairs, exact immutable prefix, complete and partial real feedback boundaries,
new observation/thought while output incomplete, revision of uncommitted block,
pure mechanical UTF-8 result for a known physical waveform (not learned text).
The native dual state replay has zero error. Original actual receiver's
unobserved teacher projection generates no motor loss. State restoration
preserves event clocks and causal next cursor.

RTX 5060 Ti actual CUDA numerical audit (same original checkpoint and
same native input): f32 field max diff 2.98e-8, input gradient 4.47e-8,
tensor_target gradient 3.73e-8, internal time 2.98e-8. 20 actual single-state
native operations CPU .031701s, GPU .175004s; whole-card memory.used reported
1899→2212 MiB, not exclusive per-process allocation. Small launch-bound
workloads are slower on GPU; parallel independent-state native batches are
measured separately, never assumed speedups or model growth.

Current frozen autonomous queries still choose zero observations and no
intervention across distinct questions; they do not establish language,
mathematical or Rust task capability. Controlled mechanism fixtures and
synthetic optimizer tests are not training progress. No actual course,
formal weight replacement, or active pointer promotion occurred in this audit.
The intended next action is explicitly selected v7 checkpoint continuation
with genuine new mixed tasks (first actual attempt recorded, then feedback).
