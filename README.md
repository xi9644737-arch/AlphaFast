# Alpha Fast / 阿尔法语言
**v0.1.0 — deterministic CPU reference and experimental compiled C16 CUDA target.**

A small numerical language for the modern signed-alpha relation, not a complete neural-model deployment or general-purpose GPU compiler. Alpha Fast (CLI/ABI compatibility name: AlphaLang) evaluates pure relations, immutable bindings and explicit mutable state. The current operator is
```text
a = tanh(q)
alpha(a, k, s) = a*k + (1 - abs(a))*s
gate(q, k, s) = alpha(tanh(q), k, s)
```
This is not the earlier experimental α-SZ formula. The project contains **no model checkpoints, private experiment logs, training data, or credentials**.

## Alpha 本体 / native model research

The current experimental homogeneous relation model is available as independent source in [model/alpha-native](model/alpha-native/README.md). This is not the compiler's established Rust/CUDA ABI or a trained language-model release. [Research progress and limits](model/alpha-native/RESEARCH_PROGRESS.md).

The Rust CPU reference now supports `coupled(x, rows, cols)` for the current native relation reorganization. [Numerical contract and limits](docs/native_relation_reference.md).

## Run / 运行

Requires Rust and Cargo; no dependency packages. On Windows, add your Rust toolchain bin path if Cargo is not already on PATH.

```sh
cargo run --bin alpha -- run examples/recurrence.alpha
cargo run --bin alpha -- check examples/recurrence.alpha
cargo test
cargo run --bin alpha -- run examples/invalid_shape.alpha
```

The last command must fail with a shape error. `check` parses and executes the bounded deterministic program with printing suppressed; it reports errors/assertion failures through a nonzero exit status. It is not a static type system, formal proof, or a data-training operation. It validates reachable function bodies; unused relations are parsed but not evaluated.

## Syntax / 语法

```alpha
fn update(q, k, s) = gate(q, k, s);
let a = [0.2, -0.5];
state s = [0, 0];
repeat 3 {
    set s = update(a, [2, 3], s);
}
print s;
assert alpha(-0.5, 4, 2) == -1;
assert_close(at(scan([0.1, -0.3], [2, 4], 0), 0), gate(0.1, 2, 0), 1e-12);
```

* **Values:** finite IEEE-754 f64 scalars and flat vectors. Pairwise operations require the same vector length; scalar operands broadcast. Scalars are not one-element vectors. Invalid values, incompatible shapes and division by zero are errors.
* **Relations:** `fn name(args) = expression;` is pure, no implicit captures of global state. Relations compose, and can call other defined relations. Forward calls work only if the called relation is defined before runtime evaluation. Recursive evaluation is bounded.
* **State:** `let` is immutable; `state` is an explicitly mutable binding. `set` preserves its scalar/vector shape. `repeat` uses an integer count; this version uses a single binding namespace, so declarations inside repeated blocks are not per-iteration local bindings. Prefer declaring state outside loops.
* **Builtins:** `alpha(a,k,s)` requires coefficient in [-1,1]. `gate(q,k,s)` computes tanh first. `tanh(x)`, `abs(x)`, `len(vector)`, `at(vector, zero_based_index)`. `scan(q_vector,k_vector,scalar_initial)` returns a vector of actual post-update scalar states, in chronological order. Recurrent updates with vector state use `repeat` and `set`.
* `assert x == y;` checks exact values and shape. `assert_close(x,y,tolerance);` checks componentwise absolute error. No external file I/O, network, shell, clock, randomness, or hidden training primitive exists inside the language.

### Grammar (EBNF, lexical comments begin with #)

```text
program   = { statement } ;
statement = ("let" | "state" | "set") ident "=" expr ";"
          | "fn" ident "(" [ ident { "," ident } ] ")" "=" expr ";"
          | "print" expr ";"
          | "assert" expr "==" expr ";"
          | "assert_close" "(" expr "," expr "," expr ")" ";"
          | "repeat" expr "{" { statement } "}" ;
expr      = term { ("+" | "-") term } ;
term      = unary { ("*" | "/") unary } ;
unary     = "-" unary | atom ;
atom      = number | ident | ident "(" [ expr { "," expr } ] ")"
          | "[" [ expr { "," expr } ] "]" | "(" expr ")" ;
ident     = letter_or_underscore { ascii_letter_or_digit_or_underscore } ;
number    = decimal [ ("e" | "E") [ "+" | "-" ] decimal_integer ] ;
```
Function definitions are top-level only. The syntax is ASCII for identifiers and keywords; comments may contain Unicode.

## Verification and boundary / 验证与边界

`cargo test` exercises signed extrema and zero identity, actual scalar/vector recurrence, shape/finite rejection, prefix causality, repeat/state, pure relations, assertion handling, parser negatives and a deterministic finite grid of bounded inputs. The grid is an empirical finite property test, not proof of unbounded continuous generalization.

The language does **not** replace the user's Alpha model or its Rust/CUDA runtime. The CPU reference has no optimizer, automatic differentiation, training, image decoder, filesystem effects, or production interoperability. The separate specialized C16 compiler target below emits actual CUDA kernels without adding these features to the reference interpreter.

Next extensions, only after separate controlled implementation and review:
1. Typed observation packets: a separate host adapter can map continuous visual regions or byte observations into typed finite numeric tensors, explicitly recording shape, mask and order. Never embed file paths, labels or answer identities as shortcuts; preserve input semantics and causal visibility.
2. General multi-channel scan and backends: exact equivalent reference recurrence and CPU/GPU differential tests before accelerated kernels, then quantify actual memory/time. No claim of automatic acceleration today.
3. Content-addressed tests/cache: any future cache must key the complete source, imported dependencies, interpreter version, input content, and semantic options; tests must distinguish deterministic numeric conformance from fresh model training/evaluation. This version has no cache or imports, so no stale-cache claims.

中文概述：这是可以实际运行的数值 DSL。它集中表达签名 α 运算、可组合纯关系与显式状态递推；当前只提供 CPU 参考解释器。所有数学测试与未来真实模型训练分离，既不证明模型能力提高，也不会读取或修改现役模型。
## Experimental actual C16 GPU backend

The reference interpreter remains useful for scalar semantics. The specialized compiler path now compiles the actual signed-alpha C16 work unit to CUDA, without pretending the interpreter itself accelerates a model.

```sh
cargo build --release
alpha compile-c16 examples/c16_fused.alpha target/c16/alphalang_c16.cu
python tools/build_c16.py --alpha target/release/alpha.exe --source examples/c16_fused.alpha --out target/c16 --nvrtc PATH_TO_NVRTC_DLL
```

The program takes twenty scalar expression relations (preparation, affine composition, gate, and reverse feedback) into a typed f32 lowering. The fixed schedule is a 128-thread block for sixteen times and sixteen channels, two lanes/thread; it emits one forward and one backward kernel. Scalar relation changes change generated CUDA; unsupported effects, dynamic shape or unresolved calls are rejected. The reverse expressions are explicitly specified by the source, not automatic differentiation. The C16 schedule is a backend-specific audited target, not a general graph compiler.

Host ABI (CUDA pointers) and launch geometry:

```text
alphalang_c16_fwd(x, prev, stride, h, b, z, out, tail, int B)
alphalang_c16_bwd(x, prev, stride, b, z, h, dy, dt, dx, dp, dh, int B)
grid = (B, 8, 1), block = (128, 1, 1), dynamic shared = 0
```

Contiguous f32 x is [B,16,384] ordered q/k/r; b/z/out/dy [B,16,128]; previous state [B,128] with stride(0) supplied; tail/dt/dp [B,128]; history h/dh [B,16,64]. Null prev, h, dt are allowed; matching dp/dh must be supplied when corresponding input is non-null. The calling host must validate shapes, lengths, device, finite input contract and pointer ownership; the device kernel does not inspect array sizes. Only B>0 with matching geometry is supported. This interface saves b and z for backward and fuses surrounding preparation and gate computations into the scan boundaries.

NVIDIA NVRTC must be installed (the tool accepts an explicit library path). The build receipt hashes the source relation program, compiled AlphaLang executable, generated CUDA, cubin, NVRTC library and compiler flags. No build cache is used. The build script uses Python standard-library ctypes only to invoke NVIDIA's compiler; it does not execute generated code or access model data. The independent actual-model equivalence and training ABBA comparison has now passed for this fixed C16 shape. See the measured result and limitations below.

### Actual-model performance receipt

On a real 693,376-parameter Alpha training model with CUDA Graph and the same
initial state, real batches and optimizer, the generated C16 kernels
reduced 32-step mean process wall time **5.3221 → 5.1643 s (−2.96%)** and
hot compute **69.775 → 69.035 ms/step (−1.06%)**. All four alternating-run
final weights matched exactly; the prior 3-step comparison matched **613/613
files**. Graph nodes fell 33,878 → 32,726; measured peak allocation was
unchanged at 857,360,384 bytes.

These results are for one device and fixed shape, not a blanket improvement
or model-accuracy claim. The existing model is unchanged. Read
[ABI and reproducible integration instructions](docs/c16_native_abi.md)
and the [anonymous actual measurements](docs/c16_training_abba_summary.json).
The generic native adapter is in [include/c16_driver.hpp](include/c16_driver.hpp).
No private model weights, paths, logs or datasets are committed.

### Generation: an important negative result

In separate real incremental generation ABBA, the same two-row, 640-byte
prefix and same seeded sample gave 14/14 byte-identical outputs (including
raw logits/probabilities). However, mean synchronized time increased from
0.782736 to 0.814041 seconds (**4.0% slower**); peak allocator bytes decreased
83,685,376 → 83,639,296. Generated completed-C16 inference is therefore
experimental opt-in only, while the default remains the original incremental
path. A separate real 1024-token full inference verified logits, history
and both internal outputs exactly, but was not a fair isolated speed
comparison. See the [negative result summary](docs/c16_generation_abba_summary.json).

### Second compiled target: dual-output pointwise relations

The same verified Rust expression frontend now lowers a second target,
a generic strided two-input/two-output scalar relation with explicit VJP.
The actual history-write relation is specified in
[examples/pair_history.alpha](examples/pair_history.alpha), with original
rounded operations kept intact; see [pair ABI](docs/pair_native_abi.md).
Compilation, actual-model equivalence and the training ABBA comparison are now verified.


### Actual second-target result

Generated history-write pair is a second incremental optimization, measured
against the already generated C16 baseline in a distinct ABBA experiment:
32-step process wall **5.1826 → 5.0671 s (−2.23%)**, hot compute
**67.136 → 65.901 ms (−1.84%)**. All four final weight endpoints and 613
files from the preceding three-step verification were byte-identical.
Graph nodes **32,726 → 31,318**; allocated peak unchanged.
[Actual summary](docs/pair_training_abba_summary.json) and
[measured-profile/forward-traffic reasoning](docs/profile_history_pair_analysis.md).
The two measured optimizations are not multiplied across separate runs,
and no accuracy or universal inference improvement is claimed.

## Semantic compiler roadmap

See [the measured roadmap and numerical contracts](docs/semantic_compiler_roadmap.md). A real-GPU probe rejects naive common-subexpression elimination of a duplicated normalization and query projection: mathematical equality is not strict floating-point forward/backward equality. No model weights were updated and no speed claim is made for the rejected rewrite.

## Complete stable dense candidate

The combined generated C16 + pair backend can now be reproduced from the verified stable dense source snapshot with a local build and explicit launcher. Direct actual 32-step AdamW ABBA against the original stable executable measured **−1.18% wall, −3.33% hot-step**, with all optimizer endpoints bit-identical and generation left on the preserved original path. See [the integration, build and true comparison](docs/dense_backend_integration.md). This is an opt-in execution candidate, not a model or production deployment change.
