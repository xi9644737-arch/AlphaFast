# Native coupled relation CPU reference

Alpha Fast retains the original scalar signed-alpha language and existing GPU ABI. The experimental native model in `model/alpha-native` uses a different relation-state structure. The new pure DSL relation `coupled(x, rows, cols)` implements its internal two-relation reorganization, not its entire visual/text model or an end-to-end GPU training kernel.

`x` is a flat row-major vector of exactly `2*rows*cols` finite f64 values. Each block must lie inside the open spectral ball; the CPU reference uses a Cholesky check of `I-XᵀX`. Both relations are computed simultaneously from the original state. The rule has no hidden mutable state, history lookup, or fixed skill assignments. The result retains the input vector shape. Numerical work is charged against the interpreter step budget, and the reference imposes bounded dimensions for predictable execution; those guards are not a proposed limit for the model.

The current local-curvature coupled rule forms `S`, `M`, `W`, `K` and `β` as described in `model/alpha-native/README.md`, then approximates the polar factor with eight small-matrix Newton–Schulz iterations. Floating-point ordering is explicitly the CPU reference ordering. No claim of bitwise identity with PyTorch or GPU lowering is made. On one actual retained model field, the f64 reference matched the corresponding PyTorch internal update with max absolute difference 2.78e-17. The private state is not included.

Three native-operator correctness checks (per-relation spectral invariants, shape/nonfinite guards, DSL entry point), 19 existing language checks and five automatic pair-codegen checks passed. These are mathematical and software correctness checks, not model benchmarks or measurements of training performance.

Next step: lower the small-matrix relation primitive and its derivative without changing its declared numerical contract; use actual application feedback and resource measurements rather than synthetic capability scoring.
