# A failed strict history-prefix rewrite

The combined dense GPU trace records 15,616 strided add Grid48 launches
(23.837933 aggregate kernel ms) in four captured graphs. A natural sequence of
64 C16 chunks creates 63 distinct K/V history leaves; the existing per-read
concatenation of all previous leaves repeats the leaf fan-out. The number of
binary leaf-gradient additions implied by repeatedly accumulating each leaf's
future uses is 2 * 62*63/2 = 3906 per natural sequence, close to the 3904
observed Grid48 calls per graph. This is a diagnostic correspondence, not an
exclusive kernel attribution. It is quite different from forward concatenation
copy kernels, which are a small part of the trace.

Over exact reals each leaf receives a sum of its future prefix-read cotangents.
A persistent prefix chain reads the same values and can accumulate larger
prefix gradients with fewer launches. A strict rewrite would also require
identical floating point association for each individual leaf and all other
shared graph edges. In particular, the causal model also propagates gradient
through a chunk into earlier chunks, and uses the same shared parameters
throughout. The local gradient sum is not an isolated backward subgraph.

CPU diagnostic: actual current dense model weights and first existing real
natural batch (12 sequences, 1024 input positions and their next-byte targets),
actual CachedContinuous source, with the same sequential CPU mathematical
scan in both arms. A hook captured every original K/V bank cotangent and
every actual leaf gradient. Explicit descending-time f32 fold exactly matches
all 126 original leaf gradients. We replaced only the repeated all-leaf
concatenation by a functional append chain with original one-leaf cat at the
first step. Full forward logits and cross-entropy remain exactly equal.
However, full reverse execution matches only 3/126 historical leaf gradient
tensors and 2/40 parameter gradient tensors. There are 618,806 of 693,376
parameter gradient values different, max absolute difference 1.304e-8.
In reverse chronology, both last leaf cotangents match but the preceding
value leaf already has 4,649 of 12,288 elements differing.

This rejects the strict dtype/association contract. The findings neither
disprove the exact-real identity nor prove a CUDA speedup; the CPU scan is
not the GPU scan tree. No optimizer, changed checkpoint, GPU test, or
additional threshold/stage sweep was attempted. A future approximate
semantic path would have to be separately commissioned and evaluate learning
trajectory as well as error bounds, and is not part of this strict backend.

## Actual capture run-order follow-up

Ordering recorded GPU kernel nodes by observed first completion graph replay
start and selecting the exact strided add Grid48 signature yields 61 runs
with lengths 124, 122, 120, ..., 4 (3904 nodes total, 3843 adjacency
bound). This sharply localizes the repeated structure. It is consistent with
horizontal updates of multiple historical leaf gradients in each reverse
time stage, rather than consecutive operations on one leaf. Horizontal
coalescing can preserve each leaf's original f32 addition provided all
operands and destinations have proven independent byte ranges, no consumer
intervenes, and original stage barriers/liveness are preserved. The current
captured ATen TensorIterator kernels are opaque compiled closures in the
runtime; profile symbols and grid shapes do not identify the complete
operands/alias graph. No supported typed proof of disjointness exists yet for
those captured nodes. Therefore no graph-node replacement, kernel parameter
guessing or speculative fusion was performed. This is the boundary for a
future owned typed-operator lowering, not a demonstrated performance gain.
