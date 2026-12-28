# Profile-led optimization: actual history-pair target and next bottleneck

The following is an anonymized analysis of a real six-step CUDA Systems
profile of the C16-only trained host, and of the later actual training ABBA
experiment. The original trace/CSV is private. Its exact CSV SHA-256 is
38805c744faca0d204bc6f75bd0c8f81e30a9870787086c04c1af928fe1e9dba.
No device trace, data, weights or model end-point hashes are in this repo.

## Why history write was the next target

The sum of reported GPU kernel durations was 370,135,978 ns. Two elementwise
add categories account for 91,861,599 ns (24.8183% of that sum): vectorized
50.068 ms and strided 41.793 ms. This is kernel busy-time accumulation,
not synchronized wall time; it is not a proof that all adds are redundant.

The actual model's history write operates (per point) on a strided first
half of its current value tensor and a contiguous second input:
f = RN(RN(.5*a)+RN(.5*b)); s = RN(RN(-.5*a)+RN(.5*b));
left = RN(f+s); right = RN(f-s). The original VJP analogue uses
df=RN(gl+gr); ds=RN(gl-gr); da=RN(RN(.5*df)+RN(-.5*ds));
db=RN(RN(.5*df)+RN(.5*ds)).
Although exact real algebra suggests left=b and right=a, that rewriting
is **invalid** under the original finite-precision contract. The DSL
expresses rounded operations and both VJP output relations separately.
NVRTC generates one actual forward and one actual backward kernel.
Read-only SASS inspection finds each includes 2 scalar global loads, 2
global stores, 3 multiply and 4 add instructions, consistent with common
subexpression sharing without algebraically eliminating output relations.

### Forward traffic estimate (logical, not measured device DRAM)

The 1024-token natural batch of 12 rows has 63 completed history writes;
the 512-token binding batch of 3 rows has 31. The final chunk does not
write history. Each write processes 16×64 elements per row:
(63×12 +31×3)×16×64 = 869,376 elements, 94 calls per optimizer step.

Original separate tensor expressions compute four multiplications:
each reads one f32 and writes one f32; four sums/differences each read
two f32 and write one. Thus 4×2+4×3=20 f32 logical transfers per element
(80 bytes). The generated kernel reads the two inputs and writes two
outputs =4 f32 logical transfers (16 bytes), while keeping intermediates
in registers where possible.

* Original logical forward transfer: 69,550,080 bytes per optimizer step.
* Fused logical forward transfer: 13,910,016 bytes per optimizer step.
* Difference: 55,640,064 bytes (53.0625 MiB). No physical bandwidth or
  backward traffic assertion is implied; caches, allocator buffers and
  real kernel schedule can change physical traffic.

The measured ABBA result validates a small practical improvement, not the
logical-traffic ratio: [actual pair result](pair_training_abba_summary.json).
Compared with generated C16 alone, hot compute time fell from 67.136075 to
65.901075 ms/step: 1.8395% less time, or 1.018740× speed ratio. Amdahl's
ideal upper bound if the entire old add category were eliminated, without
any overlap or side effects, would be 1/(1−0.248183)=1.3301×. This is *not*
a measured bound on this specific fusion; the pair only eliminates a
subset, and kernel accumulation is not wall time. Real peak allocation
was unchanged.

## The next large category: do not assume matrix products are expendable

Using the explicit broad name filter "gemm" or "gemv", the above profile
attributes 152,863,027 ns (41.2992%, 37,692 calls) to GEMM-like kernels.
Names containing reduce_kernel or sum_functor (separate categories)
total 51,135,329 ns (13.8153%, 25,188 calls), including split-K reduction.
These broad categories differ from narrower GEMM/reduction taxonomies;
the classification is recorded to avoid treating a reported combined
percentage as unique physical attribution.

One genuine mathematical repetition is identifiable in the actual train
forward. For the third block (layer index 2), its full projection
QKR=Linear_384(LN_2(v)) computes the same mathematical first 64 linear
outputs as a separate query call with the identical v and parameters.
The query call exists for each noninitial chunk with previous history.
There are exactly 94 such groups per optimizer step under this batch
protocol, and 869,376 duplicated scalar outputs if each uses its full
64-vector. A naive arithmetic count for the repeated 128→64 linear
projection is 869,376×128×2 = 222,560,256 multiply/add FLOPs per step.
The duplicated LN also sees identical data and weights. This is an
upper count of removable *forward work*, not a measured time saving.
Other layer query calls are not the same as their own QKR projections:
they use the third block's query weights, so their outputs cannot be
aliased.

There is a serious finite-precision qualification: the independent
64-output (small-N) GEMM and the 384-output GEMM may use different
accumulation orders, and sharing two layer-norm/autograd nodes could change
the order of backward accumulation. Therefore no new reuse implementation
or timing claim has been made. The next falsifiable step is a read-only
comparison of actual recorded third-layer inputs/weights and both projection
outputs (including gradients and parameter-accumulation order), with the
same precision modes and actual shape. Only if the full projection slice
and the old separate query are bit-identical, including correct VJP and
training trajectory, test a single controlled generated optimization.
If they differ, preserve both outputs or preserve exact reduction
scheduling; do not silently treat mathematical equality as floating-point
equivalence.

A large profile category is not permission to prune algebra. The required
history matmuls and MLPs are not redundant merely because their kernel names
repeat. Do not equate a change in launch count with learning improvement.
