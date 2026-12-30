# Round 8：热重放全量算子画像（nsys + CUPTI）

2026-12-29。目的：在已知 C16 的 SASS 从 16 指令降到 4 指令之后，用一次**热态**单步全量采集回答
"GPU 时间到底花在哪、4× 差距是否来自 α 算子本身"。采集对象是 3 层 × 2 段 × 16 块的真实训练步
（每步 96 个自然层块、192 个自然位置；pair 出现 2 次），6 步中第 2–5 步为 CUDA Graph 重放，
取最后一个重放簇（第 5 步）分析。

## 口径

- 采集：Nsight Systems 2026.1.3 `nsys profile --trace=cuda` 包裹
  `tools/run_dense_backend.py --runtime target/dense_backend_ready --backend compiled
  --c16 target/c16/alphalang_c16.cubin --pair <显式pair cubin> --torch-root <torch>
  --cuda-root <CUDA> -- <e458.pt> train-stream <data> <out> 6`，真实训练 6 步；
  第 0–1 步为预热，第 2–5 步为 CUDA Graph 重放（graph_nodes 31318），
  按相邻 kernel 间隔 > 2 ms 切成 4 个重放簇，取最后一个簇（第 5 步）。
- 解释：`prof3.sqlite` 中按 `graphNodeId` 非空筛出 GPU 执行 kernel；分析脚本
  `target/profile_round8/analyze3.py`、`show3.py` 输出分类汇总。
- 模型：3 层 × 2 段 × 16 块，每步 96 个自然层块（288 次 `alphalang_c16_fwd`、192 个自然位置、
  12288 个自然标签）。

## 结果（热重放单步，30,558 个 kernel，busy 61.67 ms，span 68.68 ms）

| 类别 | kernel 数 | busy ms | 占比 |
|---|---:|---:|---:|
| GEMM 类合计（cutlass + gemmSN + splitKreduce） | 8,948 | 26.97 | 43.7% |
| ├ 线性层 GEMM（cutlass 各 tile + splitKreduce） | — | ≈20.40 | 33.1% |
| └ 注意力矩阵乘（gemmSN_TN 564 次 + gemmSN_NN 120 次） | 684 | 6.57 | 10.7% |
| 逐元素 add（vectorized 6,929 + elementwise 5,026） | 11,955 | 14.33 | 23.2% |
| reduce_kernel（反向的求和/归约） | 1,531 | 7.90 | 12.8% |
| LayerNorm 家族（fwd 1.70 + grad_input 1.47 + gamma/beta 3.09） | 3,050 | 6.30 | 10.2% |
| 自定义算子 C16（fwd 0.35 + bwd 0.97） | 576 | 1.32 | 2.1% |
| softmax（fwd + bwd） | 186 | 0.76 | 1.2% |
| fill / copy / gelu / cat / pair / 其它 | — | ≈3.6 | ≈6% |

单个 kernel 最贵：`reduce_kernel` 7.90 ms、`elementwise_kernel` 7.37 ms、`vectorized_elementwise add`
6.96 ms、`gemmSN_TN` 6.33 ms、`cutlass nn_32x6` 4.56 ms、`nt_16x6` 4.05 ms、`tn_16x6` 2.62 ms、
`GammaBetaBackward` 2.59 ms、`nn_16x6` 2.36 ms、`nt_32x6` 2.33 ms、`splitKreduce` 2.15 ms、
`layer_norm` 1.70 ms、`grad_input` 1.47 ms。C16 与 pair 的 kernel 各自占比不到 2.5%。

## 启动间隙

31,328 个间隙，均值 0.22 µs、p95 0.94 µs、p99 2.05 µs、最大 28.5 µs；>2 µs 的只有 213 个（0.68%，
合计 0.85 ms）。7.02 ms 的总间隙是均匀摊在 3 万个 kernel 上的，不是少数大洞。

## 结论

1. **4× 差距不是 α 算子内核慢**：C16 全套（fwd+bwd）1.32 ms（2.1%），pair 0.12 ms（0.2%）。
   此前"C16 SASS 16→4 指令"的收益在这个口径下被反汇编证明存在，但不会改变全局占比。
2. **真正的大头是通用 GEMM 与 autograd 记账**：GEMM 43.7% + 梯度累加 add 23.2% + reduce 12.8%
   ≈ 80%。add 必须按 kernel 类型分开统计（两类 block 大小不同，同一个 gridX 对应不同元素数；
   第 8 轮初稿把 vectorized 的 `(48,1,1)`=24,576 元与 elementwise 的 `(48,1,1)`=12,288 元混在一起，
   下面的表已修正）：

   | kernel 类型（每 block 元素） | 次数 | busy ms | 主要 gridX → 元素数（次数） |
   |---|---:|---:|---|
   | `vectorized_elementwise add`（512） | 6,929 | 6.96 | 1 → ≤512（3,412，小参数/偏置梯度）；24 → 12,288（964）；48 → 24,576（669，隐藏态 `[12,16,128]`）；64 → 32,768（571）；6 → 3,072（479）；16 → 8,192（285）；1536 → 786,432（63，logits 梯度） |
   | `elementwise_kernel` add（256） | 5,026 | 7.37 | 48 → 12,288（3,904，宽 64 的历史/查询张量 `[12,16,64]`）；12 → 3,072（928）；96 → 24,576（128）；24 → 6,144（64）；6144 → 1,572,864（1）；768 → 196,608（1） |

   - 最大单一组是 elementwise 的 `(48,1,1)` 3,904 次/步（约 5.7 ms），对应 `[12,16,64]` 宽 64 张量
     （keys/values/query 路径）的梯度累加；隐藏态 `[12,16,128]` 的 add 合计只有 669+128≈797 次/步（约 0.8 ms）。
   - ≤512 元的小参数/偏置 add 有 3,412 次/步（约 3.4 ms），折合每个层块 11.85 次，与每层块的小参数
     （偏置、LayerNorm 向量）按使用点累加的数量级一致（未做逐参数归因）。
   - 正向段每个自然层块只有 2 次 add（残差），其余约 1.14 万次 add 在反向段。
   - **第 9 轮证伪**：若按第 8 轮初稿假设"隐藏残差 add 是最大热点、融合残差可回收大头"，实测隐藏态
     add 只有约 0.8 ms（1.3%），而宽 64 张量累加约 5.7 ms、小参数累加约 3.4 ms，所以"融合隐藏残差
     add"收益 <1%，予以拒绝；下一个可检验假设转向宽 64 历史/查询梯度累加与小参数梯度累加。
   - 逐节点归因：`CUPTI_ACTIVITY_KIND_KERNEL.graphNodeId` 能连到 `CUDA_GRAPH_NODE_EVENTS`，
     但后者 95,468 行的 nameId 全是 `Graph Node Creation`，拿不到算子名；节点级归因需要别的 trace
     （如 PyTorch profiler 的 autograd 节点记录）。
3. **LayerNorm 家族 10.2%**：其中 gamma/beta 梯度 3.09 ms 比前向 1.70 ms 还贵，是独立于 GEMM 的
   下一档热点。`gamma/beta` 是否已有可用的合并 kernel 尚未在 replay 路径核实，暂不作为已成立结论。
4. **下一步（按收益排序）**：
   - 把 GEMM 换成面向 `[B,16,D]` 小 M 的形状（当前 cutlass tile 以 32×6/16×6 为主，小 M 下
     利用率低）；attention 的 gemmSN 已经是 6.57 ms（10.7%），可并入同一形状优化；
   - 消除 autograd 重复累加：优先处理宽 64 的 keys/values/query 路径（约 5.7 ms/步）与小参数/偏置
     梯度（3,412 次/步、约 3.4 ms/步），目标是改写前向保存/合并梯度；
   - LayerNorm gamma/beta 合并（先核实 kernel 可用性）；
   - C16/pair 已不是瓶颈，优先级下调。

## 局限

- C16/pair 由主机运行时直接加载编译器生成的 cubin 并按 ABI 启动（`aten::register_kernel`），
  不经过 TVM 后端；画像中的 `alphalang_c16_*`/`alphalang_pair_*` 即这些 kernel。
- 只取了 1 个热步、1 种序列配置（3 层、seq 16、96 自然层块/步）；batch/序列变化会改变 tile 选择。
- add 的"梯度累加"归因是 kernel 类型 + grid 规模 + 正向段对照推断，未做 autograd 节点级 trace。
