# Round 12：注意力历史 bank 追加式原语（BankCat/KeySlot）——逐位正确但更慢，负结果

2026-12-29。目的：第 10 轮归因显示 add 14.33 ms 中约 7.10 ms 来自注意力 bank
`cat(keys)/cat(values)` 反向的 `CatBackward0` InputBuffer 累加（elementwise grid48 3,904 次
+ grid12 928 次）。本轮假设：用预分配大缓冲 + 追加式视图 + 自定义反向 scatter-add 替换
`cat`，减少这些 add kernel。

## 做法

- 实验副本：`target/bank_ready`（由 `target/dense_backend_ready` 复制，gitignored）。
- `native/new.cpp` 新增两个自定义 autograd Function：
  - `BankCat`：前向把最新一个 key 写入 `kbuf` 槽位并返回 `kbuf` 的 `from_blob` 前缀视图
    `[n,16c,H]`；反向把输出梯度 `g` 用 `copy_`（最后一个 bank，c==nchunks）或 `add_`
    （其余 bank）累加到独立的**梯度缓冲 `gbuf`**，对所有 key 边返回未定义/零梯度。
  - `KeySlot`：前向 `x.clone()`；反向返回 `gbuf` 对应槽位 `[n,16,H]` 的 `from_blob` 视图。
- `src/aten.rs` 增加 `bank_cat(keys,kbuf,gbuf,c,last)`、`key_slot(gbuf,k)` 桥接；
  `src/bin/torch_train.rs::forward_train_fused` 分配 `kbuf/vbuf/gkbuf/gvbuf`（`T::zeros`），
  用 `bank_cat` 构造 attention bank、用 `key_slot` 包装每个 key/value。
- 关键实现约束（调试得到）：前向存储 `kbuf` 与反向累加 `gbuf` **必须分离**——`kbuf` 的
  `from_blob` 视图被 attention matmul 作为 saved tensor 保存，反向若原地覆写 `kbuf` 会破坏
  前向保存值，导致 NaN（图路径 step 0 起出现；eager 路径因执行顺序不同曾表现为精确）。
  另外 `last` 标志必须是 `c == nchunks`（不是 `nchunks-1`）；`KeySlot::backward` 的
  `from_blob` 指针必须偏移 `k*16*H`；未定义梯度不能共享同一个零张量（会被引擎原地累加）。

## 逐位验收

`ALPHA_VERIFY_DUMP=1 ALPHA_FINAL_STATE_DUMP=1` 3 步 `train-stream`，与基线
`target/accept_gradfuse/base` 逐文件比对（`target/accept_bank/verify5` vs base）：

- **613/613 文件逐字节一致**（所有 `.bin` 逐位、`.json`/`.pt` 逐字节），diff 0。
- loss：1.0123767 / 1.0405265 / 0.99689174；grad_norm：0.5104099 / 0.7166128 / 0.64177847，
  与基线完全相同。
- graph_nodes 36,818，graph_setup_ms 402.6。

## 计时（ABBA）

直接调用原生 exe，32 步 `train-stream`，A1 B1 B2 A2，A=`target/dense_backend_ready`，
B=`target/bank_ready`；脚本与原始数据 `target/abba_round12/abba.py`、`summary.json`。
热步取步 4–31 的逐 step `elapsed` 差值（stdout 的 `elapsed` 为累计值）。

| 指标 | 基线 A | 候选 B | 变化 |
|---|---|---|---|
| 热步均值 (s) | 0.074983 | 0.077927 | **+3.93%** |
| 热步中位数 (s) | 0.074930 | 0.077776 | **+3.80%** |
| 整轮壁钟 (s) | 5.634 | 6.192 | **+9.90%** |

四臂 loss/grad_norm 逐项相同（`losses_grad_norms_identical: true`）。

## 为什么更慢（nsys 4 步 kernel 计数）

`target/accept_bank/nsys/{dense,bank}_kern.csv`：

| kernel 类别 | 基线 | 候选 |
|---|---|---|
| 总 launch | 61,268 | 71,900 |
| `CUDAFunctor_add` | 23,910 | 24,286 |
| `FillFunctor`（zeros） | 2,366 | 12,430 |
| copy | 2,284 | 2,476 |
| 总 kernel 时间 | 122.65 ms | 127.16 ms |

- add 数量**没有减少**：bank 输出边在引擎 InputBuffer 中仍要累加 3 层（× key/value）的
  贡献，`BankCat` 反向又额外多做一次 `add_`/`copy_` 到 `gbuf`。
- 为每个 key 边返回的未定义梯度被物化为独立的 `at::zeros`（不能共享），图捕获/重放中变成
  大量 `FillFunctor` kernel（+10,064 次/4 步）。
- 前向每 chunk 仍有一次 `kbuf` 拷贝、每个 key 一次 `KeySlot` clone，加上 `from_blob` 视图
  与额外节点，净效果是 +3.9% 热步。

## 决策

- **不采纳**为默认路径；默认保持 `target/dense_backend_ready` 与 `model/` 不变，
  `target/bank_ready` 仅作为实验副本保留。
- 第 10 轮假设 H1 被证伪：在 PyTorch autograd 引擎内替换 `cat` 不能减少 bank 反向的
  add kernel（引擎对多贡献边仍逐次 `add_`），必须把**整个累加语义**下沉到单个融合 kernel
  才可能回收 7.10 ms。
- 下一目标回到 H2：`AddmmBackward0` 的 bias 梯度 `aten::sum`（1,528 个 reduce ≈7.90 ms）
  与权重梯度累加（≈1.60 ms），需在 GEMM/反向层做真正的 kernel 合并（GEMM beta=1 或
  epilogue 融合），而不是仅换 autograd 节点。
