# Round 11：融合梯度累加（FusedLinear / FusedLN）——逐位正确但无收益，负结果

2026-12-29。目的：第 10 轮归因显示 add 14.33 ms 中约 3.79 ms 是参数/权重梯度累加（小参数
vectorized grid1 2.159 ms + 权重 TBackward grid64/16/48 约 1.60 ms），reduce 7.90 ms 中 1,528 个来自
`AddmmBackward0` 的 bias 梯度 `sum`。本轮假设：在 C++ 桥接层用自定义 autograd Function 融合
`linear` 与 `layer_norm` 的前反向，把每个参数的梯度累加放进常驻缓冲（不再走引擎 `InputBuffer`
的 `add_`），从而减少 `add_` kernel 数量。

## 口径

- 实验副本：`target/grad_fuse_ready`（由 `target/dense_backend_ready` 复制，`native/new.cpp` 增补
  `FusedLinear` / `FusedLN` / `accum_grad` / `ar_grad_finish`，`src/bin/torch_train.rs` 的 `bn` 改走
  `ln_fused`、`linear` 改走 `linear_fused`（`j==2 && k=="mix"` 保留引擎路径）、四处 `backward()` 后调用
  `aten::grad_finish()`；`src/bin/aten.rs` 增加对应桥接声明与封装）。
- 基线：`target/dense_backend_ready`（未改动）。
- 严格验收：`ALPHA_VERIFY_DUMP=1 ALPHA_FINAL_STATE_DUMP=1` 3 步 `train-stream`，与基线逐文件比对
  （613 个文件：所有 `.bin` 逐位、`.json`/`.pt` 逐字节）。
- 计时：直接调用 `target/<arm>/torch_train.exe` 原生 32 步 `train-stream`，ABBA 四臂（A1 B1 B2 A2），
  取热步中位数（步 4–31 的逐 step `elapsed` 差值；注意 stdout 的 `elapsed` 是累计值）。
  脚本与原始数据：`target/abba_round11/abba.py`、`summary.json`。

## 关键过程：为什么先不一致、如何修到逐位一致

1. 首次实现 `dw = (x2.t().mm(g2)).t()`（转置视图）在 3 步验收中 447/613 文件不一致；差异只在
   `mix.weight` 块 0/1 的权重梯度（约 93% 元素，最大 6.5e-9）与 `mlp.0.weight`/`mlp.2.weight`（约 0.3%，
   最大约 1e-10），`o.weight`、所有 bias/LN/emb/pos 梯度与前向输出逐位一致。
2. Python 副本实验（`target/accept_gradfuse/replica_grad.py`，`auto`/`fused`/`engine` 三模式）确认：
   单算子 `F.linear` 下手工公式与 autograd 逐位一致；但多个 chunk 共享同一权重时，只有按引擎实际
   执行顺序累加才一致；hook 到达顺序与引擎累加顺序不同。
3. 用 `torch.profiler` 抓取 `auto` 模式 trace（`target/accept_gradfuse/auto_trace.json`），按
   `aten::mm` 输入形状找到 `mix.weight` 的真实梯度 GEMM：`(384,192)@(192,128)`（自然段 192 次）与
   `(384,48)@(48,128)`（binding 段 96 次），即 ATen `AddmmBackward0` 的公式是
   `dw = g2.t().mm(x2)`（连续 [out,in]），不是 `(x2.t().mm(g2)).t()`（非连续转置视图）。两者逐贡献
   在 32/96 个 binding 贡献上有 1 ulp 差异（最大 4.47e-8），累加后放大。
4. 改为 `dw = g2.t().mm(x2)` 后，Python 副本手工按 hook 顺序累加与 autograd 梯度**逐位相等**
   （maxdiff 0.0）；Rust 侧重编译 `native/alpha_torch_bridge.dll` 并更新
   `BACKEND_RECEIPT.json` 的 `runtime_artifact_sha256`（edf88684…3a1a0d）后，3 步验收
   **613/613 文件逐位一致**（loss 1.0123767 / 1.0405265 / 0.99689174，grad_norm 0.5104099 /
   0.7166128 / 0.64177847）。

## 结果（32 步 ABBA，原生 exe）

| 指标 | 基线 A（dense_backend_ready） | 候选 B（grad_fuse_ready） | 变化 |
|---|---:|---:|---:|
| 整轮壁钟（s，均值） | 5.19876 | 5.20436 | +0.108% |
| 热步中位数（s，A/B 均值） | 0.072279 | 0.072648 | +0.510% |

- 四臂整轮壁钟：A1 5.22597 / B1 5.20594 / B2 5.20278 / A2 5.17155 s；四臂 loss 与 grad_norm 全部逐项相同。
- 结论：**没有可复现收益**（热步略慢 0.5%，在噪声量级内；整轮 +0.1%）。原因：`accum_grad` 内部
  仍调用 `dst.add_(src)`，kernel 数量与形状未减少；融合只去掉了 CPU 侧 autograd 节点，而 CUDA Graph
  重放的热步瓶颈是 GPU kernel 时间与 launch 间隔，不是 CPU 节点。第 10 轮假设 H2 的"融合梯度累加
  以消除 add_"在当前实现方式下被证伪。

## 决策

- 不采纳该路径为默认后端；`target/grad_fuse_ready` 仅作为实验副本保留（gitignored），不进入
  `model/` 与默认 launcher。
- 保留的结论：ATen `AddmmBackward0` 权重梯度公式为 `g2.t().mm(x2)`（与 `(x2.t().mm(g2)).t()` 在
  逐元素上可有 1 ulp 差异），多 chunk 共享权重时引擎按节点创建顺序的逆序累加；自定义 Function
  节点在 `CppNode` 构造时取得 `sequence_nr`，与引擎顺序一致。
- 下一目标回到第 10 轮路线图：H1 历史 bank 追加式原语 + 融合反向 scatter-add（add 中 7.10 ms 来自
  `cat(keys)/cat(values)` 反向 InputBuffer 累加）；H3 LN 反向隐藏态 1.26 ms。
