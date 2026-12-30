# Round 10：add / reduce 热点的来源算子归因（副本验证）

2026-12-29。目的：第 8 轮热重放画像显示单步 `add 23.2% + reduce 12.8% ≈ 36%` 不在 α 算子内，
但第 9 轮按 kernel 类型/grid 拆分后仍无法把 add 落到具体算子（CUPTI `graphNodeId` 连到的
`CUDA_GRAPH_NODE_EVENTS` 全是 Graph Node Creation）。本轮构造与真实训练步**结构同构**的 Python 副本，
用 PyTorch profiler 记录 `aten::add_`/`aten::sum` 的输入形状与所在反向节点，并用真实热重放步的
kernel 类型+grid 分布**校验副本**；校验通过后再做归因。

## 口径

- 副本：`tools/profile_round10/replica.py`（运行产物 trace/report 在 `target/profile_round10/`），镜像 `forward_train_fused`：3 层 × 2 段 × 16 块；
  自然段 `[12,1024]`（64 块，12288 标签）、binding 段 `[3,512]`（32 块）；40 个参数共 693,376
  （已对 checkpoint `target/dense_backend_ready/bench_A1/candidate.pt` 核对：`mlp.0.weight [512,128]`、
  `mlp.0.bias [512]`、`mlp.2.weight [128,512]`、`mlp.2.bias [128]`，MLP 隐藏宽 512，非 256）。
  一次 forward+backward，参数梯度清零后重放一次采集。
- 校验：对真实热重放步（`target/profile_round8/prof3.sqlite` 最后重放簇）与副本 trace
  （`target/profile_round10/replica_trace.json`）分别按 kernel 类型 + gridX 统计 add kernel：
  - vectorized add：真实 6,929 次、副本 6,929 次，**所有 grid 计数逐一相等**（grid 1:3412, 3:36,
    6:479, 9:4, 12:72, 15:4, 16:285, 18:4, 21:4, 24:964, 27:4, 30:4, 32:3, 33:4, 36:8, 39:4,
    42:4, 45:4, 48:669, 51:4, 54:4, 57:4, 60:8, 63:4, 64:571, 66:4, 69:4, 72:8, 75:4, 78:4,
    81:4, 84:8, 87:4, 90:4, 93:4, 96:4, 108:4, 120:4, 132:4, 144:4, 156:4, 168:4, 180:4,
    192:35, 204..756 每 12 一个各 4, 1536:63）。
  - elementwise add：真实 5,027 次、副本 5,026 次；唯一差异是真实多 1 个 grid 1。
  - 脚本：`tools/profile_round10/grids.py`、`tools/profile_round10/attrib.py`（产物 `target/profile_round10/replica_trace.json`、`replica_report.txt`）。
- 归因：副本 trace 的 CPU 侧 `aten::add_`/`aten::sum` 事件按输入形状与时间包含关系归到最内层
  `autograd::engine::evaluate_function` 节点；真实耗时取自 `prof3.sqlite` 最后重放簇。

## 结果（真实热重放步，add 14.33 ms / 11,955 kernel；reduce 7.90 ms / 1,531 kernel）

### add

| 来源算子（副本归因） | 张量形状 | kernel 类型 / grid | 次数 | 实测 ms |
|---|---|---|---:|---:|
| `CatBackward0`：注意力 bank `cat(keys)`/`cat(values)` 反向，InputBuffer 累加（自然段） | [12,16,64] | elementwise / 48 | 3,904（其中 add_ 3,845：Cat 3,782、Slice 62、Expand 1；另 out-of-place add 125） | 6.394 |
| 同上（binding 段） | [3,16,64] | elementwise / 12 | 928（add_ 901：Cat 870、Slice 30、Expand 1；out-of-place 61） | 0.704 |
| 小参数梯度累加：`[128]`（LN gamma/beta 1,894 + bias 564）、`[384]`（slice 375 + bias 284）、`[512]`（mlp.0.bias 282）、`[256]` 2、标量 2 | [128]/[384]/[512]/[256]/() | vectorized / 1 | 3,412 | 2.159 |
| 输入切片梯度累加（`SliceBackward0`，自然段 `x`） | [12,1024,128] | vectorized / 1536 | 63 | 1.376 |
| 输入切片梯度累加（binding 段） | [3,512,128] | vectorized / 192 | 35 | 0.053 |
| `mlp.0.weight` / `mlp.2.weight` 梯度累加（`TBackward0`） | [512,128] 283 + [128,512] 282 | vectorized / 64 | 571 | 0.714 |
| 隐藏态 LN 反向累加（`NativeLayerNormBackward0`，自然段） | [12,16,128] | vectorized / 24 | 964 | 0.678 |
| 隐藏态 LN 反向累加（binding 段） | [3,16,128] | vectorized / 6 | 479 | 0.320 |
| `mix.weight` 梯度累加（slice 375 + `TBackward0` 284） | [384,128] | vectorized / 48 | 669 | 0.637 |
| `o.weight` 梯度累加（`TBackward0`） | [128,128] | vectorized / 16 | 285 | 0.248 |
| 隐藏态残差累加（out-of-place add，自然段） | [12,16,128] | elementwise / 96 | 128 | 0.192 |
| 隐藏态残差累加（binding 段） | [3,16,128] | elementwise / 24 | 64 | 0.065 |
| 每块 kv 权重梯度累加（`ExpandBackward0`，`[12,16,T]`/`[3,16,T]`，T=16..1008） | 变化 | vectorized / 9..756（各 4 次） | 340 | 0.703 |
| `emb.weight` 梯度累加（`EmbeddingBackward0` + `TBackward0`） | [256,128] | vectorized / 32 | 3 | 0.004 |
| 其余（`[3,16,64]` 部分、`[12,64,64]`、`[3,64,64]` 等） | — | vectorized / 3 等 | 36+ | 0.023 |

合计 14.33 ms：注意力 bank 反向累加 7.10 ms（49.5%）、小参数+权重梯度累加约 3.79 ms（26.4%）、
隐藏态 LN 反向约 1.26 ms（8.8%）、输入切片梯度约 1.43 ms（10.0%）、T 尺寸 kv 权重梯度约 0.70 ms（4.9%）。

### reduce

- 1,531 个 `reduce_kernel` 中 1,528 个来自 `AddmmBackward0` 内的 `aten::sum`（bias 梯度对 batch 求和：
  `[192,128]`×384、`[192,512]`×192、`[192,64]`×252、`[48,128]`×192、`[48,512]`×96 等），
  另 2 个来自 `AddBackward0` 标量求和、1 个 `aten::mean`；共 7.90 ms。

## 结论

- add 与 reduce 热点都是 autograd 记账的小 kernel：add 平均 1.2 µs/次、reduce 平均 5.2 µs/次，
  单 kernel 数据量小（如 [12,16,64] 累加 12,288 元素），属**延迟受限**而非带宽受限；
  α 算子（C16 fwd+bwd 1.32 ms 2.1%、pair 0.2%）不是当前瓶颈。
- 最大单项是注意力 bank：每个块 `cat(keys)`/`cat(values)` 新建张量，反向把梯度逐个 `add_` 回
  之前所有 key/value 的 InputBuffer（自然段 3,782 + binding 段 870 次）。其前向 cat 拷贝与反向
  二次累加都来自「每块重新拼历史」的写法，不是数学语义要求。
- 其次是线性层 bias 梯度：每个块每个线性层一次 `sum` 归约（1,528 个 reduce kernel，7.90 ms），
  以及参数梯度逐个 `add_` 进 InputBuffer（权重 VEC 48/64/16/32 共约 1.60 ms，小参数 VEC 1 2.16 ms）。
- 隐藏态 `[12,16,128]`/`[3,16,128]` 的 add 只占约 1.26 ms（第 9 轮结论保持），隐藏残差融合不是首要目标。

## 下一步假设（第 11 轮起，需逐位验收）

- H1（优先）：历史 bank 原语——把 `cat(keys)`/`cat(values)` 换成预分配的追加式 bank 视图 + 融合的
  反向 scatter-add（每块 1 个 kernel 而不是 c 个 InputBuffer add），目标回收约 7.1 ms add 与
  前向 cat 拷贝；须保持 613 文件逐位一致或另行收缩契约。
- H2：融合梯度累加——每块权重/bias 梯度经 GEMM `beta=1` 或融合 epilogue 直接写入参数梯度缓冲，
  消除约 1,528 个 bias reduce kernel（7.90 ms）与约 1.6 ms 权重梯度 add；小参数 LN gamma/beta
  的 1,894 次 add 可用块级梯度缓冲后一次累加。
- H3：隐藏态 LN 反向约 1.26 ms（收益小，排后）。
