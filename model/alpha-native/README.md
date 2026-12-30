# Alpha native model

## 本地入口

正式源码在 `model/alpha-native`。本地运行需要工作区根目录的 `private`，权重、优化器、符号、起始状态和配置均不随源码分发。独立问题从同一份保存状态出发，不写回会话。以下命令在工作区根目录执行。

```powershell
python model/alpha-native/native_runtime.py "小林在左边，小雨在右边。小雨在哪？"
python model/alpha-native/native_runtime.py --reference 40 "小林在左边，小雨在右边。小雨在哪？"
python model/alpha-native/native_runtime.py --root private/conditional_01 "小林在左边，小雨在右边。小雨在哪？"
python model/alpha-native/check_condition.py
```

第一条按现役清单加载，第二条复现原训练脚本的归一化，第三条加载冻结的条件作用候选。清单的参考行数为 20，训练程序按两场的总行数 40 归一化，两者可能产生不同回答。只在复现时显式覆盖。普通加载校验清单提供的摘要和张量结构。回答含原始事件 ID、文本与停止标志，达到 40 次决策上限仍未停止计失败。

- `evidence_relation.py` 承担单一原生递推。旧模型的 `condition_rank=0`，无需附加参数。条件模型在同一开放作用前以输入调节矩阵，详见 [推导与边界](CONDITIONAL_ACTION.md)。
- `fit_condition.py` 用本地 CUDA 和现役模型训练。指定 `--out private/新目录名`，已有目录拒绝覆盖。模型权重从父模型迁移，新参数和重参数化坐标使用独立 Adam 状态。新优化器与现役的 EffectiveRelationOptimizer 不可互换。
- `evaluate_condition.py --root private/新目录名 --ledger "研究台账的绝对路径"` 生成新评测目录。`transfer_set.py --root private/新目录名` 作冻结后的迁移诊断。`verify_condition.py --ledger "研究台账的绝对路径"` 复核默认候选的已存结果，另存 audit.json。省略评测的台账参数时不做历史题面排查。
- `causal_action.py` 是第二十稿有限子族的数学实验，普通加载和作答没有调用它。旧推导及历史结果按当时实现解读。

## Original research snapshot

This is a standalone, untrained Python/PyTorch implementation of the current experimental Alpha model body. It is distinct from the Rust Alpha Fast compiler and its established operator ABI. The single continuing model state holds homogeneous interacting relations, not separately assigned skill modules. Two shared-endpoint 20×8 relations (320 scalars) are a temporary architectural choice, not a required or optimal size.

## Core update

For each relation, the incoming observation acts by the exact rank-one Möbius flow. The next internal step is computed from the newly formed relations themselves. For two relations, form Sᵢ = XᵢᵀXᵢ, Mᵢ = (XⱼᵀXᵢ)ᵀ(XⱼᵀXᵢ), Kᵢ = SᵢMᵢ−MᵢSᵢ and Wᵢ = SᵢSⱼSᵢ. The internal right rotation is the orthogonal polar factor of Aᵢ = βᵢI+Wᵢ+Kᵢ. Here βᵢ = max(‖Sᵢ‖F‖Mᵢ‖F, ‖Wᵢ‖F, numerical floor). The local quadratic-bound coefficient is a conservative choice derived from current relation magnitudes: centering S and M by half their respective norm upper bounds gives the bound G(R) ≥ ⟨K,R−I⟩ − β‖R−I‖²F/2. A bounded small-matrix Newton–Schulz iteration approximates the polar factor; finite precision is tested, not assumed exact. This structural objective is not a proof of intelligence.

Visual input is a high-density representation (temporary 8×24 grayscale raster); output is only normal text. Known Unicode scalars may share one reversible I/O event, with unseen characters falling back to UTF-8 bytes. The interface is an encoding, not a source of semantic knowledge. Actual emitted text is fed into the same state transition. Correct, complete and concise answers are learned; there is no forced minimum length, semantic answer mask, or independent text-generating model.

## Mathematical / interface checks (not a model benchmark)

```sh
python -m pip install -r model/alpha-native/requirements.txt
python model/alpha-native/check_math.py
```

No pretrained weights, private corpus, personal conversation, or third-party working paper is bundled. Source is a research candidate, not a production or competent language model. It still had weak semantic transfer in actual sequential teaching. See the adjacent research notes for evidence and limitations.

## Feedback correction

The tenth research derivation emphasizes externally distinguishable consequences rather than hidden-coordinate similarity. Two models that both identify a bounded quantity may still disagree about the meaning of the bound; evidence must distinguish the alternatives. `feedback.py` implements the existing open relation tangent and a projected, finite-step guarded shared-parameter correction. It operates on caller-supplied verified training feedback, not a fixed evaluation set. `python model/alpha-native/check_feedback.py` checks the algebra. The projection only constrains provided outcome losses; it is not a guarantee of old competence or correct free generation.

The same verified feedback now supports a ragged batched legal-content/stop risk. Its per-answer mean and maximum agree with the scalar decision calculation, without a new inference branch. Optional conditional weighting compares the full observation's answer risk with a fixed parent reference context that omits that observation; the reference is not optimized or recomputed during a finite update. This is an information-use heuristic, not a mutual-information estimate or proof of generalization. Run `python model/alpha-native/check_batched_decisions.py` for algebra and gradient checks.

The existing effective-coordinate optimizer optionally uses a bounded finite directional correction: evaluate a unit step, infer local directional curvature, then try the predicted bounded minimizer. Only actual sufficient decrease is accepted; failures restore the parent. The acceptance radius is updated from actual/predicted improvement, and the optimizer state records it. `first_actual_divergence` additionally anchors feedback to the first real wrong content or stop decision before the output departs from the verified canonical answer, rather than allocating all credit to later teacher-only prefixes. The selected failure is frozen for the finite update. These change learning only, not inference, and do not prove semantic generalization. `check_finite_decision_learning.py` checks the finite quadratic special case, nonfinite rejection, actual divergence, and gradients.

Verified contrasting outcomes under different observations can optionally train a reciprocal conditional consequence margin. For a pair of distinct verified outcomes, each answer's normalized negative log likelihood is compared in its own and the other observed context. An observation-independent preference cancels. Only teacher-verified distinguishable outcomes should be paired; arbitrary other answers are not valid negatives. The exact same observed prefix can be reused by multiple verified queries (including paired consequences) through `trajectory_consequence_objective`; both queries differentiate through the original native state. This is a learning candidate, not an inference dictionary or proof of semantic reuse. `check_paired_consequences.py` checks same-context cancellation and exact shared-prefix loss and gradient.

## Homogeneous state refinement candidate

`refine_relation_rows` doubles the rows inside each existing relation, not the number of specialized components. Let E replicate each relation row block with amplitude 1/sqrt(2); E^T E=I, so X^T X, cross-Gram terms, spectral norms and the paired right action are unchanged on the embedded subspace. P replicates the row action coordinates but leaves the column direction unchanged. Keep the original row-versus-column normalization measure, rec'=P rec E^T/sqrt(2), and state_scale'=sqrt(2) state_scale. The repeated target uses its new row count, hence target'=E target (with E acting on the row coordinate instead of flattened state). Effective text, generated and visual directions become P times their old values. Layer normalization sees repeated values and its affine parameters, shared readout, and readout scale are transported together. Thus migration preserves the original observation/generation law on the embedded subspace to numerical precision; afterward the model is not restricted to it. An orthogonal readout complement is initially silent there, but gives real feedback a gradient into the new degrees of freedom. This is an explicit research candidate, not a proof that growth is needed, automatic, or beneficial.

The optimizer's first moments are lifted as block covectors. Scalar historical second moments cannot in general be recovered exactly under anisotropic maps; preserve a conservative transformed mean-square bound and the accepted step count, not a claim of exact optimizer equivalence. `check_relation_refinement.py` checks the native action, output, visual entry, complement gradient, and a continued finite update. Construct a refined checkpoint with its recorded `rel_m` and `normalization_reference_m`; old checkpoints keep the default layout.

## Causal action discovery candidate (derivation 20)

`causal_action.py` implements the residual coordinate solution for a complete real observation block (equation 23), a bounded low-description affine recurrence search from verified binary decisions (equation 26), and the native invariant-subfamily action construction (equations 33–37). The persistent state is the original pair of relation fields; the causal coordinates are read from the field only for the current native finite action. A learned shared recurrence is not an answer lookup. The restricted candidate search retains the equally short feasible alternatives; it does not solve arbitrary variable binding, unrestricted history reconstruction, or migrate arbitrary parent fields. `check_causal_action.py` checks the residual minimization identity, native composition and linear readout. No private teacher records or weights are included.

## Native eye–brain field and tensor-lift research candidate

The latest candidate uses a single ongoing field with 480 physical state positions: a 120-scalar eye (15×8), a 360-scalar brain (20×8, 20×8, 5×8), and a stateless language readout from the brain. `CoupledEyeBrainAlpha` receives and computes an observation in the eye, then selectively transmits the actual eye result to the brain. Its learned brain-to-eye feedback and 16-mode joint low-rank coupling can also guide the next relative physical observation position. Transfer is distinct from observing or updating parameters. The existing scalar native alpha law is retained.

The tensor lift changes each of the 480 positions to a 2×2×2 order-three tensor. Call `model.tensorize(state, shape=(2,2,2))` after `migrate_coupled_eye_brain`, then use the same `advance`, `think`, and `read` interfaces. The activity is shaped `(batch, 480, 2, 2, 2)` (3840 scalars per state). The eight fibers run the original shared alpha law; no interaction between tensor axes and no independent model parameters are added. The symmetric lift reproduces scalar outputs to floating-point precision. The language readout averages fiber readouts. This is an intentional controlled representation change, not a claim that the tensor shape alone creates new relational capacity.

`eye_brain_trial.py`, `coupling_small_sample.py`, `eye_gaze_trial.py`, and `tensor_lift_trial.py` are reproducible research drivers. Teacher files and model checkpoints must be supplied locally; they are not included in the public repository. The latest tensor lift preserved the scalar candidate's answers in the actual comparison but did not improve generalization. This candidate has **not** replaced the saved official checkpoint.

## Multimode tensor relation and expression-consequence candidate

`MultimodeCoupledAlpha` is the follow-up to the direct-product tensor lift. It unfolds each actual relation tensor X[i,j,a,b,c] into compound indices (i,a) and (j,b,c) and applies the same native matrix Riccati action with contractions over the compound indices. This couples different tensor coordinates rather than evaluating eight independent scalar fibers. Eye input, prediction, brain feedback, transfer and expression consequences use learned tensor contractions. The whole 480-position state has 2×2×2 tensor elements. The one active observation path selects relative physical positions; sequential observation is its initial causal-location prior, not an alternative forward path. Brain expression choices use candidate outgoing event predictions and the shared symbol-action readout; UTF-8 is a deterministic external codec. Actual teacher verification supplies correctness/completion consequence labels after the free response. `MultimodeGradientOptimizer` performs gradient updates in effective coordinates with 2×2 covariance factors across the tensor modes, and standard moment updates for ordinary parameters. `multimode_expression_trial.py` compares this complete research candidate with the direct-product lift on identical teacher material. Both produced two complete correct responses on eight fresh interactions; the candidate remains experimental and has not replaced the official checkpoint.
