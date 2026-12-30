# Alpha native model — experimental research snapshot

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
