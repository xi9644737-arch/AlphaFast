"""Isometric refinement of the same two homogeneous relation fields.

Duplicate row coordinates with 1/sqrt(2) amplitude; the original dynamics
is invariant on the embedded subspace. Complementary readout directions
can receive actual learning credit without a change to migrated predictions.
"""

import copy, math, torch
from evidence_relation import EvidenceRelationAlpha


def row_refinement(old):
    d, m, k = old.d, old.m, old.k
    dtype, device = old.code.dtype, old.code.device
    # Repeat the entire row block inside each of the two relations.
    eri = (
        torch.arange(d, device=device)
        .reshape(old.n_relations, old.rel_m, k)
        .repeat(1, 2, 1)
        .flatten()
    )
    pri = torch.cat(
        (
            torch.arange(m, device=device)
            .reshape(old.n_relations, old.rel_m)
            .repeat(1, 2)
            .flatten(),
            torch.arange(m, m + k, device=device),
        )
    )
    E = torch.nn.functional.one_hot(eri, d).to(dtype) / math.sqrt(2)
    P = torch.nn.functional.one_hot(pri, m + k).to(dtype)
    Dinv = 1 / P.square().sum(0)
    return E, P, Dinv


@torch.no_grad()
def refine_relation_rows(old, complement_fraction=0.05, seed=1):
    if complement_fraction < 0:
        raise ValueError("invalid complement fraction")
    E, P, Dinv = row_refinement(old)
    new = EvidenceRelationAlpha(
        old.symbols,
        rel_m=2 * old.rel_m,
        normalization_reference_m=old.normalization_reference_m,
        condition_rank=old.condition_rank,
    ).to(old.code)
    new.train(old.training)
    new.eye_mix = old.eye_mix
    for name in (
        "residual_transport_strength",
        "endpoint_transport_mix",
        "endpoint_innovation_mix",
        "curvature_transport_mix",
        "closed_exposure_mix",
    ):
        setattr(new, name, getattr(old, name))
    new.state_scale.copy_(old.state_scale * math.sqrt(2))
    new.duration.copy_(old.duration)
    new.evidence_step.copy_(old.evidence_step)
    W, R = old.code.split((old.d, old.m + old.k), -1)
    A = old.rec.weight
    O = W @ A.T + R
    Wn = W @ E.T
    if complement_fraction:
        generator = torch.Generator(device=W.device).manual_seed(seed)
        noise = torch.randn(Wn.shape, device=W.device, dtype=W.dtype, generator=generator)
        noise = noise - (noise @ E) @ E.T
        Wn = Wn + noise * (complement_fraction * W.norm() / noise.norm().clamp_min(1e-30))
    An = P @ A @ E.T / math.sqrt(2)
    On = O @ P.T
    new.rec.weight.copy_(An)
    new.rec.bias.copy_(P @ old.rec.bias)
    if old.condition_rank:
        # o' = P o and x' = sqrt(2) E x. Pull back the two factors,
        # then lift the product into the same replicated action space.
        new.condition_input.weight.copy_(old.condition_input.weight @ (P * Dinv).T)
        new.condition_state.weight.copy_(old.condition_state.weight @ E.T / math.sqrt(2))
        new.condition_out.weight.copy_(P @ old.condition_out.weight)
    new.code.copy_(torch.cat((Wn, On - Wn @ An.T), -1))
    S = old.sensor.weight
    Sn = E @ S
    V = S.T @ A.T + old.visual_residual
    new.sensor.weight.copy_(Sn)
    new.visual_residual.copy_(V @ P.T - Sn.T @ An.T)
    new.action_delta.copy_(P @ old.action_delta)
    oldscale = old.d**0.5 * W[:256].square().mean().sqrt().clamp_min(1e-6)
    newscale = new.d**0.5 * Wn[:256].square().mean().sqrt().clamp_min(1e-6)
    ratio = newscale / oldscale
    new.read_norm.weight.copy_(ratio * (E @ old.read_norm.weight))
    new.read_norm.bias.copy_(ratio * (E @ old.read_norm.bias))
    return new, E, P, Dinv, float(ratio)


def refine_effective_history(state, E, P, Dinv, ratio):
    """Transport block covectors through the linear embedding, retaining steps.

    For anisotropic blocks their historical scalar second moment cannot be
    exactly reconstructed. Retain a conservative bound under the declared
    block map (independent of new complementary learning); no claim of exact
    optimizer equivalence or full nonlinear parameter-coordinate transport.
    """
    target = copy.deepcopy(state)
    Q = P * Dinv
    for name, row in target["moments"].items():
        g = row["m"]
        Ee = E.to(g)
        Qe = Q.to(g)
        before = g.numel()
        bound = 1.0
        if name == "readout_W":
            v = g @ Ee.T
        elif name == "input_O":
            v = g @ Qe.T
        elif name == "rec.weight":
            v = math.sqrt(2) * (Qe @ g @ Ee.T)
            bound = 2.0
        elif name in ("rec.bias", "action_delta"):
            v = Qe @ g
        elif name in ("read_norm.weight", "read_norm.bias"):
            v = Ee @ g / ratio
            bound = 1 / ratio**2
        elif name == "condition_input.weight":
            v = g @ P.to(g).T
            bound = 2.0
        elif name == "condition_state.weight":
            v = math.sqrt(2) * g @ Ee.T
            bound = 2.0
        elif name == "condition_out.weight":
            v = Qe @ g
        elif name == "sensor.weight":
            v = Ee @ g
        elif name == "visual_residual":
            v = g @ Qe.T
        else:
            continue
        row["m"] = v
        row["v"] = row["v"] * (bound * before / v.numel())
    return target
