"""Algebra, packed training gradients, and independent held-out cases."""

import torch
from causal_action import causal_coordinate
from evidence_relation import EvidenceRelationAlpha
from fit_condition import loss
from relation_refinement import refine_relation_rows
from shared_relation import migrate_promoted_symbols
from evaluate_condition import make_cases, contrasts, LANG, MATH


def redundant_action():
    for dtype in (torch.float64, torch.float32):
        Z = torch.randn(15, 3, dtype=dtype)
        K = Z @ torch.randn(3, 5, dtype=dtype)
        Y = torch.randn(15, 4, dtype=dtype)
        C, u, v, gain = causal_coordinate(Z, K, Y)
        assert gain.item() == 0 and not u.any()
        torch.testing.assert_close(Z @ C, Z @ torch.linalg.pinv(Z) @ Y)
        # One independent, exactly explanatory column plus redundant columns.
        k = torch.randn(15, 1, dtype=dtype)
        Y = Z @ C + k @ Y[:1]
        K = torch.cat((K, k), dim=1)
        C, u, v, gain = causal_coordinate(Z, K, Y)
        assert gain.item() > 0
        torch.testing.assert_close(Z @ C + (K @ u)[:, None] * v, Y, atol=2e-5, rtol=2e-5)


def migration():
    parent = EvidenceRelationAlpha(["红"]).double()
    model = EvidenceRelationAlpha(["红", "球"], condition_rank=5).double()
    with torch.no_grad():
        parent.code.normal_(std=0.05)
        migrate_promoted_symbols(parent, model)
    for m in (parent, model):
        m.endpoint_transport_mix = m.endpoint_innovation_mix = 1.0
        m.residual_transport_strength = 0.5
    h = torch.randn(2, parent.d, dtype=torch.float64) * 0.015
    ids = torch.tensor([[65, 66, 256], [66, 256, 67]])
    z, s, _ = parent(ids, h, True)
    z1, s1, _ = model(ids, h, True)
    torch.testing.assert_close(s, s1)
    torch.testing.assert_close(z, z1[:, :, : parent.vocab_size])
    g = torch.autograd.grad(s1.square().sum(), model.condition_out.weight)[0]
    assert g.norm() > 0
    with torch.no_grad():
        model.condition_out.weight.normal_(std=0.1)
    # Differentiate the entire open and closed action for a random joint perturbation.
    o = model.direction(ids[:, 0]).detach()
    dh, do = torch.randn_like(h) * 0.01, torch.randn_like(o) * 0.1
    _, jvp = torch.autograd.functional.jvp(model.advance, (h, o), (dh, do))
    eps = 1e-5
    fd = (model.advance(h + eps * dh, o + eps * do) - model.advance(h - eps * dh, o - eps * do)) / (
        2 * eps
    )
    torch.testing.assert_close(jvp, fd, atol=1e-9, rtol=1e-7)
    new, E, P, _, _ = refine_relation_rows(model)
    z, s, _ = model(ids, h, True)
    zz, ss, _ = new(ids, h @ E.T, True)
    torch.testing.assert_close(s @ E.T, ss, atol=1e-10, rtol=0)
    torch.testing.assert_close(z, zz, atol=1e-9, rtol=0)
    print(
        "JVP error",
        float((jvp - fd).detach().abs().max()),
        "lift error",
        float((z - zz).detach().abs().max()),
    )
    return model, h[:1]


def packing(model, state):
    batch = torch.tensor([[65, 66, 67, 68, 0], [67, 66, 65, 257, 256]])
    sizes = torch.tensor([[2], [3]])
    targets = torch.tensor([[67, 68, 0, -100], [257, 256, 0, -100]])
    directions = model.direction(torch.arange(model.vocab_size))
    packed = loss(model, state, directions, batch, sizes, targets)
    scalar = []
    for x, n, y in zip(batch, sizes, targets):
        h = model(x[: int(n)][None], state, True)[1]
        target = y[y != -100][None]
        scalar.append(-model.consequence(h, target)[0] / target.size(1))
    ref = torch.stack(scalar).mean()
    pars = (model.rec.weight, model.code, model.condition_out.weight, model.action_delta)
    g1 = torch.autograd.grad(packed, pars)
    g2 = torch.autograd.grad(ref, pars)
    torch.testing.assert_close(packed, ref, atol=1e-11, rtol=0)
    for a, b in zip(g1, g2):
        torch.testing.assert_close(a, b, atol=1e-10, rtol=0)
    print("packed gradient error", max(float((a - b).abs().max()) for a, b in zip(g1, g2)))


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.manual_seed(9)
    redundant_action()
    packing(*migration())
    cases = make_cases(None)
    assert (len(cases), len(contrasts(cases, LANG)), len(contrasts(cases, MATH))) == (
        12463,
        588,
        115,
    )
