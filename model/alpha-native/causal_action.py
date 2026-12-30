"""Causal coordinate proposal and native finite action, following derivation 20.
No target lookup or second persistent state: the learned action acts on X.
"""

import itertools, math, torch
import torch.nn as nn
from evidence_relation import EvidenceRelationAlpha
from alpha import endpoint_boost_coordinate, rational_open_flow, local_reorganize


def causal_coordinate(Z, K, Y):
    """Eq.23 for a complete verified numerical observation block."""
    # Threshold the residual subspace against the original K. Relative
    # thresholds on the residual alone turn roundoff into a fictitious action.
    U, singular, Vh = torch.linalg.svd(Z, full_matrices=False)
    eps = torch.finfo(Z.dtype).eps
    keep = singular > eps * max(Z.shape) * singular.amax()
    basis = U[:, keep]
    E = Y - basis @ (basis.T @ Y)
    M = K - basis @ (basis.T @ K)
    Q, sigma, R = torch.linalg.svd(M, full_matrices=False)
    cutoff = 8 * eps * max(*Z.shape, *K.shape) * torch.linalg.vector_norm(K)
    active = sigma > cutoff
    if active.any():
        projected = Q[:, active].T @ E
        left, strength, right = torch.linalg.svd(projected, full_matrices=False)
        v = right[0]
        u = R[active].T @ (left[:, 0] * strength[0] / sigma[active])
        gain = strength[0].square()
    else:
        u = K.new_zeros(K.shape[1])
        v = Y.new_zeros(Y.shape[1])
        v[0] = 1
        gain = Y.new_zeros(())
    remainder = Y - (K @ u)[:, None] * v
    C = Vh[keep].T @ ((basis.T @ remainder) / singular[keep, None])
    return C, u, v, gain


def recurrence_features(seq, alphabet, rho):
    x = [0] * len(alphabet)
    index = {a: i for i, a in enumerate(alphabet)}
    for a in seq:
        x = [rho * v for v in x]
        x[index[a]] += 1
    return x


def minimal_sign_coordinate(examples, max_coefficient=3, rhos=(0, 1, -1)):
    """Eq.26 restricted to discrete low-description affine candidates.

    Each example is (actual event history, verified binary decision sign).
    Search no target-specific action program. Ties retain all shortest
    feasible candidates; finite search is a hypothesis family.
    """
    alphabet = sorted({a for seq, _ in examples for a in seq})
    n = len(alphabet)
    if n > 8:
        raise ValueError("use a structured factorization for larger alphabet")
    candidates = []
    best = None
    for rho in rhos:
        f = [recurrence_features(seq, alphabet, rho) + [1] for seq, _ in examples]
        for c in itertools.product(range(-max_coefficient, max_coefficient + 1), repeat=n + 1):
            cost = sum(map(abs, c)) + int(rho != 0)
            if best is not None and cost > best:
                continue
            if all(y * sum(a * b for a, b in zip(x, c)) > 0 for x, (_, y) in zip(f, examples)):
                if best is None or cost < best:
                    best = cost
                    candidates = []
                candidates.append(
                    dict(rho=rho, weights=dict(zip(alphabet, c[:-1])), bias=c[-1], cost=cost)
                )
    return candidates


class CausalActionAlpha(EvidenceRelationAlpha):
    """Native invariant subfamily Eq.33-37. z is decoded only from h."""

    def __init__(self, symbols, coordinates, rel_m=20, delta=0.002):
        super().__init__(symbols, rel_m=rel_m)
        if coordinates + 2 > self.rel_m:
            raise ValueError("insufficient native rows")
        self.coordinates = coordinates
        self.delta = delta
        basis = (
            torch.eye(self.rel_m, dtype=torch.float64)[:, : coordinates + 1]
            - torch.ones(self.rel_m, coordinates + 1, dtype=torch.float64) / self.rel_m
        )
        u, n = torch.linalg.qr(basis, mode="reduced")[0].split((coordinates, 1), -1)
        self.register_buffer("coordinate_basis", u)
        self.register_buffer("norm_axis", n[:, 0])
        b = torch.zeros(self.k)
        b[0] = 1
        self.register_buffer("column_axis", b)
        self.register_buffer("actions", torch.eye(coordinates).repeat(2, self.vocab_size, 1, 1))
        k = 0.8
        for _ in range(8):
            k = 0.5 * k * (3 - k * k)
        self.kappa = k
        self.double()

    def state(self, z):
        x = (
            self.delta * (z @ self.coordinate_basis.T)
            + torch.sqrt(0.25 - self.delta**2 * z.square().sum(-1, keepdim=True)) * self.norm_axis
        )
        return (
            (x[:, :, None] * self.column_axis)
            .unsqueeze(1)
            .expand(-1, 2, -1, -1)
            .reshape(len(z), -1)
        )

    def coords(self, h):
        X = h.reshape(-1, 2, self.rel_m, self.k)
        return (X[:, 0] @ self.column_axis) @ self.coordinate_basis / self.delta

    def initial(self, batch=1):
        z = self.code.new_zeros(batch, self.coordinates)
        z[:, 0] = 1
        return self.state(z)

    def direction(self, x, generated=False):
        return self.actions[int(generated), x]

    def advance(self, h, o, e=None):
        z = self.coords(h)
        zn = (z[:, None] @ o).squeeze(1)
        if bool((self.delta**2 * zn.square().sum(-1) >= 0.25).any()):
            raise ValueError("coordinate norm exits exact native domain")
        X = h.reshape(-1, 2, self.rel_m, self.k)
        target = self.state(zn).reshape_as(X) @ self.column_axis / self.kappa
        current = X @ self.column_axis
        d = endpoint_boost_coordinate(current, target)
        b = self.column_axis.expand(len(h), 2, -1)
        return local_reorganize(rational_open_flow(X, d, b)).flatten(1)

    def forward(self, x, h=None, details=False):
        h = self.initial(len(x)) if h is None else h
        trace = []
        for j in range(x.shape[1]):
            h = self.advance(h, self.direction(x[:, j]))
            trace.append(h)
        s = torch.stack(trace, 1)
        z = self.read(s)
        return (z, h, s) if details else z

    def generated(self, x, h):
        trace = []
        for j in range(x.shape[1]):
            h = self.advance(h, self.direction(x[:, j], True))
            trace.append(h)
        s = torch.stack(trace, 1)
        return self.read(s), h, s

    @torch.no_grad()
    def set_linear_readout(self, R):
        # R is the learned linear action score on z, not a semantic output gate.
        w0 = (R.T @ self.coordinate_basis.T)[:, :, None] * self.column_axis / self.delta
        W = torch.cat((w0.flatten(1), torch.zeros_like(w0.flatten(1))), -1)
        self.code.zero_()
        self.code[:, : self.d].copy_(W)
        scale = self.d**0.5 * W[:256].square().mean().sqrt().clamp_min(1e-6)
        var = 0.5 * self.state_scale.square() / self.d
        self.read_norm.weight.fill_(
            float(scale * (var + self.read_norm.eps).sqrt() / self.state_scale)
        )
        self.read_norm.bias.zero_()
