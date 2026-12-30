"""Train identical native bodies on identical trajectories. Change only the objective."""

import argparse
import math
import random
import time
import shutil
from pathlib import Path

import torch
import torch.nn.functional as F

from native_runtime import PRIVATE, digest, load, read_json
from fit_condition import RUN, write_json
from relation_scenes import CHECKPOINT, DOMAINS, ROLES, pack, sample

PREVIOUS = PRIVATE / "relation_contract_01"
OUT = PRIVATE / "relation_results_01"
STEPS = 2400
GROUPS = 12
SEED = 312106


def outcome_loss(cost):
    # Four histories per family, seven queries on the actual shared states.
    # High-risk answers count even if the other six are already easy.
    worst = torch.logsumexp(2 * cost.flatten(1), 1).mean() / 2 - math.log(4 * len(ROLES)) / 2
    return cost.mean() + 0.25 * worst


def objective(m, h0, O, inputs, grouped):
    *events, q, y = inputs
    h = h0.expand(len(events[0]), -1)
    states = []
    for ids in events:
        for o in F.embedding(ids, O).unbind(1):
            h = m.advance(h, o)
        states.append(h)
    # Query and teacher branches never write back to the observed checkpoints.
    h = torch.stack([states[i] for i in CHECKPOINT], 1).flatten(0, 1)
    for k, o in zip(q.unbind(1), F.embedding(q, O).unbind(1)):
        h = torch.where((k != 0)[:, None], m.advance(h, o), h)
    trace = [h]
    for o in F.embedding(y[:, :-1], O).unbind(1):
        h = m.advance(h, o + m.action_delta)
        trace.append(h)
    scores = m.read(torch.stack(trace, 1))
    ce = F.cross_entropy(scores.flatten(0, 1), y.flatten(), reduction="none").view_as(y).mean(1)
    cost = ce.reshape(-1, 2, 2, len(ROLES))
    value = outcome_loss(cost) if grouped else cost.mean()
    return value, cost.detach().mean((0, 1, 2))


def graph_for(m, h, O, params, data, grouped):
    buffers = [t[0].clone() for t in data]

    def backward():
        for p in params:
            p.grad = None
        loss, means = objective(m, h, O, buffers, grouped)
        loss.backward()
        return torch.cat((loss.detach()[None], means))

    for _ in range(2):
        ref = backward()
    gs = [p.grad.clone() for p in params]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        metrics = backward()
    grads = [p.grad for p in params]

    def replay(i):
        for dst, src in zip(buffers, data):
            dst.copy_(src[i])
        graph.replay()
        for p, g in zip(params, grads):
            p.grad = g
        return metrics

    torch.testing.assert_close(replay(0), ref)
    for g, g0 in zip(grads, gs):
        torch.testing.assert_close(g, g0)
    return replay


def fit(root, data, grouped):
    start = time.perf_counter()
    m, h = load(RUN, "cuda")
    with torch.no_grad():
        O = torch.nn.Parameter(m.direction(torch.arange(m.vocab_size, device="cuda")))
        visual = m.sensor.weight.T @ m.rec.weight.T + m.visual_residual
    groups = [
        dict(params=[O, m.code], lr=0.022),
        dict(
            params=[
                m.rec.weight,
                m.rec.bias,
                m.duration,
                m.evidence_step,
                m.action_delta,
                *m.read_norm.parameters(),
            ],
            lr=0.004,
        ),
        dict(
            params=[
                *m.condition_input.parameters(),
                *m.condition_state.parameters(),
                *m.condition_out.parameters(),
            ],
            lr=0.008,
        ),
    ]
    params = [p for group in groups for p in group["params"]]
    opt = torch.optim.Adam(groups, betas=(0.9, 0.98), fused=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=0.00025)
    graphs = [graph_for(m, h, O, params, tensors, grouped) for tensors in data]
    history = []
    for i in range(STEPS):
        metric = graphs[i % 2](i // 2)
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        history.append(torch.cat([metric, norm[None]]))
        opt.step()
        scheduler.step()
        if (i + 1) % 200 == 0:
            chunk = torch.stack(history[-200:]).cpu().view(100, 2, -1)
            if not chunk.isfinite().all():
                raise FloatingPointError(i)
            print(
                root.name,
                i + 1,
                chunk[:, :, 1:-1].mean((0, 2)).tolist(),
                round(time.perf_counter() - start, 1),
                flush=True,
            )
    with torch.no_grad():
        m.code[:, m.d :].copy_(O - m.code[:, : m.d] @ m.rec.weight.T)
        m.visual_residual.copy_(visual - m.sensor.weight.T @ m.rec.weight.T)
    root.mkdir(exist_ok=False)
    for f in ("symbols.json", "context.json"):
        shutil.copyfile(RUN / f, root / f)
    torch.save(m.state_dict(), root / "model.pt")
    torch.save(
        dict(optimizer=opt.state_dict(), scheduler=scheduler.state_dict(), directions=O.detach()),
        root / "optimizer.pt",
    )
    cfg = read_json(RUN / "current.json")
    cfg.update(
        parent_model=cfg["model_sha256"],
        optimizer_steps=STEPS,
        grouped=grouped,
        model_sha256=digest(root / "model.pt"),
        optimizer_sha256=digest(root / "optimizer.pt"),
    )
    write_json(root / "current.json", cfg)
    write_json(
        root / "metrics.json",
        dict(
            seconds=time.perf_counter() - start,
            columns=["objective", *ROLES, "gradient_norm"],
            steps=torch.stack(history).cpu().tolist(),
        ),
    )
    load(root)


def main(out, control=False):
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    m, h = load(RUN)
    data = []
    for domain in DOMAINS:
        rows = sample(rng, domain, "train", STEPS // 2 * GROUPS)
        tensors = pack(m, rows, "cuda")
        data.append([x.view(STEPS // 2, -1, x.size(1)) for x in tensors])
    out.mkdir(exist_ok=False)
    write_json(
        out / "plan.json",
        dict(
            objective="mean CE + 0.25 smooth worst CE; only answer and STOP labels",
            include_control=control,
            seed=SEED,
            source_model=digest(RUN / "model.pt"),
            steps=STEPS,
            groups=GROUPS,
            roles=ROLES,
            selection="last step only",
            domains=DOMAINS,
            primary="all 28 stopped exact answers per family, held-out entity pairs; secondary fresh names and unseen initial counts",
            sources={
                s: digest(Path(__file__).with_name(s))
                for s in [
                    "relation_training.py",
                    "relation_scenes.py",
                    "evidence_relation.py",
                    "native_runtime.py",
                ]
            },
        ),
    )
    fit(out / "outcome", data, True)
    if control:
        fit(out / "control", data, False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--control", action="store_true", help="also refit the mean-only control")
    args = parser.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        main(args.out, args.control)
