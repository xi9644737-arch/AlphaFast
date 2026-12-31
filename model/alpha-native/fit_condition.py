"""One fixed-budget fit of the shared native action. CUDA graphs cache kernels only."""

import argparse
import json
import random
import shutil
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from controlled_data import SEED, examples
from legacy_runtime import PRIVATE, MIX, EvidenceRelationAlpha, load, read_json, digest
from shared_relation import migrate_promoted_symbols

RANK = 128
BATCH = 192
UPDATES = 2400
RUN = PRIVATE / "conditional_01"


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf8")


def upgrade(parent, data):
    chars = set("".join(q + y for rows in data.values() for _, q, y in rows))
    extra = sorted(c for c in chars if ord(c) > 127 and c not in parent.charids)
    model = EvidenceRelationAlpha(
        parent.symbols + tuple(extra), parent.rel_m, parent.normalization_reference_m, RANK
    )
    migrate_promoted_symbols(parent, model)
    for name in MIX:
        setattr(model, name, getattr(parent, name))
    return model


def batch(model, data, tasks, rng, count):
    blocks = [data[k] for k in tasks]

    def row():
        _, q, y = rng.choice(rng.choice(blocks))
        x, a = model.encode(q), model.encode(y)
        return x + a, len(x), a + [0]

    width = max(len(q) + len(y) for rows in blocks for _, q, y in rows)
    tokens, lengths, targets = [], [], []
    for _ in range(count * BATCH):
        x, n, y = row()
        if len(x) > width or len(y) > 4:
            raise ValueError("unexpected training encoding")
        tokens.append(x + [0] * (width - len(x)))
        lengths.append(n)
        targets.append(y + [-100] * (4 - len(y)))
    return [
        torch.tensor(t, device="cuda").view(count, BATCH, -1) for t in (tokens, lengths, targets)
    ]


def loss(model, state, directions, tokens, lengths, targets):
    # Pack each observed prefix directly against its generated suffix.
    pos = torch.arange(tokens.size(1), device=tokens.device)
    o = F.embedding(tokens, directions) + (pos >= lengths).unsqueeze(-1) * model.action_delta
    h = state.expand(len(tokens), -1)
    trace = []
    for event in o.unbind(1):
        h = model.advance(h, event)
        trace.append(h)
    idx = lengths - 1 + torch.arange(targets.size(1), device=tokens.device)
    hs = torch.stack(trace, 1).gather(
        1, idx.clamp_max(len(trace) - 1).unsqueeze(-1).expand(-1, -1, model.d)
    )
    scores = model.read(hs)
    risks = F.cross_entropy(scores.flatten(0, 1), targets.flatten(), reduction="none").view_as(
        targets
    )
    return (risks.sum(1) / (targets != -100).sum(1)).mean()


def capture(model, state, directions, dataset):
    static = [t[0].clone() for t in dataset]

    def backward():
        value = loss(model, state, directions, *static)
        value.backward()
        return value.detach()

    params = [*model.parameters(), directions]
    for _ in range(2):
        for p in params:
            p.grad = None
        ref = backward()
    reference_grads = [None if p.grad is None else p.grad.clone() for p in params]
    graph = torch.cuda.CUDAGraph()
    for p in params:
        p.grad = None
    with torch.cuda.graph(graph):
        scalar = backward()
    grads = [p.grad for p in params]

    def replay(i):
        for dst, src in zip(static, dataset):
            dst.copy_(src[i])
        graph.replay()
        for p, g in zip(params, grads):
            p.grad = g
        return scalar

    torch.testing.assert_close(replay(0), ref)
    for p, expected in zip(params, reference_grads):
        torch.testing.assert_close(p.grad, expected)
    return replay


def train(root, steps):
    if steps <= 0 or steps % 2:
        raise ValueError("need an even number of updates")
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    rng = random.Random(SEED)
    start = time.perf_counter()
    data = examples("train")
    parent, state = load(reference=40)
    model = upgrade(parent, data).cuda()
    state = state.cuda()
    cfg = read_json(PRIVATE / "current.json")
    if digest(PRIVATE / cfg["optimizer_file"]) != cfg["optimizer_sha256"].lower():
        raise ValueError("unexpected parent optimizer")
    root.mkdir(parents=True, exist_ok=False)
    write_json(root / "symbols.json", model.symbols)
    shutil.copyfile(PRIVATE / cfg["context_file"], root / "context.json")
    sources = [
        "controlled_data.py",
        "native_runtime.py",
        "evidence_relation.py",
        "alpha.py",
        "shared_relation.py",
        "fit_condition.py",
        "actual_decision.py",
    ]
    write_json(
        root / "plan.json",
        dict(
            seed=SEED,
            batch=BATCH,
            steps=steps,
            rank=RANK,
            reference=40,
            source={k: digest(Path(__file__).with_name(k)) for k in sources},
            parent=cfg,
            training_counts={k: len(v) for k, v in data.items()},
            torch=torch.__version__,
            gpu=torch.cuda.get_device_name(),
            objective="mean per-answer full vocabulary CE including stop",
            primary="wording; pair-level all contrasting answers correct and stopped; sign test by unordered pair per domain",
            secondary=["pairs", "chain"],
            selection="last step only",
        ),
    )
    with torch.no_grad():
        directions = torch.nn.Parameter(
            model.direction(torch.arange(model.vocab_size, device="cuda"))
        )
        visual = model.sensor.weight.T @ model.rec.weight.T + model.visual_residual
    groups = [
        dict(params=[directions, model.code], lr=0.033),
        dict(
            params=[
                model.rec.weight,
                model.rec.bias,
                model.action_delta,
                model.duration,
                model.evidence_step,
                *model.read_norm.parameters(),
            ],
            lr=0.005,
        ),
        dict(
            params=[
                *model.condition_input.parameters(),
                *model.condition_out.parameters(),
                *model.condition_state.parameters(),
            ],
            lr=0.012,
        ),
    ]
    opt = torch.optim.Adam(groups, betas=(0.9, 0.98), fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.0005)
    params = [p for group in groups for p in group["params"]]
    graphs = [
        capture(model, state, directions, batch(model, data, tasks, rng, steps // 2))
        for tasks in [("add", "subtract", "compare"), ("person", "object", "switch")]
    ]
    print("graphs ready", time.perf_counter() - start, flush=True)
    metrics = []
    for step in range(steps):
        value = graphs[step % 2](step // 2)
        grad = torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        schedule.step()
        metrics.append(torch.stack((value, grad)))
        if step % 50 == 49 or step + 1 == steps:
            m = torch.stack(metrics).cpu()
            if not torch.isfinite(m).all():
                raise FloatingPointError(step)
            print(
                step + 1,
                "loss math/zh",
                m[-50:, 0].view(-1, 2).mean(0).tolist(),
                "grad",
                round(float(m[-50:, 1].mean()), 3),
                "seconds",
                round(time.perf_counter() - start, 2),
                flush=True,
            )
    with torch.no_grad():
        W = model.code[:, : model.d]
        model.code[:, model.d :].copy_(directions - W @ model.rec.weight.T)
        model.visual_residual.copy_(visual - model.sensor.weight.T @ model.rec.weight.T)
    torch.save(model.state_dict(), root / "model.pt")
    torch.save(
        dict(
            optimizer=opt.state_dict(),
            directions=directions.detach(),
            scheduler=schedule.state_dict(),
            coordinate_system="conditional effective O, shared readout W",
        ),
        root / "optimizer.pt",
    )
    cfg.update(
        condition_rank=RANK,
        normalization_reference_m=40,
        optimizer_steps=steps,
        optimizer="Adam effective directions",
        parent_commit=cfg.pop("source_commit"),
    )
    for key in ("model", "optimizer", "symbols", "context"):
        cfg[key + "_sha256"] = digest(root / cfg[key + "_file"])
    write_json(root / "current.json", cfg)
    write_json(
        root / "training.json",
        dict(
            seconds=time.perf_counter() - start,
            peak_bytes=torch.cuda.max_memory_allocated(),
            loss_grad=torch.stack(metrics).cpu().tolist(),
        ),
    )
    load(root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=RUN)
    args = parser.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        train(args.out, UPDATES)
