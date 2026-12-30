"""Counterfactual trajectories. Queries fork from the same unmodified state."""

import itertools
import random

from controlled_data import NAMES, OBJECTS, AXES, partition, SEED
from transfer_set import NEW

HIDDEN = partition(12, 0.33, SEED)
ALL_PAIRS = list(itertools.combinations(range(12), 2))
ROLES = ("before", "old_before", "write", "old_after", "final", "old_final", "recall")
CHECKPOINT = (0, 0, 1, 1, 2, 2, 2)
DOMAINS = ("location", "count")
PER_GROUP = 4


def assignments(rng, split):
    bank = NEW if split == "names" else rng.choice((NAMES, OBJECTS))
    pool = [p for p in ALL_PAIRS if (p in HIDDEN) == (split != "train")]
    i, j = rng.choice(pool)
    x, y = rng.choice([(x, y) for x, y in pool if len({x, y, i, j}) == 4])
    return [
        (bank[a], bank[b]) if rng.randrange(2) else (bank[b], bank[a]) for a, b in [(i, j), (x, y)]
    ]


def family(rng, domain, split):
    # Layout: rename x first operation x query. The last observation
    # is identical across the two counterfactuals for each assignment.
    bindings = assignments(rng, split)
    swap = rng.randrange(2)
    if domain == "count":
        start = rng.choice([2, 7]) if split == "range" else rng.randint(3, 6)
        other = rng.randrange(10)
        magnitude = 1 if split == "range" else rng.choice([1, 2])
        last = rng.choice([-1, 1])
        ops = [magnitude, -magnitude]
    else:
        axis = rng.choice(AXES)
        start, other, last = [rng.choice(axis) for _ in range(3)]
        ops = list(axis)
    rng.shuffle(ops)
    rows = []
    for a, b in bindings:
        for first in ops:
            if domain == "count":
                facts = [f"{a}有{start}个", f"{b}有{other}个"]

                def operation(n):
                    return a + ("加" if n > 0 else "减") + str(abs(n)) + "个。"

                updates = [operation(first), operation(last)]
                mid, final = start + first, start + first + last
                qa, qb = a + "有几个？", b + "有几个？"
            else:
                facts = [f"{a}在{start}", f"{b}在{other}"]
                updates = [f"把{a}移到{first}。", f"把{a}移到{last}。"]
                mid, final = first, last
                qa, qb = a + "在哪？", b + "在哪？"
            if swap:
                facts.reverse()
            obs = ["，".join(facts) + "。"] + updates
            queries = [qa, qb, qa, qb, qa, qb, "第一次后" + qa]
            answers = list(map(str, [start, other, mid, other, final, other, mid]))
            rows.append(dict(obs=obs, queries=queries, answers=answers))
    return rows


def sample(rng, domain, split, n):
    return [family(rng, domain, split) for _ in range(n)]


def pack(model, families, device):
    import torch

    # All strings in each training domain have fixed event lengths.
    obs, queries, answers = [], [], []
    for group in families:
        for r in group:
            obs.append([model.encode(s) for s in r["obs"]])
            for q, y in zip(r["queries"], r["answers"]):
                qids = model.encode(q)
                queries.append(qids + [0] * (10 - len(qids)))
                answers.append(model.encode(y) + [0])
    result = [torch.tensor([r[i] for r in obs], device=device) for i in range(3)]
    return result + [torch.tensor(queries, device=device), torch.tensor(answers, device=device)]
