"""Frozen-model diagnostic. Exhaust each finite set, including both orders."""

import itertools
import json
import argparse
from collections import defaultdict
from pathlib import Path
import torch
from controlled_data import AXES, NAMES, OBJECTS
from evaluate_condition import (
    location_axis,
    RUN,
    PRIVATE,
    SYSTEMS,
    load,
    respond,
    hit,
    read_json,
    digest,
    write_json,
)

NEW = ["小" + c for c in "松竹兰梅雪舟石河云帆光山"]


def transfer():
    for a, b in itertools.permutations(NEW, 2):
        for x, y in AXES:
            group = f"{a}-{b}-{x}"
            for s, t in ((x, y), (y, x)):
                for person, ans in [(a, s), (b, t)]:
                    yield "fresh_names", group, f"{a}位于{s}，{b}位于{t}。请问{person}在哪？", ans
    for i, j in itertools.combinations(range(20, 40), 2):
        u = f"{i}-{j}"
        for a, b in [(i, j), (j, i)]:
            for word, ok in [("大", a > b), ("小", a < b)]:
                yield "higher_compare", u, f"请问{a}比{b}{word}吗？", "是" if ok else "不是"
        yield "higher_arithmetic", u, f"请算{j}加{i}等于几？", str(i + j)
        yield "higher_arithmetic", u, f"请算{j}减{i}等于几？", str(j - i)


def joint(cases):
    groups = defaultdict(list)
    for r in cases:
        task, q, y = r["task"], r["q"], r["y"]
        if r["split"] == "wording":
            if task in ("object", "person"):
                u = (q[:2], q.split("，")[1][:2], location_axis(q))
            elif task == "switch":
                u = (q[:2], q.split("，")[1][:2])
            elif task == "compare":
                u = r["unit"]
            elif task in ("add", "subtract"):
                a, b = map(int, r["unit"].split("-"))
                if a == 0 or (task == "add" and not q.startswith(f"请算{b}加")):
                    continue
                task, u = "arithmetic", r["unit"]
            else:
                continue
        else:
            u = r["unit"]
        groups[task, u].append(r)
    totals = {}
    for t, u in groups:
        block = groups[t, u]
        assert (
            len(block) == (2 if t.endswith("arithmetic") else 4)
            and len(set(r["y"] for r in block)) == 2
        )
        entry = totals.setdefault(t, dict(groups=0, questions=0, **{s: [0, 0] for s in SYSTEMS}))
        entry["groups"] += 1
        entry["questions"] += len(block)
        for s in SYSTEMS:
            flags = [hit(r, s) for r in block]
            entry[s][0] += int(all(flags))
            entry[s][1] += sum(flags)
    return totals


def main(root, device):
    torch.set_num_threads(1)
    old = [
        json.loads(line)
        for line in (root / "evaluation/cases.jsonl").read_text(encoding="utf8").splitlines()
    ]
    assert not set(NEW).intersection(NAMES + OBJECTS)
    assert digest(root / "model.pt") == read_json(root / "evaluation/protocol.json")["model_sha256"]
    rows = [dict(split="transfer", task=t, unit=u, q=q, y=y) for t, u, q, y in transfer()]
    assert len({r["q"] for r in old + rows}) == len(old) + len(rows)
    for key, path, reference in zip(SYSTEMS, [PRIVATE, PRIVATE, root], [20, 40, None]):
        model, state = load(path, device, reference)
        for i in range(0, len(rows), 384):
            block = rows[i : i + 384]
            for r, a in zip(block, respond(model, state, [r["q"] for r in block])):
                r[key] = a
    write_json(root / "evaluation/transfer.json", rows)
    result = joint([r for r in old if r["split"] == "wording" and not r["prior"]] + rows)
    write_json(root / "evaluation/joint.json", result)
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=RUN)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    main(args.root, args.device)
