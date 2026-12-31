"""Blind decoding and all-or-nothing checks on new relational episodes."""

import argparse
import json
import random
import time
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence
from legacy_runtime import digest, load, respond, read_json
from relation_training import OUT, RUN, write_json
from relation_scenes import CHECKPOINT, DOMAINS, ROLES, family

TEST_SEED = 700235
N = 128
SPLITS = [(d, s) for d in DOMAINS for s in ("pairs", "names")] + [("count", "range")]
BATCH = 32


def cases():
    rng = random.Random(TEST_SEED)
    for domain, split in SPLITS:
        keys = set()
        groups = []
        while len(groups) < N:
            g = family(rng, domain, split)
            key = tuple(sorted(tuple(r["obs"]) for r in g))
            if key in keys:
                continue
            keys.add(key)
            groups.append(g)
        yield domain + "_" + split, groups


def run_observation(m, h, events):
    seq = [torch.tensor(m.encode(x), dtype=torch.long) for x in events]
    ids = pad_sequence(seq, batch_first=True).to(h.device)
    lengths = torch.tensor([len(x) for x in seq], device=h.device)
    return m.advance_directions(m.direction(ids), lengths, h, read=False)[1]


@torch.inference_mode()
def generate(m, h0, groups):
    rows = [r for group in groups for r in group]
    h = h0.expand(len(rows), -1)
    states = []
    for step in range(3):
        h = run_observation(m, h, [r["obs"][step] for r in rows])
        states.append(h)
    forks = torch.stack([states[i] for i in CHECKPOINT], 1).flatten(0, 1)
    questions = [q for r in rows for q in r["queries"]]
    predictions = respond(m, forks, questions)
    results = []
    for i, group in enumerate(groups):
        width = 4 * len(ROLES)
        results.append(dict(predictions=predictions[i * width : (i + 1) * width]))
    return results


def evaluate_group(group, result):
    refs = [y for r in group for y in r["answers"]]
    actual = result["predictions"]
    ok = torch.tensor(
        [p["stopped"] and p["answer"] == y for p, y in zip(actual, refs, strict=True)]
    ).reshape(2, 2, len(ROLES))
    return ok


def stats(groups, records):
    x = torch.stack([evaluate_group(g, r) for g, r in zip(groups, records, strict=True)])
    before, old, write, after, final, old_final, recall = x.unbind(-1)
    retained = old & after & old_final
    changed = torch.tensor(
        [
            [
                [g[i * 2 + j]["answers"][0] != g[i * 2 + j]["answers"][2] for j in range(2)]
                for i in range(2)
            ]
            for g in groups
        ]
    )
    distinct = torch.tensor(
        [
            [
                [g[i * 2 + j]["answers"][2] != g[i * 2 + j]["answers"][4] for j in range(2)]
                for i in range(2)
            ]
            for g in groups
        ]
    )

    def score(t):
        return [int(t.sum()), t.numel()]

    return dict(
        exact=score(x),
        roles={r: score(t) for r, t in zip(ROLES, x.unbind(-1))},
        changed_write=score(write[changed]),
        paired_write=score(write.all(2)),
        old_both_after_given_before=score(retained[old]),
        old_all=score(retained),
        lost_old=int((old & ~retained).sum()),
        renamed_same_operation=score((write & final).all(1)),
        intermediate_and_final=score(write & recall & final),
        distinct_recall=score(recall[distinct]),
        two_first_ops=score((write & recall & final).all(2)),
        all28=score(x.flatten(1).all(1)),
    )


def write_rows(path, rows):
    with path.open("w", encoding="utf8") as f:
        for r in rows:
            print(json.dumps(r, ensure_ascii=False), file=f)


def old_abilities(m, h0):
    rows = [
        json.loads(line)
        for line in (RUN / "evaluation/cases.jsonl").read_text(encoding="utf8").splitlines()
    ]
    rows = [r for r in rows if r["split"] == "wording"]
    for k in range(0, len(rows), 512):
        part = rows[k : k + 512]
        for r, p in zip(part, respond(m, h0, [x["q"] for x in part])):
            r["now"] = p

    def correct(r, key):
        return r[key]["stopped"] and r[key]["answer"] == r["y"]

    def tally(block):
        return dict(
            n=len(block),
            prior=sum(correct(r, "candidate") for r in block),
            now=sum(correct(r, "now") for r in block),
            retained=sum(correct(r, "candidate") and correct(r, "now") for r in block),
            lost=sum(correct(r, "candidate") and not correct(r, "now") for r in block),
        )

    return rows, {
        task: tally([r for r in rows if task == "all" or r["task"] == task])
        for task in ["all", "object", "person", "switch", "add", "subtract", "compare"]
    }


def evaluate(root, mode, device):
    torch.set_num_threads(1)
    start = time.perf_counter()
    modelroot = RUN if mode == "parent" else root / mode
    plan = read_json(root / "plan.json")
    assert digest(RUN / "model.pt") == plan["source_model"]
    m, h0 = load(modelroot, device)
    out = root / ("evaluation_" + mode)
    out.mkdir(exist_ok=False)
    report = {}
    for name, groups in cases():
        records = []
        for i in range(0, len(groups), BATCH):
            result = generate(m, h0, groups[i : i + BATCH])
            records.extend(result)
        report[name] = stats(groups, records)
        write_rows(out / (name + ".jsonl"), [dict(group=g, **r) for g, r in zip(groups, records)])
        print(mode, name, report[name]["all28"], report[name]["exact"], flush=True)
    old, report["previous"] = old_abilities(m, h0)
    write_rows(out / "previous.jsonl", old)
    report["admissible"] = (
        all(report[s]["all28"] == [N, N] for s, _ in cases())
        and report["previous"]["all"]["lost"] == 0
    )
    report.update(
        model_sha256=digest(modelroot / "model.pt"),
        test_seed=TEST_SEED,
        seconds=time.perf_counter() - start,
    )
    write_json(out / "scores.json", report)
    print(mode, report["previous"]["all"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["parent", "outcome", "control"])
    parser.add_argument("--root", type=Path, default=OUT)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    evaluate(args.root, args.mode, args.device)
