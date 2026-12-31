"""Recompute the published scores from event IDs and replay historic examples locally."""

import argparse
import json
import random
from pathlib import Path
import torch

from evaluate_condition import SYSTEMS, make_cases, summary, hit
from legacy_runtime import PRIVATE, load, read_json, respond, digest
from fit_condition import RUN, write_json
from transfer_set import transfer, joint


def verify(root, ledger):
    torch.set_num_threads(1)
    folder = root / "evaluation"
    rows = [json.loads(x) for x in (folder / "cases.jsonl").read_text(encoding="utf8").splitlines()]
    extra = read_json(folder / "transfer.json")
    for r, expected in zip(rows, make_cases(ledger), strict=True):
        assert all(r[k] == v for k, v in expected.items())
    assert [(r["task"], r["unit"], r["q"], r["y"]) for r in extra] == list(transfer())
    assert read_json(folder / "scores.json") == summary(rows)
    assert read_json(folder / "joint.json") == joint(
        [r for r in rows if r["split"] == "wording" and not r["prior"]] + extra
    )
    assert digest(root / "model.pt") == read_json(folder / "protocol.json")["model_sha256"]
    replay = [
        json.loads(x)
        for x in (ledger / "continuous_verified_replay.jsonl")
        .read_text(encoding="utf8")
        .splitlines()
    ]
    lessons = read_json(ledger / "user_language_observed_teaching.json")
    history = [
        dict(q=r["input"], y=r.get("correct", r.get("answer")))
        for r in read_json(ledger / "user_language_training.json")
        + read_json(ledger / "user_language_external_verifier.json")
    ]
    samples = random.Random(17).sample(rows + extra, 128)
    checks = {}
    for key, path, ref in zip(SYSTEMS, [PRIVATE, PRIVATE, root], [20, 40, None]):
        cfg = read_json(path / "current.json")
        assert digest(path / cfg["optimizer_file"]) == cfg["optimizer_sha256"].lower()
        model, state = load(path, reference=ref)
        for r in rows + extra:
            a = r[key]
            assert model.decode_bytes(a["ids"]).decode("utf8", "replace") == a["answer"]
            assert len(a["ids"]) < 40 if a["stopped"] else len(a["ids"]) == 40
        for r, a in zip(history, respond(model, state, [r["q"] for r in history])):
            r[key] = a
        for r in replay:
            r[key] = respond(model, torch.tensor(r["start"]), [r["question"]])[0]
        probe = respond(model, state, [r["q"] for r in samples])
        checks[key] = dict(
            replay_cpu_matches=sum(a == r[key] for r, a in zip(samples, probe)),
            last_batch=sum(history[i][key] == lessons[i]["after"] for i in range(28, 32)),
            teaching=sum(hit(r, key) for r in history[:32]),
            historical14=sum(hit(r, key) for r in history[32:]),
            historical58=sum(r[key]["stopped"] and r[key]["answer"] == r["truth"] for r in replay),
        )
    print(checks)
    write_json(
        root / "audit.json",
        dict(
            checks=checks,
            sample_size=len(samples),
            historic=history,
            replay=[{k: v for k, v in r.items() if k != "start"} for r in replay],
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=RUN)
    args = parser.parse_args()
    verify(args.root, args.ledger)
