"""Re-score visible answers and termination only, against matched archived trials."""

import argparse
import json
from collections import Counter
from pathlib import Path

from native_runtime import read_json, digest
from relation_training import PREVIOUS, OUT, RUN, write_json
from relation_evaluation import cases, stats, evaluate_group


def compare(root, previous):
    plan = read_json(root / "plan.json")
    archive = read_json(previous / "plan.json")
    for k in ("seed", "source_model", "steps", "groups", "roles", "domains", "selection"):
        if plan[k] != archive[k]:
            raise ValueError(f"cannot pair trials: {k}")
    for k in ("relation_scenes.py", "evidence_relation.py", "native_runtime.py"):
        if plan["sources"][k] != archive["sources"][k]:
            raise ValueError(f"changed source: {k}")
    arms = {"parent": previous, "control": previous, "structured": previous, "outcome": root}
    if (root / "evaluation_control").exists():
        arms["control"] = root
    scores = {}
    for key, folder in arms.items():
        report = read_json(folder / ("evaluation_" + key) / "scores.json")
        path = RUN if key == "parent" else folder / key
        if digest(path / "model.pt") != report["model_sha256"]:
            raise ValueError(f"{key} weights differ from evaluation")
        scores[key] = report
    result = {}
    for name, groups in cases():
        flags = {}
        row = {}
        for key, folder in arms.items():
            path = folder / ("evaluation_" + key) / (name + ".jsonl")
            records = [json.loads(s) for s in path.read_text(encoding="utf8").splitlines()]
            if [r["group"] for r in records] != groups:
                raise ValueError("episode mismatch")
            row[key] = stats(groups, records)
            if any(scores[key][name][k] != v for k, v in row[key].items()):
                raise ValueError("stored score mismatch")
            flags[key] = [
                bool(evaluate_group(g, r).all()) for g, r in zip(groups, records, strict=True)
            ]
        for key in ["control", "structured"]:
            row["outcome_vs_" + key] = dict(
                Counter(
                    "both" if a and b else "neither" if not (a or b) else "won" if a else "lost"
                    for a, b in zip(flags["outcome"], flags[key], strict=True)
                )
            )
        result[name] = row
        print(
            name, {k: v["all28"][0] for k, v in row.items() if k in arms}, row["outcome_vs_control"]
        )
    result["previous"] = {}
    result["admissible"] = {}
    reference = None
    for key, folder in arms.items():
        records = [
            json.loads(s)
            for s in (folder / ("evaluation_" + key) / "previous.jsonl")
            .read_text(encoding="utf8")
            .splitlines()
        ]
        old = [(r["q"], r["y"], r["candidate"]) for r in records]
        if reference is None:
            reference = old
        if old != reference:
            raise ValueError("historical probes mismatch")

        def correct(r, k):
            return r[k]["answer"] == r["y"] and r[k]["stopped"]

        lost = sum(correct(r, "candidate") and not correct(r, "now") for r in records)
        if lost != scores[key]["previous"]["all"]["lost"]:
            raise ValueError("history mismatch")
        result["previous"][key] = scores[key]["previous"]
        result["admissible"][key] = lost == 0 and all(
            result[n][key]["all28"] == [len(g), len(g)] for n, g in cases()
        )
        print(key, result["previous"][key]["all"], result["admissible"][key])
    write_json(root / "comparison.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=OUT)
    p.add_argument("--previous", type=Path, default=PREVIOUS)
    args = p.parse_args()
    compare(args.root, args.previous)
