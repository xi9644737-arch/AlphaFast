"""Paired evaluation. No labels, model updates, or semantic masks inside respond()."""

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import torch

from controlled_data import examples
from fit_condition import RUN, write_json
from legacy_runtime import PRIVATE, digest, load, read_json, respond

LANG = ("person", "object", "switch")
MATH = ("add", "subtract", "compare")
SYSTEMS = ("manifest20", "parent40", "candidate")


def challenge():
    # Manually written transfer probes outside the synthetic grammar.
    return {
        "natural": [
            ("a", "小林站在小文左侧。谁在右边？", "小文"),
            ("a", "小林站在小文右侧。谁在右边？", "小林"),
            ("b", "门原先开着。小雨把门关上了。现在门是开还是关？", "关"),
            ("b", "门原先关着。小雨把门打开了。现在门是开还是关？", "开"),
            ("c", "铅笔是阿乐的，钢笔是阿华的。阿乐把铅笔送给阿华。铅笔归谁？", "阿华"),
            ("c", "铅笔是阿乐的，钢笔是阿华的。阿华把钢笔送给阿乐。铅笔归谁？", "阿乐"),
            ("d", "茶杯在桌面上，水杯在桌子下面。哪个杯子在下面？", "水杯"),
            ("d", "水杯在桌面上，茶杯在桌子下面。哪个杯子在下面？", "茶杯"),
            ("e", "小明没有关灯，灯还亮着。小明的灯是开还是关？", "开"),
            ("e", "小明已经关灯，灯不亮了。小明的灯是开还是关？", "关"),
            ("f", "书包里只有钢笔。书包里有铅笔吗？", "没有"),
            ("f", "书包里只有铅笔。书包里有铅笔吗？", "有"),
        ],
        "word_problem": [
            ("a", "盒中有7枚硬币，又放进5枚，现在有几枚？只写数字。", "12"),
            ("a", "盒中有7枚硬币，取出5枚，现在有几枚？只写数字。", "2"),
            ("b", "我有12支笔，送人4支，还剩几支？", "8"),
            ("b", "我有12支笔，又买4支，共有几支？", "16"),
            ("c", "9和6的和是多少？", "15"),
            ("c", "9和6的差是多少？", "3"),
            ("d", "14比9多几？", "5"),
            ("d", "14比8多几？", "6"),
            ("e", "十加三等于几？请用阿拉伯数字回答。", "13"),
            ("e", "十减三等于几？请用阿拉伯数字回答。", "7"),
            ("f", "一本书3元，买4本要几元？", "12"),
            ("f", "一本书3元，买5本要几元？", "15"),
        ],
    }


def make_cases(ledger):
    train = examples("train")
    seen = {q for rows in train.values() for _, q, _ in rows}
    prior = set()
    if ledger:
        for name in ["user_language_training", "user_language_blind_inputs"]:
            prior.update(row["input"] for row in read_json(ledger / (name + ".json")))
        for path in ledger.glob("*.jsonl"):
            for line in path.read_text(encoding="utf-8-sig").splitlines():
                if line.strip():

                    def visit(x):
                        if isinstance(x, dict):
                            for v in x.values():
                                visit(v)
                        elif isinstance(x, list):
                            for v in x:
                                visit(v)
                        elif isinstance(x, str):
                            prior.add(x)

                    visit(json.loads(line))
    cases = []
    for split in ("wording", "pairs", "chain", "manual"):
        for task, rows in (challenge() if split == "manual" else examples(split)).items():
            units = {u for u, _, _ in train.get(task, [])}
            for unit, q, y in rows:
                if unit in units or q in seen:
                    raise ValueError("split overlap: " + q)
                seen.add(q)
                cases.append(dict(split=split, task=task, unit=unit, q=q, y=y, prior=q in prior))
    return cases


def hit(row, key):
    out = row[key]
    return int(out["stopped"] and out["answer"] == row["y"])


def location_axis(q):
    facts = q.split("。")[0].split("，")
    return tuple(sorted(fact.split("位于")[1] for fact in facts))


def contrasts(rows, domain):
    # Wording data: same entities and query with opposite facts, or same
    # operands with opposite operations/comparators. Require BOTH answers.
    groups = defaultdict(list)
    for r in rows:
        if r["split"] != "wording" or r["task"] not in domain:
            continue
        u, t, q = r["unit"], r["task"], r["q"]
        if t in LANG:
            key = (u, t, q[:2], q.split("请问")[1])
            if t != "switch":
                key += (location_axis(q),)
        elif t == "compare":
            key = (u, t, q.split("比")[0])
        else:
            key = (u, "arithmetic", q.replace("加", "减"))
        groups[key].append(r)
    return [(k[0], v) for k, v in groups.items() if len(v) == 2 and v[0]["y"] != v[1]["y"]]


def sign(wins, losses):
    n = wins + losses
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(wins, losses) + 1)) / 2**n)


def summary(cases):
    clean = [r for r in cases if not r["prior"]]
    totals = {}
    for split in ("wording", "pairs", "chain", "manual"):
        selection = [r for r in clean if r["split"] == split]
        for task in sorted({r["task"] for r in selection}) + ["language", "math"]:
            rows = [
                r
                for r in selection
                if r["task"] in {"language": LANG, "math": MATH}.get(task, (task,))
            ]
            if not rows:
                continue
            totals[split + "/" + task] = dict(
                n=len(rows),
                **{
                    s: dict(
                        correct=sum(hit(r, s) for r in rows),
                        stopped=sum(r[s]["stopped"] for r in rows),
                    )
                    for s in SYSTEMS
                }
            )
    primary = {}
    for name, domain in [("language", LANG), ("math", MATH)]:
        pairs = contrasts(clean, domain)
        scores = defaultdict(lambda: [0, 0, 0])
        for unit, pair in pairs:
            for j, s in enumerate(SYSTEMS):
                scores[unit][j] += int(all(hit(r, s) for r in pair))
        wins = sum(c > b for a, b, c in scores.values())
        losses = sum(c < b for a, b, c in scores.values())
        primary[name] = dict(
            n=len(pairs),
            both_correct=dict(zip(SYSTEMS, map(sum, zip(*scores.values())))),
            unit_counts=dict(scores),
            wins=wins,
            losses=losses,
            ties=len(scores) - wins - losses,
            p_two_sided=sign(wins, losses),
            bonferroni=min(1.0, 2 * sign(wins, losses)),
        )
    return dict(prior=sum(r["prior"] for r in cases), totals=totals, primary=primary)


def evaluate(root, ledger, out, device):
    torch.set_num_threads(1)
    cases = make_cases(ledger)
    if (
        digest(PRIVATE / "model.pt")
        != read_json(root / "plan.json")["parent"]["model_sha256"].lower()
    ):
        raise ValueError("parent changed since training")
    out.mkdir(exist_ok=False)
    write_json(
        out / "protocol.json",
        dict(
            script_sha256=digest(Path(__file__)),
            model_sha256=digest(root / "model.pt"),
            event_limit=40,
            device=device,
            question_count=len(cases),
            order=SYSTEMS,
        ),
    )
    for key, path, reference in zip(SYSTEMS, [PRIVATE, PRIVATE, root], [20, 40, None]):
        model, state = load(path, device, reference)
        start = time.perf_counter()
        for i in range(0, len(cases), 384):
            part = cases[i : i + 384]
            answers = respond(model, state, [r["q"] for r in part])
            for r, a in zip(part, answers):
                r[key] = a
        print(key, time.perf_counter() - start, flush=True)
        write_json(out / (key + ".json"), [dict(q=r["q"], **r[key]) for r in cases])
    result = summary(cases)
    write_json(out / "scores.json", result)
    with (out / "cases.jsonl").open("w", encoding="utf8") as file:
        for row in cases:
            print(json.dumps(row, ensure_ascii=False), file=file)
    for k, r in result["totals"].items():
        print(k, r["n"], *[r[s]["correct"] for s in SYSTEMS])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=RUN)
    parser.add_argument("--ledger", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    evaluate(args.root, args.ledger, args.out or args.root / "evaluation", args.device)
