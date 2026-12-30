"""Controlled Chinese observations. Ground truth is never used by the decoder."""

import itertools
import random
from collections import defaultdict

SEED = 20261231
NAMES = "小明 小林 小雨 小文 小青 小红 阿东 阿南 阿华 阿宁 阿乐 阿平".split()
OBJECTS = "红球 蓝球 黑球 白球 皮球 气球 皮包 书包 铅笔 钢笔 水杯 茶杯".split()
AXES = [("左边", "右边"), ("上面", "下面"), ("前面", "后面")]


# Hold out unordered pairs, including their reversals across wordings.
def partition(n, fraction, seed):
    pairs = list(itertools.combinations(range(n), 2))
    random.Random(seed).shuffle(pairs)
    return set(pairs[: int(len(pairs) * fraction)])


def examples(split):
    """train, pairs (new bindings), wording (new bindings and phrasing), or chain."""
    if split not in ("train", "pairs", "wording", "chain"):
        raise ValueError(split)
    train, novel = split == "train", split == "wording"
    rows = defaultdict(list)

    def add(task, unit, q, y):
        rows[task].append((unit, q, str(y)))

    hidden = partition(12, 0.33, SEED)
    for i, j in itertools.permutations(range(12), 2):
        if (tuple(sorted((i, j))) in hidden) == train:
            continue
        unit = f"{min(i,j)}-{max(i,j)}"
        for words, task in [(NAMES, "person"), (OBJECTS, "object")]:
            a, b = words[i], words[j]
            for axis in AXES:
                for x, y in (axis, axis[::-1]):
                    for k, t in enumerate((a, b)):
                        answer = (x, y)[k]
                        if split == "chain":
                            for final in axis:
                                add(
                                    task,
                                    unit,
                                    f"{a}在{x}，{b}在{y}。把{a}移到{y}，再把{b}移到{final}。{t}在哪？",
                                    final if k else y,
                                )
                        elif novel:
                            add(task, unit, f"{a}位于{x}，{b}位于{y}。请问{t}在哪？", answer)
                        else:
                            add(task, unit, f"{a}在{x}，{b}在{y}。{t}在哪？", answer)
                            add(task, unit, f"{a}位于{x}，{b}位于{y}。{t}在哪里？", answer)
                            add(task, unit, f"{a}在{x}，{b}在{y}。请问{t}在哪？", answer)
                            # Both initial locations vary independently of the new location.
                            for z in axis:
                                for w in axis:
                                    add(
                                        task,
                                        unit,
                                        f"{a}在{x}，{b}在{z}。把{a}移到{w}。{t}在哪？",
                                        z if k else w,
                                    )
        a, b = NAMES[i], NAMES[j]
        for x, y in [("开", "关"), ("关", "开")]:
            for k, t in enumerate((a, b)):
                answer = (x, y)[k]
                if split == "chain":
                    add(
                        "switch",
                        unit,
                        f"{a}的灯{x}着，{b}的灯{y}着。{a}{y}灯后又{x}灯。{t}的灯是开还是关？",
                        answer,
                    )
                elif novel:
                    add(
                        "switch",
                        unit,
                        f"{a}的灯是{x}的，{b}的灯是{y}的。请问{t}的灯是开还是关？",
                        answer,
                    )
                else:
                    add(
                        "switch",
                        unit,
                        f"{a}的灯{x}着，{b}的灯{y}着。请问{t}的灯是开还是关？",
                        answer,
                    )
                    add(
                        "switch",
                        unit,
                        f"{a}的灯是{x}的，{b}的灯是{y}的。{t}的灯是开还是关？",
                        answer,
                    )
                    for z in ("开", "关"):
                        add(
                            "switch",
                            unit,
                            f"{a}的灯{x}着，{b}的灯{z}着。{a}{y}灯。{t}的灯是开还是关？",
                            z if k else y,
                        )

    hidden = partition(20, 0.22, SEED + 1)
    for i, j in itertools.permutations(range(20), 2):
        if (tuple(sorted((i, j))) in hidden) == train:
            continue
        unit = f"{min(i,j)}-{max(i,j)}"
        if split == "chain":
            for k in (1, 3):
                if i + j >= k:
                    add("add", unit, f"{i}+{j}-{k}=?", i + j - k)
                if i > j:
                    add("subtract", unit, f"{i}-{j}+{k}=?", i - j + k)
            continue
        for task, op, name, ans in [("add", "+", "加", i + j), ("subtract", "-", "减", i - j)]:
            if ans < 0:
                continue
            if novel:
                add(task, unit, f"请算{i}{name}{j}等于几？", ans)
            else:
                for q in [
                    f"{i}{op}{j}=?",
                    f"{i}{name}{j}等于几？",
                    f"请算{i}{op}{j}。",
                    f"{i}{name}{j}是多少？",
                ]:
                    add(task, unit, q, ans)
        for name, ans in [("大", i > j), ("小", i < j)]:
            for q in (
                [f"请问{i}比{j}{name}吗？"]
                if novel
                else [f"{i}比{j}{name}吗？", f"请问{i}比{j}更{name}吗？"]
            ):
                add("compare", unit, q, "是" if ans else "不是")
    for task, block in rows.items():
        rows[task] = list(dict.fromkeys(block))
    return dict(rows)
