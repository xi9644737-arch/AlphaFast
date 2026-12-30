"""Check counterfactual construction, causal forks, gradients and strict scoring."""

import random
import torch
from native_runtime import load
from relation_evaluation import cases, evaluate_group, stats
from relation_scenes import DOMAINS, CHECKPOINT, pack, sample
from relation_training import RUN, objective, SEED, GROUPS, STEPS


def check_group(g):
    assert g[0]["answers"] == g[2]["answers"] and g[1]["answers"] == g[3]["answers"]
    for a, b in [g[:2], g[2:]]:
        assert a["obs"][0] == b["obs"][0] and a["obs"][2] == b["obs"][2]
        assert a["obs"][1] != b["obs"][1] and a["answers"][2] != b["answers"][2]
        assert a["queries"] == b["queries"]
    for r in g:
        assert r["answers"][1] == r["answers"][3] == r["answers"][5]
        assert r["answers"][2] == r["answers"][6]


def check_data():
    rng = random.Random(SEED)
    seen = set()
    for domain in DOMAINS:
        train = sample(rng, domain, "train", STEPS // 2 * GROUPS)
        for group in train:
            check_group(group)
            for r in group:
                seen.add(r["obs"][0])
    checked = 0
    for name, groups in cases():
        for g in groups:
            check_group(g)
            for r in g:
                assert r["obs"][0] not in seen
                checked += 1
    print("training and evaluation initial facts disjoint", checked)


def check_objective():
    m, h = load(RUN)
    m.double()
    h = h.double()
    O = m.direction(torch.arange(m.vocab_size))
    for domain in DOMAINS:
        groups = sample(random.Random(28), domain, "train", 1)
        inputs = pack(m, groups, "cpu")
        assert inputs[-2].shape == (28, 10)
        loss, _ = objective(m, h, O, inputs, False)
        with torch.no_grad():
            scores = []
            for row in groups[0]:
                for i, q, y in zip(CHECKPOINT, row["queries"], row["answers"]):
                    text = "".join(row["obs"][: i + 1]) + q
                    finals = m(torch.tensor([m.encode(text)]), h, True)[1]
                    target = torch.tensor([m.encode(y) + [0]])
                    scores.append(-m.consequence(finals, target)[0] / target.size(1))
            reference = torch.stack(scores).mean()
        torch.testing.assert_close(loss, reference, rtol=0, atol=1e-10)
        print(domain, "separate native path vs shared forks", abs(float(loss.detach() - reference)))
        grouped, _ = objective(m, h, O, inputs, True)
        reference_group = reference + 0.125 * torch.log((2 * torch.stack(scores)).exp().mean())
        torch.testing.assert_close(grouped, reference_group, rtol=0, atol=1e-10)
        grad = torch.autograd.grad(grouped, m.rec.weight, retain_graph=True)[0]
        assert torch.isfinite(grad).all() and grad.norm() > 0
        print(domain, "grouped gradient norm", grad.norm().item())


def check_scores():
    for name, groups in cases():
        g = groups[0]
        results = [
            dict(predictions=[dict(answer=y, stopped=True) for r in g for y in r["answers"]])
        ]
        assert stats([g], results)["all28"] == [1, 1]
        for i, p in enumerate(results[0]["predictions"]):
            p["stopped"] = False
            assert not evaluate_group(g, results[0]).all()
            p["stopped"] = True
        print(name, "strict conjunction OK")


if __name__ == "__main__":
    torch.set_num_threads(1)
    check_data()
    check_objective()
    check_scores()
