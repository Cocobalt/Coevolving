"""Recompute the released panel, shared questions and first-batch diagnostics without a model."""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from statistics import fmean

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


def rows(name, folder=DATA):
    with (folder / (name + ".csv")).open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def key(r):
    return r["dataset"], int(r["test_idx"])


def paired(current, reference):
    # Questions are the resampling units. This does not measure service-stream variance.
    v = np.array([float(a) - float(b) for a, b in zip(current, reference, strict=True)])
    rng = np.random.default_rng(42)
    dist = np.concatenate([rng.choice(v, (500, len(v))).mean(axis=1) for _ in range(20)])
    ci = np.quantile(dist, [.025, .975])
    return f"{v.mean():+.5f} [{ci[0]:+.5f},{ci[1]:+.5f}] {sum(v>0)}/{sum(v==0)}/{sum(v<0)}"


def mean(rr):
    return fmean(float(r["score"]) for r in rr)


def count(rr, field):
    return sum(int(r[field] or 0) for r in rr)


def compare(rr, a, b):
    return paired([q[a]["score"] for q in rr], [q[b]["score"] for q in rr])


def show_panel():
    panel = defaultdict(dict)
    ordered = rows("panel")
    for r in ordered:
        index, step = key(r), int(r["step"])
        assert step not in panel[index]
        panel[index][step] = r
    assert len(panel) == 819 and all(set(q) == set(range(11)) for q in panel.values())
    for q in panel.values():
        assert len({(r["answer_id"], r["score"]) for r in q.values()}) == len({r["answer_id"] for r in q.values()})
    offline = ROOT.parent / "memorybench_base_20261214"
    scores = {key(r): r for r in rows("paired_scores", offline)}
    flags = {key(r): r for r in rows("read_flags", offline)}
    common = {k for k, q in panel.items() if q[0]["offline_group"]}
    assert len(common) == 443 and common == set(scores) == set(flags)
    print("round mean nonempty read task indirect")
    for s in range(11):
        rr = [q[s] for q in panel.values()]
        print(s, f"{mean(rr):.6f}", *[count(rr, k) for k in ("delivered", "read", "task", "indirect")])
    print("group n means(0/1/10) nonempty(0/1/10) ever changed input, first & last delta vs 0, CI, W/T/L")
    for label, eligible in [
        ("all", lambda k: True), ("shared", lambda k: k in common),
        ("remaining", lambda k: k not in common and not k[0].startswith(("Locomo-", "DialSim-"))),
        ("corpus", lambda k: k[0].startswith(("Locomo-", "DialSim-"))),
        ("loco", lambda k: k[0].startswith("Locomo-")), ("dial", lambda k: k[0].startswith("DialSim-")),
        ("skip-chat", lambda k: k[0] not in ("JuDGE", "LimitGen-Syn")),
        *[(g, lambda k, g=g: k in common and scores[k]["partition"] == g) for g in ("SS", "SL", "LS")],
    ]:
        subset = [q for k, q in panel.items() if eligible(k)]
        groups = [[q[s] for q in subset] for s in (0, 1, 10)]
        print(label, len(subset), *[f"{mean(rr):.6f}" for rr in groups],
              *[count(rr, "delivered") for rr in groups],
              sum(len({r["input_id"] for r in q.values()}) > 1 for q in subset),
              compare(subset, 1, 0), compare(subset, 10, 0))
    print("same input at 0/1, different answers", sum(q[0]["input_id"] == q[1]["input_id"] and
          q[0]["answer_id"] != q[1]["answer_id"] for q in panel.values()))
    for change in ("00", "01", "10", "11"):
        subset = [q for q in panel.values() if q[0]["delivered"] + q[1]["delivered"] == change]
        print("delivery", change, len(subset), "sum difference",
              round(sum(float(q[1]["score"]) - float(q[0]["score"]) for q in subset), 6))
    for label, subset in [("shared", [panel[k] for k in common]), ("all", list(panel.values()))]:
        stable = [q for q in subset if len({r["input_id"] for r in q.values()}) == 1]
        print(label, "unchanged inputs, score ever changed", len(stable),
              sum(len({r["score"] for r in q.values()}) > 1 for q in stable))
        post = [q[s] for q in subset for s in range(1, 11)]
        print(label, "post n, nonempty, read, direct version citations, indirect",
              len(post), *[count(post, k) for k in ("delivered", "read", "task", "indirect")])
    for judge in ("DeepSeek", "Qwen3.5-27B"):
        d = {k: float(r[judge+"_base_tf"]) - float(r[judge+"_vanilla"]) for k, r in scores.items()}
        sent = [d[k] for k in d if flags[k]["nonempty"] == "1"]
        print("offline", judge, "nonempty n, nonempty diff, diff if identical inputs reuse Vanilla",
              len(sent), fmean(sent), sum(sent)/len(d))
    print("offline/online nonempty intersection (round 1, 10, any)",
          *[sum(flags[k]["nonempty"] == "1" and any(panel[k][s]["delivered"] == "1" for s in steps)
                for k in common) for steps in ([1], [10], range(1,11))])
    print("batch totals", {k: count(rows("batches"), k) for k in
                           ("train", "answers", "feedback", "edited", "failed", "capacity")})


def show_probes(filename, baseline, pairs):
    grouped = defaultdict(dict)
    for r in rows(filename):
        assert r["arm"] not in grouped[key(r)]
        grouped[key(r)][r["arm"]] = r
    cases = list(grouped.values())
    assert len(cases) == 101 and all(q.keys() == cases[0].keys() for q in cases)
    print(filename, "all, LoCoMo, DialSim, nonempty, refs, gold evidence, paired vs", baseline)
    for a in cases[0]:
        rr = [q[a] for q in cases]
        parts = (rr, [r for r in rr if r["dataset"].startswith("Locomo-")],
                 [r for r in rr if r["dataset"].startswith("DialSim-")])
        print(a, *[f"{mean(g):.6f}" for g in parts], sum(int(r["n_refs"]) > 0 for r in rr), count(rr, "n_refs"),
              *[count(rr, k) for k in ("cand_gold", "read_gold", "gold_sent") if k in rr[0]],
              compare(cases, a, baseline))
    for a, b in pairs:
        print(a, "-", b, compare(cases, a, b))


def show_writes():
    for label, bank in json.loads((DATA / "versions.json").read_bytes()).items():
        print(label, bank["total"])
    order = defaultdict(dict)
    for r in rows("order"):
        order[int(r["sample"])][r["arm"]] = r
    for size in ("4", "9"):
        pairs = [(q[size+"_original"], q[size+"_reverse"]) for q in order.values()]
        both = [(a, b) for a, b in pairs if a["op"] == b["op"] == "update"]
        print(size, "original & reversed", *[Counter(r["op"] for r in group) for group in zip(*pairs)],
              "both single update, switched, both first", len(both),
              sum(a["refs"] != b["refs"] for a,b in both),
              sum(a["at_first"] == b["at_first"] == "1" for a,b in both))


if __name__ == "__main__":
    show_panel()
    show_writes()
    show_probes("compiler", "original", [("pass0", "observed0"), ("strip1", "observed1"),
                ("select4", "pass1"), ("select4", "manager9"), ("select9", "select4")])
    show_probes("snapshots", "b0q0", [("b1q1", "b0q1"), ("b1q1", "b1q1_without_tasks"),
                ("b1q1_without_tasks", "b0q1")])
