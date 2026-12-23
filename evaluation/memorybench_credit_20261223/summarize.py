"""Recompute paired results without an inference server or private conversation logs."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

DATA = Path(__file__).with_name("data")


def read(filename):
    with (DATA / (filename + ".csv")).open() as f:
        return [{k: v if k in ("arm", "domain", "corpus") else float(v)
                 for k, v in row.items()} for row in csv.DictReader(f)]


def compare(rows, arm, base, seed=1223):
    # Each row is one service event, one new question, or a whole online trajectory.
    diff = [r[arm] - r[base] for r in rows]
    win, loss = sum(d > 0 for d in diff), sum(d < 0 for d in diff)
    print(arm, "-", base, len(rows), f"{mean(diff):+.4f}", (win, len(diff)-win-loss, loss), end=" ")
    try:
        import numpy as np
    except ImportError:
        print("(install numpy for paired intervals)")
        return
    materials, group = np.unique([r["material"] for r in rows], return_inverse=True)
    n = len(materials)
    draws = np.random.default_rng(seed).integers(n, size=(5000, n))
    sampled = np.bincount(group, diff)[draws].sum(1) / np.bincount(group)[draws].sum(1)
    print(n, "materials", np.quantile(sampled, [.025, .975]).round(4).tolist())


def online():
    paths = defaultdict(dict)
    for r in read("online"):
        paths[r["q"]][r["step"]] = r
    assert len(paths) == 818 and all(set(g) == {0, 1, 2, 3} for g in paths.values())
    rows = []
    for g in paths.values():
        row = dict(material=g[0]["material"], domain=g[0]["domain"], t0=g[0]["score"])
        for key in ("score", "v4", "vanilla"):
            row[key] = mean(g[t][key] for t in (1, 2, 3))
        rows.append(row)
    for d in ("all", "legal", "academic", "open"):
        group = [r for r in rows if d == "all" or r["domain"] == d]
        print(d, len(group), {k: round(mean(r[k] for r in group), 4) for k in ("t0", "score", "v4", "vanilla")})
    for base in ("v4", "vanilla", "t0"):
        compare(rows, "score", base, 20261223)
    print("changed inputs vs t0", sum(g[t]["t0_input_changed"] for g in paths.values() for t in (1, 2, 3)))


def diagnostics():
    events = read("audit")
    neg = [r for r in events if r["negative"] and r["labeled"]]
    print("service events / labeled negatives / with omissions", len(events), len(neg),
          sum(r["omitted"] > 0 for r in neg))
    print("omitted utterances visible in full / preview", *(sum(r[k] for r in neg) for k in ("omitted", "omitted128")))
    for variant in ("short", "full", "linked"):
        print(variant, "flagged / hits", *(sum(r[variant+k] for r in neg) for k in ("_flag", "_hit")))
    replay = read("restore")
    for variant in ("full", "linked"):
        rows = [r for r in replay if r["arm"] == variant]
        print(variant, {k: round(mean(r[k] for r in rows), 4) for k in ("original", "other", "restore")})
        compare(rows, "restore", "other")
    rows = read("transfer")
    for arm in ("none", "raw", "full", "linked"):
        print(arm, "score / policy groups / tokens / hits / fully covered",
              round(mean(r[arm] for r in rows), 4), len({r["batch"] for r in rows if r[arm+"_policy"]}),
              sum(r[arm+"_tokens"] for r in rows), sum(r[arm+"_hits"] for r in rows),
              sum(0 < r["gold"] == r[arm+"_hits"] for r in rows))
    compare(rows, "full", "raw")
    compare(rows, "linked", "raw")
    print("changed / history match / cited / cited and changed",
          *(sum(r[k] for r in rows) for k in ("changed", "history_hit", "cited_hit")),
          sum(r["cited_hit"] * r["changed"] for r in rows))


if __name__ == "__main__":
    online()
    diagnostics()
