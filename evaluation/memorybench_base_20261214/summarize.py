"""Reproduce paired comparisons from released scores. No model calls or private data."""
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
GROUPS = {"Short-Short": "SS", "Short-Long": "SL", "Long-Short": "LS"}
ARMS = ("vanilla", "case_rag", "v6", "base_tf")


def table(name):
    result = {}
    with (HERE / name).open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            key = row["dataset"], int(row["test_idx"])
            if key in result:
                raise ValueError(f"Duplicate row {key} in {name}")
            result[key] = row
    return result


def paired_interval(delta, keys):
    """Resample questions in each dataset, with the original manifest order and seed."""
    by_dataset = defaultdict(list)
    for (dataset, _), value in zip(keys, delta, strict=True):
        by_dataset[dataset].append(value)
    rng = np.random.default_rng(42)
    sums = np.zeros(10000)
    for values in by_dataset.values():
        sample = rng.integers(len(values), size=(len(sums), len(values)))
        sums += np.asarray(values)[sample].sum(axis=1)
    return np.quantile(sums / len(keys), [0.025, 0.975])


def main():
    manifest = json.loads((HERE.parent / "uno_manifest.json").read_bytes())["groups"]
    scores, flags = table("paired_scores.csv"), table("read_flags.csv")
    keys = [(r["dataset"], r["test_idx"]) for group in GROUPS for r in manifest[group]["test"]]
    if len(keys) != 443 or set(keys) != scores.keys() or scores.keys() != flags.keys():
        raise ValueError("Question sets differ")
    groups = np.array([scores[k]["partition"] for k in keys])
    nonempty = np.array([flags[k]["nonempty"] == "1" for k in keys])
    for judge in ("Qwen3.5-27B", "DeepSeek"):
        values = {arm: np.array([float(scores[k][f"{judge}_{arm}"]) for k in keys]) for arm in ARMS}
        print(judge, "SS SL LS overall")
        for arm, vals in values.items():
            print(arm, *[f"{vals[groups == g].mean():.4f}" for g in GROUPS.values()], f"{vals.mean():.4f}")
        for baseline in ARMS[:-1]:
            d = values["base_tf"] - values[baseline]
            lo, hi = paired_interval(d, keys)
            print(f"base_tf - {baseline} {d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]",
                  "W/T/L", (d > 0).sum(), (d == 0).sum(), (d < 0).sum())
        diff = values["base_tf"] - values["vanilla"]
        for label, mask in (("nonempty", nonempty), ("empty", ~nonempty)):
            print(f"{label} n={mask.sum()} delta={diff[mask].mean():+.5f}",
                  f"contribution={diff[mask].sum()/len(diff):+.5f}")


if __name__ == "__main__":
    main()
