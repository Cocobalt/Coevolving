"""Reproduce the 2026-12-16 cold-start curves with the Python standard library."""
import csv
from collections import Counter
from pathlib import Path
from statistics import fmean

ARMS = "Vanilla A C RAG AutoSkill Coevolving MemRSI".split()
TOPICS = {"Legal": 239, "Academic&Knowledge": 244, "Open-Domain": 334}


def main():
    by_question = {}
    groups = {}
    with Path(__file__).with_name("paired_scores.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            q, t = row["question"], int(row["step"])
            key = row["topic"], row["material"]
            assert groups.setdefault(q, key) == key
            steps = by_question.setdefault(q, {})
            assert t not in steps
            steps[t] = {arm: float(row[arm]) for arm in ARMS}
            assert all(0 <= s <= 1 for s in steps[t].values())
    assert all(set(steps) == set(range(6)) for steps in by_question.values())
    assert Counter(d for d, m in groups.values()) == TOPICS
    assert len({m for d, m in groups.values()}) == 728
    for topic in ("All", *TOPICS):
        rows = [steps for q, steps in by_question.items()
                if topic == "All" or groups[q][0] == topic]
        print(topic, len(rows), "questions")
        print("step", *ARMS)
        for t in range(6):
            print(t, *(f"{fmean(r[t][a] for r in rows):.5f}" for a in ARMS))
        print("Coevolving minus baseline: steps 1-5 mean, step 5, wins/losses/ties")
        for arm in ARMS if topic == "All" else ["Vanilla"]:
            if arm == "Coevolving":
                continue
            delta = [[r[t]["Coevolving"] - r[t][arm] for t in range(1, 6)] for r in rows]
            means = [fmean(x) for x in delta]
            wins = sum(x > 1e-12 for x in means)
            losses = sum(x < -1e-12 for x in means)
            print(arm, f"{fmean(means):+.5f}", f"{fmean(x[-1] for x in delta):+.5f}",
                  f"{wins}/{losses}/{len(rows) - wins - losses}")


if __name__ == "__main__":
    main()
