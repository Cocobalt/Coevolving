"""Paired scores over complete per-question trajectories. Excludes t=0 from learning."""
from collections import Counter
import argparse
from pathlib import Path
import numpy as np

from evaluation.common import load, save


def summary(root, scores, seed=42):
    arms = load(root/"arms.json")
    plan = load(root/"plan.json")
    n, steps = len(plan["panel"]), plan["steps"]
    lookup = {(r["arm"],r["dataset"],r["test_idx"]):r["score"] for r in scores}
    if len(lookup) != len(scores) or len(lookup) != n*(steps+1)*len(arms):
        raise ValueError("Expected a complete balanced checkpoint panel")
    matrix, costs, initial = {}, {}, {}
    identical, different = Counter(), Counter()
    for a in arms:
        ckpt, serve = Counter(), Counter()
        table = []
        for t in range(steps+1):
            arm = f"{a}/step_{t:02d}"
            d = root/"memorybench"/arm
            ckpt.update(load(d/"test_usage.json"))
            if t:
                serve.update(load(d/"service_usage.json")["stats"])
            table.append([lookup[arm,name,k] for name,k in plan["panel"]])
        matrix[a] = np.asarray(table, dtype=float)
        if not np.all((matrix[a]>=0)&(matrix[a]<=1)):
            raise ValueError("Invalid official scores")
        costs[a] = dict(evaluation=dict(ckpt), service=dict(serve))
        initial[a] = dict(means=matrix[a].mean(axis=1).tolist(), post=float(matrix[a][1:].mean()))
    bootstrap = np.random.default_rng(seed).integers(0,n,size=(10000,n))
    def paired(diff):
        return dict(mean=float(diff.mean()), ci95=np.quantile(diff[bootstrap].mean(axis=1),[.025,.975]).tolist(),
                    wins=int((diff>0).sum()),ties=int((diff==0).sum()),losses=int((diff<0).sum()))
    comparisons = {}
    for a,b in (("C","B"), ("C","A"), ("B","A")):
        if a not in arms or b not in arms:
            continue
        contrast = a+"-"+b
        delta = matrix[a]-matrix[b]
        for t in range(steps+1):
            for i,(name,k) in enumerate(plan["panel"]):
                def result_key(arm):
                    return load(root/"memorybench"/arm/f"step_{t:02d}"/"test"/name/(str(k)+".json"))["cache"]["key"]
                same = result_key(a)==result_key(b)
                if same and delta[t,i]!=0:
                    raise ValueError("Same frozen input received inconsistent judgments")
                if t:
                    (identical if same else different)[contrast]+=1
        comparisons[contrast] = dict(post=paired(delta[1:].mean(axis=0)), final=paired(delta[-1]),
                                     same_input=identical[contrast], changed_input=different[contrast])
    return dict(mode=plan["mode"], questions=n, checkpoints=steps, arms=initial, contrasts=comparisons,
                warm=load(root/"warm.json"), costs=costs,
                G_learn=comparisons.get("C-B",{}).get("post"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work_dir",type=Path)
    p.add_argument("scores",type=Path)
    p.add_argument("out",type=Path)
    args = p.parse_args()
    save(args.out, summary(args.work_dir,load(args.scores)))
