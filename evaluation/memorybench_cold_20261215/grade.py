"""Cold first-answer panels. Serialize AIHub requests with any remaining warm evaluation."""
import argparse
from collections import defaultdict
import fcntl
from pathlib import Path
import time

from evaluation.common import load, save
from evaluation.memorybench_induction_20261215.grade_queue import grade_batch
from evaluation.memorybench_induction_20261215.summary import arm_root, costs, paired
from evaluation.score_memorybench import valid

ARMS = ("A", "C", "Vanilla", "RAG", "AutoSkill")


def panel_file(out, d, a, t):
    for status in ("panels", "partial"):
        p = out/status/d/a/f"step_{t:02d}.json"
        if p.is_file():
            return p


def aggregate(root, plans):
    """Retain only whole paired trajectories for a contrast. Keep censored counts visible."""
    scores, groups, coverage = {}, defaultdict(list), {}
    for p in plans:
        d = p["domain"]
        for n, i in p["panel"]:
            key = (d, n, i, p["material"][f"{n}/{i}"])
            for category in ("all", d, "dataset/"+n, "reference" if n in p["corpus"] else "other"):
                groups[category].append(key)
        for t in range(6):
            for a in ARMS:
                record = load(panel_file(root/"grades", d, a, t))
                rows = record["valid"] if "valid" in record else record["rows"]
                coverage[f"{d}/{a}/{t}"] = dict(valid=len(rows), filtered=len(record.get("missing", [])))
                for r in rows:
                    k = (a,t,d,r["dataset"],r["test_idx"])
                    if not valid(r["score"]) or k in scores or r["arm"]!=f"{a}/step_{t:02d}":
                        raise ValueError(f"Invalid or duplicate score {k}")
                    scores[k] = r["score"]
    result = {}
    for name, keys in groups.items():
        contrasts = {}
        for b in ("A", "Vanilla", "RAG", "AutoSkill"):
            paired_keys = [k for k in keys if all((a,t,*k[:3]) in scores for t in range(1,6) for a in ("C",b))]
            stats = dict(n=len(paired_keys), excluded=len(keys)-len(paired_keys))
            if paired_keys:
                delta = [[scores["C",t,*k[:3]] - scores[b,t,*k[:3]] for t in range(1,6)] for k in paired_keys]
                diff = [sum(x)/5 for x in delta]
                mats = [k[3] for k in paired_keys]
                stats.update(post=paired(diff,mats) if not name.startswith("dataset/") else dict(mean=sum(diff)/len(diff)),
                             last=sum(x[-1] for x in delta)/len(delta))
            contrasts["C-"+b] = stats
        curves = {}
        for a in ARMS:
            curves[a] = []
            for t in range(6):
                vals = [scores[a,t,*k[:3]] for k in keys if (a,t,*k[:3]) in scores]
                curves[a].append(dict(n=len(vals),mean=sum(vals)/len(vals) if vals else None))
        result[name] = dict(n=len(keys), contrasts=contrasts, available_curves=curves)
    out = root/"analysis"
    save(out/"learning.json",dict(primary="C-A paired over five post-service checkpoints",
                                  coverage=coverage, groups=result))
    save(out/"cost.json",costs(root,plans,ARMS))


def run(args):
    root = args.root
    plans = [load(path) for path in sorted((root/"plans").glob("*/plan.json"))]
    if len(plans)!=3 or sum(len(p["panel"]) for p in plans)!=819 or any(
        p["protocol"]!="cold_feedback_induction_v2" or p["warm"] or p["retrieval_dev"]
        or p["steps"]!=5 or len(p["service"])!=1000 or set(p["arms"])!=set(ARMS) for p in plans):
        raise ValueError("Expected three cold domains and five arms")
    out = root/"grades"
    out.mkdir(parents=True,exist_ok=True)
    print("Cold queue active. DeepSeek V4 Flash, upstream. 90 panels.",flush=True)
    with (out/"queue.lock").open("a") as single:
        fcntl.flock(single,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            left = 0
            for t in range(6):
                for p in plans:
                    d = p["domain"]
                    pending = [a for a in ARMS if not panel_file(out,d,a,t)]
                    left += len(pending)
                    def ready():
                        return [a for a in pending if (arm_root(root,d,a)/"memorybench"/a/f"step_{t:02d}"/"test_usage.json").is_file()]
                    if not ready():
                        continue
                    print("Waiting for shared judge slot",d,t,flush=True)
                    with args.quota_lock.open("a") as lock:
                        fcntl.flock(lock,fcntl.LOCK_EX)
                        # Include any other arms that completed while waiting for the existing evaluator.
                        grade_batch(args,p,t,ready())
            if not left:
                aggregate(root, plans)
                print("All cold panels accounted for. See coverage for excluded judgments.",flush=True)
                return
            time.sleep(45)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--judge",type=Path,required=True)
    parser.add_argument("--quota-lock",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=12)
    run(parser.parse_args())
