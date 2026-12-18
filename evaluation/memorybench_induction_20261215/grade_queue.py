"""Grade complete first-answer panels using an isolated judge checkout and one answer cache."""
import argparse
from collections import defaultdict
import fcntl
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from evaluation.common import load,save
from .summary import arm_root,ARMS,plans_at,panel_slice,rollup


def grade_batch(args,plan,t,arms):
    root = args.root
    domain = plan["domain"]
    step = f"step_{t:02d}"
    out = root/"grades"
    with tempfile.TemporaryDirectory() as local:
        for a in arms:
            d = arm_root(root,domain,a)/"memorybench"/a/step
            rows = load(d/"test_predicts.json")
            if [[r["dataset"],r["test_idx"]] for r in rows]!=plan["panel"]:
                raise ValueError("Wrong panel order or coverage")
            save(Path(local)/"memorybench"/a/step/"test_predicts.json",rows)
        cmd=[sys.executable,"-Bu",str(args.judge),"--work-dir",local,"--output",str(out),
             "--prompt-mode","upstream","--workers",str(args.workers),"--record-filtered"]
        print("judge",domain,step,arms,flush=True)
        if subprocess.run(cmd).returncode:
            print("pending invalid or unavailable judgments",domain,step,arms,flush=True)
            return False
        grouped = defaultdict(list)
        for row in load(out/"upstream/scores.json"):
            grouped[row["arm"]].append(row)
        missing = defaultdict(list)
        for row in load(out/"upstream/filtered.json"):
            missing[row["arm"]].append(row)
        for a in arms:
            key=a+"/"+step
            if missing[key]:
                rows=grouped[key]+missing[key]
                if sorted([r["dataset"],r["test_idx"]] for r in rows)!=sorted(plan["panel"]):
                    raise ValueError("Partial panel did not cover the requested slots")
                save(out/"partial"/domain/a/(step+".json"),dict(valid=grouped[key],missing=missing[key]))
                print("partial",domain,key,"valid",len(grouped[key]),"filtered",len(missing[key]),flush=True)
                continue
            record=panel_slice(root,plan,a,t,grouped[key])
            save(out/"panels"/domain/a/(step+".json"),record)
    return True


def run(args):
    plans = plans_at(args.root)
    if len(plans)!=3 or sum(len(p["panel"]) for p in plans)!=819:
        raise ValueError("Expected all three domains")
    out = args.root/"grades"
    out.mkdir(parents=True,exist_ok=True)
    done=set()
    partial=set()
    def visit():
        remaining=[]
        for t in range(6):
            for p in plans:
                domain = p["domain"]
                for a in ARMS:
                    if args.initial and (t or a not in ARMS[:3]):
                        continue
                    if args.internal and a not in ARMS[:3]:
                        continue
                    key=(domain,t,a)
                    if key in done:
                        continue
                    if (out/"panels"/domain/a/f"step_{t:02d}.json").exists():
                        done.add(key)
                        partial.discard(key)
                    elif (out/"partial"/domain/a/f"step_{t:02d}.json").exists():
                        partial.add(key)
                    else:
                        remaining.append(key)
        return remaining
    end=time.monotonic()+args.max_hours*3600
    available={p["domain"]:p for p in plans}
    while True:
        with (out/"queue.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            work=defaultdict(list)
            for domain,t,a in visit():
                d=arm_root(args.root,domain,a)/"memorybench"/a/f"step_{t:02d}"
                if (d/"test_usage.json").exists():
                    work[domain,t].append(a)
            for (domain,t),arms in work.items():
                grade_batch(args,available[domain],t,arms)
            pending=visit()
            if not args.initial:
                for name,arms in (("ABC",ARMS[:3]),("all",ARMS)):
                    target=args.root/"analysis"/name
                    if (args.internal and name=="all") or any(a in arms for _,_,a in partial):
                        continue
                    if not any(a in arms for _,_,a in pending) and not (target/"cost.json").exists():
                        rollup(args.root,plans,arms,target)
                        print("completed",name,flush=True)
            if not pending:
                print("complete panels",len(done),"partial panels",len(partial),flush=True)
                return
        if args.once:
            return
        if time.monotonic()>end:
            raise TimeoutError(f"Missing {len(pending)} panels")
        time.sleep(args.interval)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--judge",required=True,type=Path,help="Local credential-aware upstream judge launcher")
    p.add_argument("--initial",action="store_true",help="Grade only the initial A/B/C snapshots")
    p.add_argument("--internal",action="store_true",help="Prioritize completed A/B/C snapshots")
    p.add_argument("--once",action="store_true")
    p.add_argument("--workers",type=int,default=12)
    p.add_argument("--interval",type=int,default=600)
    p.add_argument("--max-hours",type=float,default=96)
    run(p.parse_args())
