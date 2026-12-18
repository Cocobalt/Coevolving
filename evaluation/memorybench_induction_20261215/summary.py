"""Complete paired trajectories and provenance counts. Test observations never feed back."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sqlite3
from contextlib import closing
import numpy as np

from evaluation.common import load, save
from evaluation.score_memorybench import valid

ARMS = ("A", "B", "C", "RAG", "AutoSkill")


def arm_root(root, domain, arm):
    if (root/"streams"/domain/arm).is_dir():
        return root/"streams"/domain/arm
    return root / ("main" if arm in ARMS[:3] else "baselines") / domain


def plans_at(root):
    return [load(p) for p in sorted((root/"plans64").glob("*/plan.json"))]


def paired(diff, materials, seed=42):
    """One draw is a whole material cluster, across all five observations and both arms."""
    scores = np.asarray(diff,dtype=float)
    keys, idx = np.unique(materials,return_inverse=True)
    sums, sizes = np.bincount(idx,weights=scores), np.bincount(idx)
    rng = np.random.default_rng(seed)
    boot = []
    if len(keys)>1:
        for _ in range(50):
            take = rng.integers(0,len(keys),size=(200,len(keys)))
            boot.extend(sums[take].sum(axis=1) / sizes[take].sum(axis=1))
    return dict(mean=float(scores.mean()),clusters=len(keys),
                ci95=np.quantile(boot,[.025,.975]).tolist() if boot else None,
                wins=int((scores>1e-12).sum()),losses=int((scores< -1e-12).sum()),
                ties=int((np.abs(scores)<=1e-12).sum()))


def summarize(plans, graded, arms):
    panel = [(p["domain"],n,i,p["material"][f"{n}/{i}"],n in p["corpus"])
             for p in plans for n,i in p["panel"]]
    steps = plans[0]["steps"]
    if any(p["steps"]!=steps for p in plans) or not steps:
        raise ValueError("Inconsistent checkpoint plans")
    expected = len(panel)*len(arms)*(steps+1)
    lookup = {(r["arm"],r["dataset"],r["test_idx"]):r["score"] for r in graded}
    if len(lookup)!=expected or len(graded)!=expected or not all(valid(v) for v in lookup.values()):
        raise ValueError("Incomplete, duplicated or invalid official scores")
    mat = {a:np.asarray([[lookup[f"{a}/step_{t:02d}",n,i] for d,n,i,k,c in panel]
                         for t in range(steps+1)]) for a in arms}
    indices = defaultdict(list)
    for i,(d,n,_,k,c) in enumerate(panel):
        for label in ["overall","domain/"+d,"dataset/"+n,"corpus" if c else "other"]:
            indices[label].append(i)
    result = {}
    for name, ix in indices.items():
        mids = [panel[j][3] for j in ix]
        means = {a:dict(curve=m[:,ix].mean(axis=1).tolist(),post=float(m[1:,ix].mean())) for a,m in mat.items()}
        comparisons = {}
        for a,b in (("C","B"),("B","A"),("C","A"),("C","RAG"),("C","AutoSkill")):
            if a not in mat or b not in mat:
                continue
            delta = (mat[a]-mat[b])[:,ix]
            post = delta[1:].mean(axis=0)
            short = name.startswith("dataset/")
            comparisons[a+"-"+b] = dict(
                post=dict(mean=float(post.mean())) if short else paired(post,mids),
                last=dict(mean=float(delta[-1].mean())) if short else paired(delta[-1],mids))
        result[name] = dict(n=len(ix),arms=means,contrasts=comparisons)
    return dict(primary="C-B, mean across post-service checkpoints within question, then questions",
                G_learn=result["overall"]["contrasts"]["C-B"]["post"], checkpoints=steps, groups=result)


def lookup_request(plan):
    return {**{f"warm/{n}/{i}":(n,i) for n,i in plan["warm"]},
            **{f"service/{plan['domain']}/{pos:04d}":(n,i) for pos,n,i in plan["service"]}}


class Provenance:
    def __init__(self,db,plan):
        self.plan = plan
        self.tasks = lookup_request(plan)
        self.event = {f"e{i}":req for i,req in db.execute(
            "SELECT id,request FROM events WHERE role IN ('user','assistant','system','tool')")}
        self.direct = {}
        self.methods = set()
        for mid,v,b,sources in db.execute("SELECT id,version,binding,sources FROM memories WHERE target='task'"):
            ref = f"m{mid}@{v}"
            self.direct[ref] = json.loads(sources)
            if b and json.loads(b)["scope"]=="logical":
                self.methods.add(ref)
        self.origins = {}
        self.learned = set()
        self.counter = Counter()
        for key,text in db.execute("SELECT request,body FROM events WHERE role='manager' AND kind='refine' ORDER BY id"):
            tr = json.loads(text)
            for r in tr.get("induced",[]):
                if r["op"]=="induce":
                    self.origins[r["version"].split("@")[0]] = key
            if key.startswith("service/"):
                self.learned.update(tr.get("changed",[]))

    def resolve(self,refs):
        todo, seen, origins = list(refs),set(),set()
        while todo:
            ref = todo.pop().split(":")[0]
            if ref in seen:
                continue
            seen.add(ref)
            if ref.startswith("m"):
                todo.extend(self.direct.get(ref,[]))
            elif self.event.get(ref) in self.tasks:
                origins.add(self.tasks[self.event[ref]])
        return origins

    def classify(self,tr,n,i):
        key = self.plan["material"][f"{n}/{i}"]
        raw = [a["ref"] for a in tr.get("delivered_items",[]) if a.get("ref","").startswith("e")]
        method = set(tr.get("applied_methods",[]))
        def same(src):
            return self.plan["material"][f"{src[0]}/{src[1]}"] == key
        old = self.resolve(raw+list(tr.get("delivered_versions",[])))
        new_material = []
        all_sources = {}
        for r in method:
            sources = self.resolve([r])
            all_sources[r] = sorted(sources)
            if sources and not any(map(same,sources)):
                new_material.append(r)
        fresh = [r for r in new_material if self.origins.get(r.split("@")[0],"").startswith("service/")]
        return dict(delivery=bool(tr.get("delivered_items")),
                    method_candidate=bool(self.methods.intersection(tr.get("candidate_versions",[]))),
                    method_read=bool(self.methods.intersection(tr.get("read_versions",[]))),
                    method_selected=bool(method), indirect=bool(tr.get("indirect_versions")),
                    same_question=(n,i) in old,
                    other_question_same_material=any(same(p) and p!=(n,i) for p in old),
                    changed_method=bool(method.intersection(self.learned)),
                    other_material_method=bool(new_material),service_induced_other_material=bool(fresh),
                    method_versions=sorted(method),fresh_versions=sorted(fresh),method_source_ids=all_sources)

def panel_slice(root, plan, a, t, scores):
    domain = plan["domain"]
    base = arm_root(root,domain,a)
    step = f"step_{t:02d}"
    d = base/"memorybench"/a/step
    bank = d/"bank.sqlite" if t else base/"warm.sqlite"
    if load(base/"plan.json")!=plan:
        raise ValueError("Unmatched evaluation plans")
    score = {(r["dataset"],r["test_idx"]):r["score"] for r in scores}
    if len(score)!=len(plan["panel"]) or len(scores)!=len(score) or not all(map(valid,score.values())):
        raise ValueError("Unbalanced or invalid readout")
    counts = Counter()
    with closing(sqlite3.connect(bank.resolve().as_uri()+"?mode=ro&immutable=1",uri=True)) as db:
        src = Provenance(db,plan)
        replies = []
        for n,i in plan["panel"]:
            r = load(d/"test"/n/(str(i)+".json"))
            trace, = r["manager_trace"]
            replies.append(dict(arm=a+"/"+step,domain=domain,dataset=n,test_idx=i,score=score[n,i],
                                input_id=r["cache"]["key"],**src.classify(trace,n,i)))
        if t:
            end = t*plan["batch"]
            for pos,n,i in plan["service"][end-plan["batch"]:end]:
                event = f"service/{domain}/{pos:04d}"
                data = db.execute("SELECT body FROM events WHERE request=? AND kind='prepare' AND role='manager'",(event,)).fetchall()
                if len(data)!=1:
                    raise ValueError("Missing or repeated service decision")
                flags = src.classify(json.loads(data[0][0]),n,i)
                counts.update({k:int(v) for k,v in flags.items() if type(v) is bool})
                counts["services"] += 1
    return dict(rows=replies, service_reuse=dict(counts), test_cost=load(d/"test_usage.json"),
                service_cost=load(d/"service_usage.json") if t else None, storage_bytes=bank.stat().st_size)


def costs(root,plans,arms):
    # Read each actual transport record once. Shared warm-up is not multiplied by arm count.
    physical = defaultdict(Counter)
    for plan in plans:
        domain = plan["domain"]
        for base in {arm_root(root,domain,a) for a in arms}:
            with (base/"calls.jsonl").open() as log:
                for line in log:
                    r=json.loads(line)
                    key="/".join([base.parent.name,domain,r.get("arm","shared"),r.get("phase","other"),r["role"]])
                    u=r.get("usage") or {}
                    physical[key].update(calls=1,failed=int(r["status"]!="ok"),seconds=r["seconds"],
                                         input_tokens=u.get("prompt_tokens",0),output_tokens=u.get("completion_tokens",0))
    return {k:dict(v) for k,v in physical.items()}


def initial_gaps(rows):
    """Separate three exhaustive strata before service. Never condition the primary estimator on a stratum."""
    refs = {(r["dataset"],r["test_idx"]):r for r in rows if r["arm"]=="A/step_00"}
    stats = defaultdict(Counter)
    for r in rows:
        if r["arm"]!="C/step_00":
            continue
        baseline = refs[r["dataset"],r["test_idx"]]
        delta = r["score"]-baseline["score"]
        same = r["input_id"]==baseline["input_id"]
        if same and delta:
            raise ValueError("Inconsistent score on identical frozen inputs")
        group = "identical" if same else ("method" if r["method_selected"] else "changed_without_method")
        for label in ("overall",group):
            stats[label].update(n=1,net=delta,won=int(delta>0),lost=int(delta<0))
    for values in stats.values():
        values["mean"]=values["net"]/values["n"]
        values["contribution_to_overall"]=values["net"]/len(refs)
    return dict(stats)


def rollup(root,plans,arms,out):
    rows, costs_by_block = [], {}
    for plan in plans:
        domain = plan["domain"]
        for t in range(plan["steps"]+1):
            for a in arms:
                d = load(root/"grades"/"panels"/domain/a/f"step_{t:02d}.json")
                rows.extend(d.pop("rows"))
                costs_by_block[f"{domain}/{a}/{t}"]=d
    metrics = summarize(plans,rows,arms)
    by_key = {(r["arm"],r["dataset"],r["test_idx"]):r for r in rows}
    mechanisms = defaultdict(Counter)
    pairs = defaultdict(Counter)
    chain = []
    uniq = defaultdict(set)
    for r in rows:
        a,step = r["arm"].split("/")
        if step=="step_00":
            continue
        for cat in [a,a+"/"+r["domain"],r["arm"]]:
            mechanisms[cat]["slots"] += 1
            mechanisms[cat].update({k:int(v) for k,v in r.items() if type(v) is bool})
        if a!="C":
            continue
        for b in arms:
            if b=="C":
                continue
            v = by_key[b+"/"+step,r["dataset"],r["test_idx"]]
            diff = r["score"]-v["score"]
            different = r["input_id"]!=v["input_id"]
            if not different and diff:
                raise ValueError("Equal input produced inconsistent paired scores")
            groups = {"all":True,"changed_input":different,
                      "changed_without_method":different and not r["method_selected"],
                      "nonempty_to_empty":v["delivery"] and not r["delivery"],
                      "empty_to_nonempty":not v["delivery"] and r["delivery"],
                      "other_material_method":r["other_material_method"],
                      "service_induced_other_material":r["service_induced_other_material"]}
            for cat,member in groups.items():
                if not member:
                    continue
                key = "C-"+b+"/"+cat
                pairs[key].update(slots=1,changed_input=int(different),net=diff,won=int(diff>0),lost=int(diff<0))
                uniq[key].add((r["dataset"],r["test_idx"]))
            if b=="B" and r["service_induced_other_material"]:
                chain.append(dict(dataset=r["dataset"],test_idx=r["test_idx"],step=step,delta=diff,
                                  changed_input=different,versions=r["fresh_versions"],
                                  support={k:r["method_source_ids"][k] for k in r["fresh_versions"]}))
    for k,v in pairs.items():
        v["unique_tests"] = len(uniq[k])
    save(out/"learning.json",metrics)
    save(out/"flow.json",dict(initial_C_minus_A=initial_gaps(rows),test=mechanisms,paired_descriptive=pairs,
         note="Material identity is approximated. A selected method and a paired gain do not prove causal attribution."))
    save(out/"chains.json",chain)
    save(out/"cost.json",dict(logical=costs_by_block,transport=costs(root,plans,arms)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--internal",action="store_true")
    args=p.parse_args()
    rollup(args.root,plans_at(args.root),ARMS[:3] if args.internal else ARMS,
           args.root/"analysis"/("ABC" if args.internal else "all"))
