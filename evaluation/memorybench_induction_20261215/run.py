"""Sequential service from a locked manifest. Each slot owns its answer, feedback and commit."""
import argparse
import fcntl
import httpx
import traceback
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import os
import sys
import time

from evaluation.common import Harness, index_history, load, model_arguments, save, write_bytes
from evaluation.memorybench_scoped_20261215.cache import frozen, actor_profile, manager_profile, digest
from evaluation.memorybench_scoped_20261215.run import online, simulator, active, stats
from continual_harness import memorybench as mb
from continual_harness.base_harness import FEEDBACK

MODES = {"A":"scoped_induction_cases","B":"scoped_induction_frozen","C":"scoped_induction",
         "RAG":"scoped_cases","AutoSkill":"scoped_cases","Vanilla":"scoped_cases",
         "Coevolving":FEEDBACK,"MemRSI":"scoped_cases"}
EXTERNAL = ("AutoSkill","RAG","Vanilla","MemRSI")


def identify(h,plan,n,i):
    key = f"{n}/{i}"
    h.manager.static_material = n in plan["corpus"]
    if h.manager.base_harness.startswith("scoped_induction"):
        h.bind_task(digest(key)[:20],plan["material"][key])


def counts(h, rows):
    total=Counter(stats(h,rows))
    for row in rows:
        for record in row["decisions"]:
            trace=json.loads(h.store.resolve(record["ref"])["text"])
            total["indexed_cases"] += bool(trace.get("case_indexed"))
            total["compared"] += bool(trace.get("induction_read"))
            total["induced_methods"] += sum(v["op"]=="induce" for v in trace.get("induced",[]))
            total["supported_methods"] += sum(v["op"]=="support" for v in trace.get("induced",[]))
            total["rejected_methods"] += len(trace.get("rejected_inductions",[]))
            total["method_deliveries"] += bool(trace.get("applied_methods"))
            if trace.get("intervention"):
                total["guided_selection"] += bool(trace.get("selection_methods"))
                offer = trace["intervention"]
                total["offer_" + offer["status"]] += 1
                total["edit_executed"] += bool(offer.get("executed"))
            if trace.get("settlement"):
                total["rated"] += trace["settlement"]["rating"] is not None
            if trace.get("hypothesis"):
                total["hypothesis_" + trace["hypothesis"]["status"]] += 1
            if trace.get("base_harness")==FEEDBACK:
                total["selection_failures"] += bool(trace.get("selection_error"))
                total["rejected_edits"] += len(trace.get("rejected_edits", []))
                total["no_supported_change"] += trace.get("keep_reason") == "no_supported_change"
                for edit in trace.get("edits",[]):
                    total[edit["target"]+"_"+edit["op"]] += 1
                    if "purpose" in edit:
                        total[edit["purpose"]+"_"+edit["op"]] += 1
                for key in ("policy_loaded","policy_adopted"):
                    for ref in trace.get(key,[]):
                        total[h.store.resolve(ref)["target"]+"_"+key.split("_")[-1]] += 1
    return dict(total)


def trace_usage(r):
    a,=r["answers"]
    tr,=r["manager_trace"]
    return dict(**tr["usage"], actor_calls=1,actor_in=a["input_tokens"],actor_out=a["output_tokens"],
                physical_manager=sum(not m["hit"] for m in r["cache"]["manager"]),
                physical_actor=int(not r["cache"]["hit"]), failed=int(tr["status"]!="accepted"),
                delivered=int(bool(tr.get("delivered_items"))), candidate=int(bool(tr.get("candidate_versions"))),
                complete=int(bool(tr.get("read_versions"))),task=int(bool(tr.get("delivered_versions"))),
                method=int(bool(tr.get("applied_methods") or tr.get("selection_methods"))),
                edit_executed=int(bool(tr.get("intervention",{}).get("executed"))),
                select_error=int(bool(tr.get("selection_error"))),
                policy_loaded=len(tr.get("policy_loaded",[])),policy_adopted=len(tr.get("policy_adopted",[])))


def run(args):
    plan=load(args.plan)
    domain=plan["domain"]
    root=args.work_dir
    benchmark=args.benchmark_root.resolve()
    sys.path.insert(0,str(benchmark/"code"))
    os.environ["MEMORY_BENCH_PATH"]=str(benchmark/"balanced")
    data={n:mb.LocalDataset(n,benchmark/"balanced",benchmark/"code") for n in plan["datasets"]}
    user_data={arm:{n:mb.LocalDataset(n,benchmark/"balanced",benchmark/"code") for n in plan["datasets"]}
               for arm in args.arms} if not args.warm_only else {}
    cold = plan["protocol"] == "cold_feedback_induction_v2"
    if cold and (plan["warm"] or plan["retrieval_dev"] or not set(args.arms)<=set(plan["arms"])):
        raise ValueError("Cold runs require the zero-history plan and its designated arms")
    if "Vanilla" in args.arms and not cold:
        raise ValueError("Static-only Vanilla is defined on the cold plan")
    external=all(a in EXTERNAL for a in args.arms)
    if not external and any(a not in ("A","B","C","Coevolving") for a in args.arms):
        raise ValueError("Use separate workers for internal and external arms")
    if "Coevolving" in args.arms and (not cold or len(args.arms)!=1):
        raise ValueError("Coevolving needs its own cold stream")
    args.read_policy="scoped_cases" if external else "scoped_induction"
    if args.arms==["Coevolving"]:
        args.read_policy=MODES["Coevolving"]
    ap,mp=actor_profile(args),manager_profile(args)
    factory=Harness(args,root,dict(plan=digest(plan),actor=ap,manager=mp,simulator=args.simulator,
                                    references="task_supplied_v1",
                                    mode="external" if external else "induction",pilot=args.pilot))
    save(root/"plan.json",plan)
    env=simulator(args,factory) if not args.warm_only else None
    pilot=args.pilot
    steps,batch=(1,2) if pilot else (plan["steps"],plan["batch"])
    if getattr(args,"initial_only",False):
        if not cold or pilot:
            raise ValueError("Initial-only is a cold protocol handoff")
        steps=0
    panel=plan["panel"][:3] if pilot else plan["panel"]
    warm=plan["warm"][:4] if pilot else plan["warm"]
    print(domain,"job",os.getenv("CONNECTION_JOB_ID"),"pilot",pilot,"events",steps*batch,"test",len(panel),flush=True)
    base=root/"warm.sqlite"
    factory.client.phase.arm="common"
    factory.client.phase.phase="warm"
    if not base.exists():
        with factory.open() as h:
            with h.store.transaction():
                for n in plan["corpus"]:
                    for k,text in data[n].background():
                        h.store.event(n+"/"+k,"source","corpus",text)
            logs=[]
            for n,i in warm:
                identify(h,plan,n,i)
                logs.append(mb.shared_log(h,n,data[n].row(i,"shared-log"),key=f"warm/{n}/{i}"))
                print(domain,"warm",len(logs),len(active(h)),flush=True)
            index_history(h)
            records=active(h)
            info=dict(stats=counts(h,logs),active=len(records),usage=h.store.memory_usage(),
                      methods=sum(json.loads(r["binding"])["scope"]=="logical" for r in records))
            save(root/"warm.json",info)
            write_bytes(base,h.store.snapshot())
    info=load(root/"warm.json")
    if cold and (info["active"] or info["methods"] or info["stats"].get("requests",0)):
        raise ValueError("Unexpected interaction history in cold start")
    print(domain,"M0",info,flush=True)
    if args.warm_only:
        factory.client.http.close()
        return
    if "B" in args.arms and not info["methods"]:
        print("No transferable M0 in this domain. Keep B to expose overlap with A.",flush=True)
    folder0=root/"memorybench"
    save(root/"arms.json",args.arms)
    common_cache=args.cache_dir or root/"frozen_answers"

    def readout(arm, t, snapshot, folder, baseline):
        totals=Counter()
        def chunk(pairs):
            factory.client.phase.arm=arm
            factory.client.phase.phase="test"
            factory.client.phase.step=t
            results=[]
            with factory.open(snapshot) as h:
                h.manager.base_harness=MODES[arm]
                if baseline:
                    baseline.attach(h)
                for n,i in pairs:
                    dest=folder/"test"/n/(str(i)+".json")
                    if not dest.exists():
                        identify(h,plan,n,i)
                        d=data[n]
                        result=frozen(h,f"test/{n}/{i}",mb.initial_messages(d.row(i,"test")),
                                      d.max_output_len,common_cache,ap,mp)
                        save(dest,result)
                    r=load(dest)
                    results.append(((n,i),r["answers"][0]["text"],trace_usage(r)))
            return results
        workers=min(args.workers,len(panel))
        answers={}
        with ThreadPoolExecutor(workers) as pool:
            for batch_result in pool.map(chunk,[panel[j::workers] for j in range(workers)]):
                for k,text,cost in batch_result:
                    totals.update(cost)
                    answers[k]=text
        save(folder/"test_predicts.json",[dict(dataset=n,test_idx=i,response=answers[n,i]) for n,i in panel])
        save(folder/"test_usage.json",dict(totals))
        print(domain,arm,t,"test",dict(totals),flush=True)

    def execute(arm):
        factory.client.phase.arm=arm
        factory.client.phase.phase="setup"
        baseline=None
        if external:
            from .external import make
            baseline=make(arm,args,plan,data,factory,root/arm,warm)
            if args.setup_only:
                return
        for t in range(steps+1):
            factory.client.phase.phase="service"
            factory.client.phase.step=t
            folder=folder0/arm/f"step_{t:02d}"
            if (folder/"test_usage.json").exists():
                continue
            before=base if t<=1 else folder.parent/f"step_{t-1:02d}"/"bank.sqlite"
            current=folder/"bank.sqlite" if t else base
            if t and not current.exists():
                live=folder/"progress.sqlite"
                if not live.exists():
                    write_bytes(live,before.read_bytes())
                with factory.open(path=live) as h:
                    h.manager.base_harness=MODES[arm]
                    if baseline:
                        baseline.attach(h)
                    original=active(h)
                    rows=[]
                    start=time.monotonic()
                    for pos,n,i in plan["service"][(t-1)*batch:t*batch]:
                        event=f"service/{domain}/{pos:04d}"
                        identify(h,plan,n,i)
                        d=user_data[arm][n]
                        row=online(h,event,d,d.row(i,"online"),env)
                        if row["request_id"]!=event or len(row["answers"])!=1:
                            raise ValueError("Missing event or duplicate answer")
                        if baseline:
                            baseline.observe(h,event,row)
                        rows.append(row)
                        save(folder/"service"/f"{pos:04d}.json",dict(position=pos,dataset=n,train_idx=i,**row))
                        if pos%10==0 or len(rows)==1:
                            size = len(h.memrsi.records) if arm=="MemRSI" else len(active(h))
                            print(domain,arm,"position",pos,"active",size,"s",round(time.monotonic()-start),flush=True)
                    if len(rows)!=batch or (arm not in ("C","Coevolving") and original!=active(h)):
                        raise AssertionError("Incomplete batch or immutable memory changed")
                    index_history(h)
                    result=dict(stats=counts(h,rows),active=len(active(h)),usage=h.store.memory_usage(),
                                bytes=live.stat().st_size)
                    if getattr(h.manager,"feedback_review",None)=="v10":
                        from continual_harness.feedback_credit import review_candidates
                        save(folder/"credit.json",dict(groups=h.store.credit_summary(),
                                                        review=list(review_candidates(h.store))))
                    if arm=="MemRSI":
                        result.update(baseline.bank_stats(h))
                    save(folder/"service_usage.json",result)
                    print(domain,arm,t,"service",result,flush=True)
                live.replace(current)
            if arm=="AutoSkill":
                save(folder/"skills.json",baseline.agent.export_memory_records())
            readout(arm,t,current.read_bytes(),folder,baseline)
            if getattr(args,"on_checkpoint",None):
                args.on_checkpoint(arm,t,root,common_cache)

    def worker(arm):
        # A stalled connection affects this arm only. Preserve every committed answer
        # and resume incomplete rows from the same snapshot or live transaction log.
        with (root/(arm+".lock")).open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            for attempt in range(5):
                try:
                    return execute(arm)
                except (httpx.TransportError,httpx.HTTPStatusError) as exc:
                    status=getattr(getattr(exc,"response",None),"status_code",None)
                    print(domain,arm,"transport",type(exc).__name__,status,attempt,flush=True)
                    if attempt==4 or (status is not None and status<500 and status not in (408,429)):
                        raise
                    time.sleep(2**attempt)
                except Exception:
                    traceback.print_exc()
                    raise

    selected=[args.resume_arm] if args.resume_arm else args.arms
    with ThreadPoolExecutor(len(selected)) as pool:
        list(pool.map(worker,selected))
    factory.client.http.close()
    print(domain,"setup complete" if args.setup_only else "complete",flush=True)


def main(*,on_checkpoint=None):
    p=argparse.ArgumentParser(description=__doc__)
    model_arguments(p)
    p.add_argument("--template-revision",required=True)
    p.add_argument("--benchmark-root",type=Path,required=True)
    p.add_argument("--plan",type=Path,required=True)
    p.add_argument("--arms",nargs="+",choices=MODES,default=["A","B","C"])
    p.add_argument("--feedback-version",choices=("v7","v9.2","v9.7","v10"),default="v7",
                   help="Select a Coevolving protocol. Use a fresh stream per version.")
    p.add_argument("--credit-mode",choices=("off","induction","success","fixed","adaptive","frozen"),
                   help="Simulated v10 service defaults to fixed 1/2 allocation. Frozen readouts never explore.")
    p.add_argument("--credit-epoch",default="v10")
    p.add_argument("--credit-seed",type=int,default=42)
    p.add_argument("--freeze-experience",action="store_true")
    p.add_argument("--joint-feedback",action="store_true",
                   help="Compatibility option. Coevolving now compares task and policy edits together by default.")
    for option in ("memory-policy","context-policy"):
        p.add_argument("--"+option,choices=("fixed","dynamic"),default="dynamic",
                       help="Freeze or update the corresponding management rules in Coevolving")
    p.add_argument("--cache-dir",type=Path)
    p.add_argument("--simulator",default="Qwen3-32B")
    p.add_argument("--simulator-url",required=True)
    p.add_argument("--pilot",action="store_true",help="Separate smoke test with four warm logs, two events and three test questions")
    p.add_argument("--warm-only",action="store_true")
    p.add_argument("--resume-arm",choices=MODES,help="Resume one interrupted arm using the original plan and output directory")
    p.add_argument("--setup-only",action="store_true",help="Build external warm histories and select retrieval on train-dev before the simulator is ready")
    p.add_argument("--initial-only",action="store_true",help="Stop after the cold frozen observation for handoff")
    p.add_argument("--workers",type=int,default=8)
    args=p.parse_args()
    if args.credit_mode is None:
        args.credit_mode = "fixed" if args.feedback_version == "v10" else "off"
    if args.joint_feedback and args.arms != ["Coevolving"]:
        p.error("--joint-feedback requires --arms Coevolving")
    if args.feedback_version != "v7" and args.arms != ["Coevolving"]:
        p.error("--feedback-version requires --arms Coevolving")
    if (args.credit_mode!="off" or args.freeze_experience) and args.feedback_version!="v10":
        p.error("Credit controls require v10")
    if args.resume_arm and (args.resume_arm not in args.arms or load(args.work_dir/"arms.json")!=args.arms):
        p.error("The resumed arm must belong to the recorded run")
    if args.setup_only and any(a not in EXTERNAL for a in args.arms):
        p.error("--setup-only is limited to external controls")
    if args.workers<1 or len(set(args.arms))!=len(args.arms):
        p.error("Expected distinct arms and at least one readout worker")
    args.on_checkpoint=on_checkpoint
    run(args)


if __name__=="__main__":
    main()
