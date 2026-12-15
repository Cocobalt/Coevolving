"""On-policy MemoryBench, author domain splits, frozen batches and real Prepare receipts."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import fcntl
import hashlib
import json
import os
import random
import sys
import time
import threading

from evaluation.common import ROOT, model_arguments, Harness, index_history, save, load, write_bytes
from continual_harness import memorybench as mb
from continual_harness.storage import compact
from continual_harness.runtime import public_messages


def collect_first(h, key, row, budget):
    result=h.serve(key,mb.initial_messages(row),max_tokens=budget,frozen=True)
    assert len(result["answers"])==len(result["manager_trace"])==1
    # Never re-use temporary event IDs from this discarded read transaction.
    a=result["answers"][0]
    response={k:a[k] for k in ("text","input_tokens","output_tokens","finish")}
    return dict(request=result["dialog"][:-1], first_messages=result["messages"],
                prepare=result["manager_trace"][0],answers=[response],feedback=[])

def collect_dialog(h, key, data, row, env, record=None):
    if record is None:
        record=collect_first(h,key,row,data.max_output_len)
    dialog=list(record["request"])
    dialog.append(dict(role="assistant",content=record["answers"][0]["text"]))
    for _ in range(2):
        for attempt in range(3):
            try:
                stop,text,action=env.get_feedback(messages=dialog,data=row,dataset_instance=data)
                if not stop and not text.strip():
                    raise ValueError("Empty continuing feedback")
                break
            except (Exception,mb._UnusableJudgment):
                if attempt==2:raise
                time.sleep(1+attempt)
        record["feedback"].append(dict(terminated=stop,implicit_action=action.value,
                                       text=text or ""))
        if stop:break
        # Author on-policy.py uses chat_messages, not a new memory read for follow-ups.
        dialog.append(dict(role="user",content=text))
        reply=h.actor(dialog,data.max_output_len)
        text=reply.text or ""
        if text.lstrip().startswith("<think>"):
            text=text.partition("</think>")[2].lstrip()
        if not text.strip() or reply.finish not in ("stop","length"):
            raise ValueError("Unusable follow-up")
        record["answers"].append(dict(text=text,finish=reply.finish,input_tokens=reply.input_tokens,
                                      output_tokens=reply.output_tokens))
        dialog.append(dict(role="assistant",content=text))
    return record

def append_dialog(h,key,record):
    """Commit feedback in order. No simulation metadata or future answer enters Update."""
    def publish():
        req=record["request"]
        request=[h._event(key,m["role"],"request",m["content"]) for m in req]
        decisions=[]
        prepare=h._record_decision(key,"prepare",record["prepare"],decisions)
        state=dict(request=request,decisions=decisions,view=record["prepare"].get("delivered_items",[]),
                   supplement="",answers=[],protected=req)
        refs=[m["ref"] for m in request]
        dialog=list(req)
        stats=Counter()
        for i,a in enumerate(record["answers"]):
            delivered=record["first_messages"] if i==0 else list(dialog)
            cref=h.store.event(key,"runtime","delivered_context",compact(delivered),
                               reply_to=prepare if i==0 else None)
            reply=h._event(key,"assistant","answer",a["text"],reply_to=cref)
            h.store.bind_answer_inputs(reply["ref"],refs,"explicit")
            refs.append(reply["ref"])
            dialog.append(dict(role="assistant",content=a["text"]))
            answer=dict(a,ref=reply["ref"],context=cref,feedback=None)
            state["answers"].append(answer)
            # Preserve the actual final outcome even when there is no follow-up.
            if i>=len(record["feedback"]):
                assert i==len(record["answers"])-1
                continue
            outcome=record["feedback"][i]
            user=outcome["text"]
            action=outcome.get("implicit_action")
            body=dict(text=user,actions=[action] if action in ("like","dislike","copy") else [],
                      terminated=outcome["terminated"],env_continue=False)
            fref=h.store.event(key,"user","feedback",compact(body),reply_to=reply["ref"])
            refs.append(fref)
            answer["feedback"]=dict(body,ref=fref,reply_to=reply["ref"])
            if not outcome["terminated"]:
                dialog.append(dict(role="user",content=user))
            if i: state["view"]=[]
            h._refine(key,req,state,0)
            trace=json.loads(h.store.resolve(decisions[-1]["ref"])["text"])
            stats["updates"]+=1
            stats[trace["outcome"]]+=1
            stats["with_actual_prepare"]+=int(i==0)
            assert trace.get("feedback_ref")==fref and trace.get("answer_ref")==reply["ref"]
            for ref in trace["changed"]:
                stats["change_"+h.store.resolve(ref).get("target","task")]+=1
        return dict(stats)
    return h._once(key,[record["bank_id"],record["dataset"],record["test_idx"],record["answers"],
                       record["feedback"]],publish)

def run(args, mode):
    domain, simulator = args.domain, args.simulator
    mb_root = args.benchmark_root.resolve()
    sys.path.insert(0, str(mb_root / "code"))
    os.environ["MEMORY_BENCH_PATH"] = str(mb_root / "balanced")
    out = args.work_dir / "memorybench" / domain
    out.mkdir(parents=True,exist_ok=True)
    lock=(out/"run.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX)
    job = os.environ.get("CONNECTION_JOB_ID", "local")
    # The user simulator is separate from the evaluation judge.
    os.environ.update(EVALUATE_MODEL=simulator, EVALUATE_BASE_URL=args.simulator_url,
                      EVALUATE_API_KEY=os.environ.get("SIMULATOR_API_KEY", "local"))
    def progress(stage,step,**kw):
        info=dict(job=job,domain=domain,phase=stage,step=step,time=time.time(),**kw)
        save(out/"progress.json",info)
        print(info,flush=True)
    progress("load_split",0)
    datasets={d["dataset_name"]:mb.LocalDataset(d["dataset_name"],mb_root/"balanced",mb_root/"code")
              for d in load(mb_root/"code/configs/datasets/domain.json")[domain]}
    train=[(name,idx) for name,d in datasets.items() for idx in d.ids["train"]]
    test=[(name,idx) for name,d in datasets.items() for idx in d.ids["test"]]
    assert not (set(train)&set(test)) and len(train)==len(set(train)) and len(test)==len(set(test))
    rng=random.Random(42)
    batches=[rng.sample(train,100) for _ in range(10)]
    spec=dict(domain=domain,simulator=simulator,seed=42,steps=10,batch_size=100,round_limit=3,
              feedback="actual verbal and implicit, including terminal",update_order="sample order",n_train=len(train),n_test=len(test),
              train_ids=batches,test_ids=test)
    save(out/"plan.json",spec)
    factory=Harness(args,out,dict(protocol="memorybench_on_policy_with_terminal_feedback_v2",domain=domain,simulator=simulator))
    simulator_call=factory.client.user_simulator(args.simulator_url, simulator)
    env=mb.feedback_environment(simulator_call)
    # The DialSim feedback rule calls its own correctness judge. Keep its
    # configured sampling arguments and route it to the same local simulator.
    from src.llms import LlmFactory
    def local_judge(provider_name,config):
        options={k:v for k,v in config.items() if k in ("temperature","top_p","max_tokens")}
        def generate(messages,**kw):
            return simulator_call(messages,**{**options,**kw})
        return SimpleNamespace(generate_response=generate)
    LlmFactory.create=staticmethod(local_judge)
    start=out/"initial.sqlite"
    if not start.is_file():
        progress("preload_corpus",0,n_train=len(train),n_test=len(test))
        with factory.open() as h:
            for name,d in datasets.items():
                # The single-dataset adapter numbers sessions locally. Prefix the
                # request key so that distinct corpora can share one domain bank.
                for local_key, body in d.background():
                    key=f"{name}/{local_key}"
                    def insert():
                        h.store.event(key,"source","corpus",body)
                        return {"request_id":key}
                    h._once(key,body,insert)
            index_history(h)
            write_bytes(start,h.store.snapshot())
    runs=[(0,[])] if mode=="initial_test" else enumerate(batches,1)
    for step,sample in runs:
        folder=out/f"step_{step:02d}"
        folder.mkdir(exist_ok=True)
        bank=folder/"bank.sqlite"
        if (folder/"generated.json").is_file():
            if step:
                start=bank
            continue
        def generate(phase,entries,base,first_only=False):
            train_phase=phase=="train"
            snapshot=base.read_bytes()
            sig=hashlib.sha256(snapshot).hexdigest()
            directory=folder/("first" if first_only else phase)
            stage="locomo" if mode=="locomo" else directory.name
            directory.mkdir(exist_ok=True)
            counts=Counter()
            def path(pair):return directory/pair[0]/(str(pair[1])+".json")
            def one(h,pair):
                name,idx=pair
                p=path(pair)
                key=f"step/{step}/{phase}/{name}/{idx}"
                if p.is_file(): record=load(p)
                else:
                    data=datasets[name]
                    if train_phase and not first_only:
                        initial=folder/"first"/name/(str(idx)+".json")
                        first=load(initial) if initial.exists() else None
                        if first:
                            assert (first["key"],first["bank_id"])==(key,sig)
                        record=collect_dialog(h,key,data,data.row(idx,"online"),env,first)
                    else:record=collect_first(h,key,data.row(idx,"test"),data.max_output_len)
                    record.update(dataset=name,test_idx=idx,step=step,phase=phase,bank_id=sig,key=key)
                    save(p,record)
                assert (record["key"],record["bank_id"])==(key,sig)
                return record
            workers=min(args.workers, 32 if train_phase else 40, max(4,(48*1024**3)//len(snapshot)))
            from queue import Queue,Empty
            pending=Queue()
            for pair in entries:pending.put(pair)
            mutex=threading.Lock()
            def worker():
                with factory.open(snapshot) as h:
                    while True:
                        try:pair=pending.get_nowait()
                        except Empty:return
                        row=one(h,pair)
                        with mutex:
                            counts["completed"]+=1
                            counts["answers"]+=len(row["answers"])
                            counts["outcomes"]+=len(row["feedback"])
                            counts["text_feedback"]+=sum(bool(f["text"]) for f in row["feedback"])
                            counts["terminal_outcomes"]+=sum(f["terminated"] for f in row["feedback"])
                            counts["nonempty"]+=bool(row["prepare"].get("delivered_items"))
                            counts["prepare_failed"]+=row["prepare"]["status"]=="noop"
                            if counts["completed"]==1 or counts["completed"]%5==0:
                                progress(stage,step,total=len(entries),**counts)
            progress(stage,step,total=len(entries),completed=0,bank_id=sig)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for f in as_completed([pool.submit(worker) for _ in range(workers)]): f.result()
            assert counts["completed"]==len(entries)
            save(folder/(stage+"_counts.json"),dict(counts,bank_id=sig))
            return path
        if mode=="locomo":
            # These cases use MemoryBench's native F1 feedback rule and require
            # no LLM-based simulator. Save the dialogs for the common commit.
            cases=[p for p in sample if p[0].lower().startswith("locomo-")]
            assert domain=="Open-Domain" and step==1 and cases
            generate("train",cases,start)
            progress("locomo_ready",step,completed=len(cases))
            factory.client.http.close()
            return
        if mode=="prefetch":
            generate("train",sample,start,first_only=True)
            progress("first_ready",step,completed=len(sample))
            factory.client.http.close()
            return
        if step==0:
            # The additional baseline reads the preloaded bank, without publishing
            # test requests, responses or evaluations into any future bank.
            bank=start
        elif not bank.is_file():
            path=generate("train",sample,start)
            records=[load(path(pair)) for pair in sample]
            # A single write transaction per dialogue. No training interaction sees a
            # sibling's edits. Periodic snapshots bound recomputation on interruption.
            ckpt=folder/"partial.sqlite"
            with factory.open((ckpt if ckpt.exists() else start).read_bytes()) as h:
                changed=Counter()
                for i,r in enumerate(records,1):
                    changed.update(append_dialog(h,r["key"],r))
                    if i%10==0 or i==1:
                        progress("update",step,completed=i,**changed)
                        if i%25==0:write_bytes(ckpt,h.store.snapshot())
                assert changed["updates"]==load(folder/"train_counts.json")["outcomes"]
                index_history(h)
                save(folder/"updates.json",dict(changed))
                write_bytes(bank,h.store.snapshot())
                ckpt.unlink(missing_ok=True)
            del records
        test_path=generate("test",test,bank)
        answers=[]
        for pair in test:
            row=load(test_path(pair))
            assert not row["feedback"] and len(row["answers"])==1
            answers.append(dict(dataset=pair[0],test_idx=pair[1],response=row["answers"][0]["text"]))
        save(folder/"test_predicts.json",answers)
        save(folder/"generated.json",dict(job=job,step=step,total=len(answers),time=time.time()))
        start=bank
    if mode=="initial_test":
        progress("initial_test_ready",0,completed=len(test))
    else:
        progress("completed_generation",10)
    factory.client.http.close()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    model_arguments(parser)
    parser.add_argument("--domain", choices=["Open-Domain", "Legal", "Academic&Knowledge"], required=True)
    parser.add_argument("--benchmark-root", type=Path, default=ROOT / "benchmarks/MemoryBench")
    parser.add_argument("--simulator-url", required=True)
    parser.add_argument("--simulator", default="Qwen3-32B")
    parser.add_argument("--workers", type=int, default=40)
    parser.add_argument("--phase", choices=["both", "initial_test", "full", "prefetch", "locomo"], default="both")
    parser.set_defaults(read_policy="base_tf", model_revision="1211")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    for mode in (("initial_test", "full") if args.phase == "both" else (args.phase,)):
        run(args, mode)


if __name__ == "__main__":
    main()
