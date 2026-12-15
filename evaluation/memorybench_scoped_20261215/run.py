"""A/B/C over a common warm log, one first answer per subsequent online request."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

from evaluation.common import Harness, ROOT, model_arguments, index_history, load, save, write_bytes
from .cache import actor_profile, manager_profile, frozen, digest
from continual_harness import Feedback
from continual_harness import memorybench as mb

ARMS = dict(A="scoped_cases", B="scoped_frozen", C="scoped_tf")


def simulator(args, factory):
    call = factory.client.user_simulator(args.simulator_url, args.simulator)
    env = mb.feedback_environment(call)
    from src.llms import LlmFactory
    def local_judge(provider_name, config):
        cfg = {k:v for k,v in config.items() if k in ("temperature","top_p","max_tokens")}
        return SimpleNamespace(generate_response=lambda messages, **kw: call(messages, **{**cfg, **kw}))
    LlmFactory.create = staticmethod(local_judge)
    return env


def active(h):
    return [dict(r) for r in h.store.db.execute("SELECT * FROM memories WHERE active ORDER BY id")]


def online(h, key, data, row, env):
    def receive(dialog):
        stop, text, action = env.get_feedback(messages=dialog, data=row, dataset_instance=data)
        value = getattr(action, "value", action)
        if not stop and not (text or "").strip():
            raise ValueError("Empty continuation from simulator")
        return Feedback(text or "", (value,) if value in ("like","dislike","copy") else (),
                        not stop, terminated=bool(stop))
    result = h.serve(key, mb.initial_messages(row), receive, max_tokens=data.max_output_len)
    assert len(result["answers"]) == 1
    return result


def stats(h, results):
    counts = Counter()
    for r in results:
        counts["requests"] += 1
        for decision in r["decisions"]:
            t = json.loads(h.store.resolve(decision["ref"])["text"])
            counts.update(t["usage"])
            counts["outcome_"+t.get("outcome", t["status"])] += 1
            counts["failed"] += int(t["status"] == "noop")
            if t["role"] == "refine":
                counts["feedback"] += int(bool(t.get("feedback_ref")))
                if t.get("feedback_ref"):
                    fb = json.loads(h.store.resolve(t["feedback_ref"])["text"])
                    counts["terminal"] += int(fb.get("terminated") is True)
                    counts["terminal_text"] += int(fb.get("terminated") is True and bool(fb.get("text")))
                counts["capacity_rejections"] += int("Active memory needs" in t.get("reason",""))
                counts.update(t.get("actual_operations", []))
        for a in r.get("answers", []):
            counts.update(actor_calls=1, actor_in=a["input_tokens"], actor_out=a["output_tokens"])
    return dict(counts)


def run(args):
    root = args.work_dir
    base = args.benchmark_root.resolve()
    sys.path.insert(0, str(base / "code"))
    os.environ["MEMORY_BENCH_PATH"] = str(base / "balanced")
    sources = {name:mb.LocalDataset(name, base/"balanced", base/"code") for name in args.datasets}
    train = [(n,i) for n,d in sources.items() for i in d.ids["train"]]
    test = [(n,i) for n,d in sources.items() for i in d.ids["test"]]
    # Stream order and panel are fixed before looking at any answers or outcomes.
    import random
    rng = random.Random(args.seed)
    rng.shuffle(train)
    rng.shuffle(test)
    end = args.warm + args.steps * args.batch
    if end > len(train) or args.warm < 1 or min(args.batch,args.steps) < 1:
        raise ValueError("A disjoint warm prefix and at least one complete batch are required")
    panel = test[:args.panel] if args.panel else test
    if not panel or set(panel).intersection(train):
        raise ValueError("Invalid held-out panel")
    profile = actor_profile(args)
    plan = dict(protocol="scoped-v1", mode=args.mode, simulator=args.simulator if args.mode=="online" else None,
                steps=args.steps, batch=args.batch, seed=args.seed, warm=train[:args.warm],
                service=train[args.warm:end], panel=panel, actor_profile=profile,
                primary="mean_over_questions_of_mean_post_checkpoint_C_minus_B", updates="sequential")
    manager = manager_profile(args)
    old_run = args.replay_from
    if old_run:
        if old_run.resolve() == root.resolve() or digest(load(old_run/"plan.json")) != digest(plan):
            raise ValueError("Use a separate output with identical service, deployment and panel settings")
        original = load(old_run/"settings.json")
        if original["manager"] != args.manager_model or original["embedding"] != args.embedding_model:
            raise ValueError("Snapshot models changed")
    args.read_policy = "scoped_tf"
    factory = Harness(args, root, dict(plan=digest(plan)))
    save(root/"plan.json", plan)
    env = simulator(args, factory) if args.mode == "online" and not old_run else None
    bank_root = old_run or root
    save(root/"readout.json",dict(prepare_cache=manager, reused_service=old_run.name if old_run else None))
    initial = bank_root/"warm.sqlite"
    if old_run and not initial.exists():
        raise ValueError("Missing initial snapshot")
    if not initial.exists():
        with factory.open() as h:
            for name,d in sources.items():
                for k,body in d.background():
                    h.store.event(name+"/"+k, "source", "corpus", body)
            logs = [mb.shared_log(h,n,sources[n].row(i,"shared-log"),key=f"warm/{n}/{i}")
                    for n,i in train[:args.warm]]
            index_history(h)
            records = active(h)
            save(root/"warm.json", dict(stats=stats(h,logs), active=len(records),
                request_local=sum(bool(json.loads(r["binding"])["local"]) for r in records)))
            write_bytes(initial, h.store.snapshot())
    warm = load(bank_root/"warm.json")
    if old_run:
        save(root/"warm.json",warm)
    arms = list(ARMS) if warm["active"] else ["A","C"]
    print("M0", warm, "arms", arms, flush=True)
    save(root/"arms.json", arms)
    # All three start from identical bytes. A cannot retrieve, open or edit any rule.
    # Arm and phase are part of the request signature. Never consult future snapshots.
    def evaluate(arm, t, snapshot, folder):
        def one(pair):
            n,i = pair
            out = folder/"test"/n/(str(i)+".json")
            if not out.exists():
                with factory.open(snapshot) as h:
                    h.manager.base_harness = ARMS[arm]
                    d = sources[n]
                    r = frozen(h,f"test/{n}/{i}",mb.initial_messages(d.row(i,"test")),d.max_output_len,
                               bank_root/"frozen_answers", profile, manager)
                    save(out,r)
            r = load(out)
            a, = r["answers"]
            tr, = r["manager_trace"]
            return (dict(dataset=n,test_idx=i,response=a["text"]), dict(**tr["usage"],
                actor_calls=1, actor_in=a["input_tokens"], actor_out=a["output_tokens"],
                physical_manager=sum(not m["hit"] for m in r["cache"]["manager"]),
                physical_actor=int(not r["cache"]["hit"]), delivered=int(bool(tr["delivered_items"])),
                delivered_task=int(bool(tr["delivered_versions"])), failed=int(tr["status"]!="accepted")))
        with ThreadPoolExecutor(args.workers) as pool:
            results = list(pool.map(one, panel))
        counts = Counter()
        for _,cost in results:
            counts.update(cost)
        save(folder/"test_predicts.json", [r for r,_ in results])
        save(folder/"test_usage.json",dict(counts))
        print(arm, t, "test", dict(counts), flush=True)

    def advance(arm, t):
        folder = root/"memorybench"/arm/f"step_{t:02d}"
        if (folder/"test_usage.json").exists():
            return
        old = initial if t <= 1 else folder.parent/f"step_{t-1:02d}"/"bank.sqlite"
        path = folder/"bank.sqlite" if t else initial
        if old_run and t:
            directory = old_run/"memorybench"/arm/f"step_{t:02d}"
            save(folder/"service_usage.json",load(directory/"service_usage.json"))
            path = directory/"bank.sqlite"
            if not path.is_file():
                raise ValueError("Missing service snapshot")
        if not path.exists():
            with factory.open(old.read_bytes()) as h:
                h.manager.base_harness = ARMS[arm]
                before = active(h)
                rows = []
                for n,i in train[args.warm+(t-1)*args.batch:args.warm+t*args.batch]:
                    key = f"service/{n}/{i}"
                    d = sources[n]
                    if args.mode == "online":
                        row = online(h,key,d,d.row(i,"online"),env)
                    else:
                        row = mb.shared_log(h,n,d.row(i,"shared-log"),key=key)
                    rows.append(row)
                    save(folder/"service"/n/(str(i)+".json"),row)
                if arm != "C" and active(h) != before:  # includes support and scope
                    raise AssertionError("Frozen memory changed")
                index_history(h)
                result = dict(stats=stats(h,rows), active=len(active(h)), usage=h.store.memory_usage())
                save(folder/"service_usage.json",result)
                write_bytes(path,h.store.snapshot())
                print(arm,t,"service",result,flush=True)
        evaluate(arm, t, path.read_bytes(), folder)

    for t in range(args.steps+1):
        with ThreadPoolExecutor(len(arms)) as pool:
            list(pool.map(lambda a: advance(a,t),arms))
    factory.client.http.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    model_arguments(p)
    p.add_argument("--datasets",nargs="+",required=True)
    p.add_argument("--replay-from",type=Path,help="Reuse the exact service snapshots with a fresh readout")
    p.add_argument("--mode",choices=("fixed","online"),required=True)
    p.add_argument("--benchmark-root",type=Path,default=ROOT/"benchmarks/MemoryBench")
    p.add_argument("--simulator-url")
    p.add_argument("--simulator", default="Qwen3-32B")
    p.add_argument("--template-revision",required=True)
    p.add_argument("--warm",type=int,default=8)
    p.add_argument("--batch",type=int,default=4)
    p.add_argument("--steps",type=int,default=2)
    p.add_argument("--panel",type=int,default=0)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--workers",type=int,default=4)
    args=p.parse_args()
    if args.mode=="online" and not args.simulator_url and not args.replay_from:
        p.error("Online service needs an independent feedback simulator")
    run(args)


if __name__=="__main__":
    main()
