"""Lock the published event order without importing scores, old feedback or old decisions."""
import argparse
import csv
from collections import defaultdict
import random
from pathlib import Path

from evaluation.common import load, save
from evaluation.memorybench_scoped_20261215.cache import digest
from continual_harness import memorybench as mb

HERE = Path(__file__).resolve().parent.parent
STREAM = HERE / "memorybench_transfer_20261215/data/services.csv"
TEST = HERE / "memorybench_online_20261214/data/panel.csv"


def material(messages, corpus_id=None):
    """Conservative observable material proxy. Never inspect gold metadata or answers."""
    if corpus_id:
        return "corpus/"+corpus_id
    parts = [" ".join(p.split()).casefold() for x in messages if x["role"]=="user"
             for p in x["content"].split("\n") if p.strip()]
    text = max(parts,key=len,default="")
    # Match the substantive passage when it appears with different short questions.
    return digest(text if len(text)>=500 else parts)


def events(service, panel):
    flows, panels = defaultdict(list), defaultdict(list)
    with service.open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            flows[r["domain"]].append((int(r["position"]),r["dataset"],int(r["train_idx"])))
    with panel.open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if int(r["step"])==0:
                panels[r["domain"]].append((r["dataset"],int(r["test_idx"])))
    if len(flows)!=3 or flows.keys()!=panels.keys():
        raise ValueError("Expected three matched service domains")
    train, test = set(), []
    for domain, entries in flows.items():
        entries.sort()
        if [k for k,_,_ in entries] != list(range(1,1001)):
            raise ValueError("Missing or duplicate service position in "+domain)
        train.update((n,i) for _,n,i in entries)
        test.extend(panels[domain])
    if len(train)!=2024 or len(test)!=819 or len(set(test))!=819 or train.intersection(test):
        raise ValueError("Unexpected service repeats or test overlap")
    return flows,panels


def build(args):
    if args.seven_arms and (args.warm or args.dev):
        raise ValueError("--seven-arms requires --warm 0 --dev 0")
    flows, panels = events(args.service,args.panel)
    bench=args.benchmark_root.resolve()
    for domain in sorted(flows):
        sequence,panel = flows[domain],panels[domain]
        names = sorted({n for _,n,i in sequence}|{n for n,i in panel})
        sources={n:mb.LocalDataset(n,bench/"balanced",bench/"code") for n in names}
        corpus = [n for n,d in sources.items() if next(d.background(),None) is not None]
        def identify(n,i):
            return material(mb.initial_messages(sources[n].row(i,"test")),n if n in corpus else None)
        used={(n,i) for _,n,i in sequence}
        if any(sources[n].location[i][0]!="train" for n,i in used):
            raise ValueError("Nontraining service event")
        if set(panel)!={(n,i) for n,d in sources.items() for i in d.ids["test"]}:
            raise ValueError("Panel must exhaust the locked domain")
        mids={(n,i):identify(n,i) for n,i in sorted(used|set(panel))}
        seen=set(mids.values())
        cold = args.warm == args.dev == 0
        spare=[] if cold else [(n,i) for n,d in sources.items() for i in d.ids["train"] if (n,i) not in used]
        rng=random.Random(args.seed)
        rng.shuffle(spare)
        sample=[]
        for n,i in spare:
            mid=identify(n,i)
            if mid in seen:
                continue
            seen.add(mid)
            mids[n,i]=mid
            sample.append((n,i))
            if len(sample)==args.warm+args.dev:
                break
        if len(sample)!=args.warm+args.dev:
            raise ValueError("Insufficient independent training material for "+domain)
        plan=dict(protocol="feedback_induction_v1",domain=domain,steps=5,batch=200,
                  datasets=names,corpus=corpus,warm=sample[:args.warm],retrieval_dev=sample[args.warm:],
                  service=sequence,panel=panel,material={f"{n}/{i}":v for (n,i),v in mids.items()},
                  seed=args.seed,primary="mean_by_question_of_five_post_checkpoint_C_minus_B",
                  interval="paired_trajectory_resample_by_observable_material",
                  material_proxy="public corpus or longest public paragraph >=500 characters, else normalized user text")
        if cold:
            plan.update(protocol="cold_feedback_induction_v2",
                        primary="mean_by_question_of_five_post_checkpoint_C_minus_A",
                        arms=["Vanilla","RAG","AutoSkill","A","C"],
                        static_only_vanilla=True, sparse_weight=1.0)
            if args.seven_arms:
                # The original cold run expanded the five-arm plan before launch.
                plan["arms"] = ["Vanilla", "A", "C", "RAG", "AutoSkill", "Coevolving", "MemRSI"]
        out=args.output/domain/"plan.json"
        if out.exists() and digest(load(out))!=digest(plan):
            raise ValueError("Plan already locked")
        save(out,plan)
        print(domain,"warm",len(plan["warm"]),"dev",len(plan["retrieval_dev"]),
              "service",len(sequence),"unique",len(used),"panel",len(panel),"corpus",len(corpus),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--benchmark-root",type=Path,required=True)
    p.add_argument("--service",type=Path,default=STREAM)
    p.add_argument("--panel",type=Path,default=TEST)
    p.add_argument("--warm",type=int,default=64)
    p.add_argument("--dev",type=int,default=24)
    p.add_argument("--seven-arms", action="store_true",
                   help="Include Coevolving and training-free MemRSI in the cold start manifest")
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--output",type=Path,required=True)
    build(p.parse_args())
