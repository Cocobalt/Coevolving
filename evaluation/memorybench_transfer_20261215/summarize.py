"""Recompute the public transfer audit. Standard library only. No model calls."""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"


def table(name):
    with (DATA / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def counts(rows, *fields):
    return {k: sum(int(row[k]) for row in rows) for k in fields}


def service_groups(rows, reference):
    seen = set()
    totals = defaultdict(Counter)
    batches = Counter()
    for row in rows:
        domain, position, batch = row["domain"], int(row["position"]), int(row["batch"])
        g = int(row["group"])
        assert (batch-1)*100 < position <= batch*100 and g == (batch+1)//2
        batches[domain, g] += 1
        key = domain, row["dataset"], row["train_idx"]
        totals[g].update(n=1, first=int(key not in seen), feedbacks=int(row["updates"]),
                         changes=int(row["edits"]), capacity=int(row["capacity"]))
        seen.add(key)
    assert len(batches)==15 and set(batches.values())=={200}
    print("Service requests, distinct rows, repeats", len(rows), len(seen), len(rows)-len(seen))
    print("Service delivery", counts(rows, "history", "same_row", "direct"))
    for g, row in sorted(totals.items()):
        assert all(reference[str(g)][k] == n for k,n in row.items())
        print("Group", g, dict(row))


def version_counts(rows, reference):
    # Assign equal text_class iff the exact (condition, content) pair is identical in this bank.
    # A superseded version is no longer active at the end of inactive_from.
    old, at_end = {}, defaultdict(dict)
    for r in rows:
        key = r["domain"], r["memory_id"]
        for t in range(int(r["batch"]), int(r["inactive_from"])):
            assert key not in at_end[t]
            at_end[t][key] = r
    live = {t:{(r["domain"],r["text_class"]) for r in group.values()} for t,group in at_end.items()}
    stats = Counter()
    for r in rows:
        domain, mid = r["domain"], r["memory_id"]
        k = domain, mid
        step = int(r["batch"])
        prev = old.get(k)
        assert int(r["version"]) == (int(prev["version"])+1 if prev else 1)
        same = prev and r["text_class"] == prev["text_class"]
        if prev:
            other = (r["dataset"],r["train_idx"]) != (prev["dataset"],prev["train_idx"])
            stats.update(revisions=1, different_row=other, other_dataset=r["dataset"]!=prev["dataset"],
                         unchanged=same, unchanged_other=same and other)
        if not same:
            text = (domain, r["text_class"])
            survived = text in live[step]
            at_pair = text in live[step+step%2]
            successor = at_end[step].get(k)
            stats.update(body=1, visible=survived, absent=not survived, visible_at_pair=at_pair)
            if not survived and successor:
                other_ds = successor["dataset"] != r["dataset"]
                stats.update(replaced_other=other_ds or successor["train_idx"] != r["train_idx"],
                             replaced_other_dataset=other_ds)
        old[k] = r
        if domain=="Academic&Knowledge" and mid=="69" and 7 <= int(r["version"]) <= 9:
            print("m69@"+r["version"], r["dataset"], r["train_idx"], r["feedback_ref"],
                  "text class",r["text_class"],"sources",r["sources"])
    for g in range(1, 6):
        assert len(at_end[g*2]) == reference[str(g)]["active_at_end"]
    print("Version counts",len(rows),dict(stats))
    return stats


def readout(evidence):
    offline = table("../../memorybench_base_20261214/read_flags.csv")
    print("Offline",len(offline),counts(offline,"candidate","read","proposed","delivered","nonempty"))
    panel = table("../../memorybench_online_20261214/data/panel.csv")
    post = [r for r in panel if r["step"]!="0"]
    report = counts(post,"candidate","read","task","indirect","delivered")
    assert len(post) == 8190 and report["read"] == evidence["old_trace"]["read_task"]
    print("Online after initial readout",len(post),report)
    keyed = {(r["dataset"], r["test_idx"], r["step"]):r for r in panel}
    for r in table("feedback_deliveries.csv"):
        k = r["dataset"],r["test_idx"]
        observed = keyed[*k, r["batch"]]
        assert observed["indirect"]==r["indirect"]
        if r["indirect"]=="1":
            first = keyed[*k, "0"]
            scores = [float(keyed[*k,str(t)]["score"]) for t in range(11)
                      if keyed[*k,str(t)]["input_id"]==first["input_id"]]
            print("Shared source",k,r["batch"],first["score"],observed["score"],
                  "range of identical initial input",min(scores),max(scores))
    # The two affected datasets are reported separately, never patched into a mixed-judge mean.
    affected = {"JuDGE", "LimitGen-Syn"}
    local = table("qwen27_full_prompt.csv")
    assert len(local)==1500 and all(r["dataset"] in affected for r in local)
    for t in range(0,11,2):
        ds = [float(r["score"]) for r in panel if r["step"]==str(t) and r["dataset"] not in affected]
        q = [float(r["score"]) for r in local if r["run"]==f"online/{t:02d}"]
        assert len(ds)==719 and len(q)==100
        print("Step",t,"DeepSeek 719",round(mean(ds),5),"Qwen 100",round(mean(q),5))


def main():
    evidence = json.loads((DATA/"counts.json").read_bytes())
    service_groups(table("services.csv"),evidence["five_groups"])
    version_counts(table("versions.csv"),evidence["five_groups"])
    readout(evidence)
    rows = table("recurring.csv")
    for name in sorted({r["dataset"] for r in rows}):
        part = [r for r in rows if r["dataset"]==name]
        print(name, len(part),counts(part,"previous","previous_group","prior_feedback_read","any_material"))
    print("LimitGen", counts(table("limitgen.csv"),"eligible","wrote","keep_cue","survives","read",
                             "orig_read","case","task","original_or_descendant"))
    print("Nearest",counts(table("nearest.csv"),"wrote","body","survives","candidate","opened","read_f","delivery"))
    print("Scoped readout",evidence["current_test"])


if __name__=="__main__":
    main()
