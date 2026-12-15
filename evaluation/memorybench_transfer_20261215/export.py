"""Produce text-free tables from the archived 2026-12-15 audit on a compute node.

Only the numeric projection is shared. All input files remain in the private workspace.
For the public reproduction see summarize.py, which requires no original log access.
"""
import argparse
import csv
import json
from pathlib import Path

from features import THEMES, cue

def load(path):
    return json.loads(path.read_bytes())


def write_csv(folder, name, rows):
    with (folder / name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: int(v) if isinstance(v, bool) else v for k, v in row.items()})


def events(trace):
    return {ref.split(":")[0] for item in trace["delivered_items"]
            for ref in ([item["ref"]] if "ref" in item else item["sources"])}


def emit(source, regrade, dest):
    dest.mkdir(parents=True, exist_ok=True)
    load_stage = lambda key: load(source / (key + ".json"))
    lifetime = load_stage("lifetime")
    recurrence = load_stage("recurrence")
    alignment = load_stage("alignment")
    service, versions, matches = [], [], []
    for path in sorted(source.glob("*_services.json")):
        bank = path.name.removesuffix("_services.json")
        z = load(path)
        requests, feedback, memories = z["requests"], z["fb"], z["mem"]
        texts = {}
        seen, active, retired = set(), {}, {}
        # Identity, scope of text equality and version validity are all bank-local.
        for key, q in requests.items():
            refs = events(q["t"])
            history = {z["refs"][a][0] for a in refs if a in z["refs"] and z["refs"][a][1] != "corpus"}
            same = any((requests[r]["n"], requests[r]["k"]) == (q["n"], q["k"]) for r in history)
            updates = [feedback[ref] for ref in q["feedback"]]
            service.append(dict(domain=bank, position=q["index"]+1, batch=q["s"], group=(q["s"]+1)//2,
                                dataset=q["n"], train_idx=q["k"], updates=len(updates),
                                edits=sum(w["outcome"]=="edited" for w in updates),
                                capacity=sum(bool(w["cap"]) for w in updates), history=bool(history),
                                same_row=same, direct=bool(q["t"]["delivered_versions"])))
            for w in updates:
                for v in w["retired"]:
                    assert active.pop(v.split("@")[0]) == v
                    retired[v] = q["s"]
                for v in w["m"]:
                    mid = v.split("@")[0]
                    if mid in active:
                        retired[active[mid]] = q["s"]
                    active[mid] = v
            identity = (q["n"], q["k"])
            if identity not in seen and q["n"] in THEMES and updates:
                w = updates[0]
                if cue(q["n"], w["text"]):
                    matches.append((bank, q, w))
            seen.add(identity)
        for v, m in memories.items():
            q = requests[m["owner"]]
            assert bool(m["active"]) == (v not in retired)
            text_class = texts.setdefault((m["condition"], m["content"]), len(texts)+1)
            versions.append(dict(domain=bank, batch=q["s"], position=q["index"]+1, dataset=q["n"],
                                 train_idx=q["k"], feedback_ref=m["f"], memory_id=m["id"],
                                 version=m["version"], text_class=text_class, sources=len(m["sources"]),
                                 inactive_from=retired.get(v, 11)))

    recurring = []
    for bank, q, w in matches:
        name = q["n"]
        t = q["t"]
        idx = q["k"]
        earlier = [(r, f) for b, r, f in matches if b==bank and r["n"]==name and r["s"]<q["s"]]
        refs = {f["ref"] for _, f in earlier}
        read = {v.split(":")[0] for v in t["read_refs"]}
        mark = next(v for v in alignment["markers"].get(name, []) if v["k"]==idx) if name!="LimitGen-Syn" else {}
        recurring.append(dict(domain=bank, dataset=name, train_idx=idx, batch=q["s"], ref=w["ref"],
                              previous=bool(earlier), previous_group=any((r["s"]-1)//2 < (q["s"]-1)//2 for r,_ in earlier),
                              prior_feedback_read=bool(refs & read), any_material=bool(t["delivered_items"]),
                              input_clue=mark.get("marker",""), reference_clue=mark.get("reference","")))
    reviewed = []
    for query in load_stage("delivered"):
        reviewed.append(dict(dataset=query["dataset"], test_idx=query["k"], batch=query["s"],
                             refs=" ".join(query["fs"]), source_written=query["written"],
                             indirect=query["indirect"], exact_version=query["same_version"]))
    review_sample = load_stage("sample_trace")
    sample_rows = [{k:q[k] for k in ("id","n","src","source_first","test","different","same_case",
                                         "wrote","body","survives","candidate","opened","read_f","delivery")}
                   for q in review_sample]
    rubric_rows = [{k:q[k] for k in ("idx","cat","eligible","wrote","keep_cue","survives","candidate","read",
                                     "orig_read","case","descendant_read","task","original_or_descendant")}
                   for q in alignment["limit"]["rows"]]
    graded = load(regrade)
    assert graded["profile"]["model"] == "Qwen3.5-27B" and graded["slots"] == 1500
    scores = [dict(run=run, dataset=x["dataset"], test_idx=x["test_idx"], score=x["score"])
              for run, records in graded["rows"].items() for x in records if x["upstream_regraded"]]
    for name, rows in [("services",service), ("versions",versions), ("recurring",recurring),
                       ("feedback_deliveries",reviewed), ("nearest",sample_rows), ("limitgen",rubric_rows),
                       ("qwen27_full_prompt",scores)]:
        write_csv(dest, name+".csv", rows)
    counts = load_stage("chain")
    recent = load_stage("recent")
    # No prompts, free-form explanations, answer text, raw sources or judge credentials.
    detail = dict(jobs={key:load_stage(key)["job"] for key in
                       ("chain","lifetime","summary","alignment","recurrence","recent","markers")},
                  supervision=counts["updates"], prompt_only_retry=counts["template"],
                  current_test=recent["test"], latest_example=recent["rows"],
                  lex=counts["lexeval"], cue_counts=load_stage("markers")["counts"],
                  previous_rule_or_link=lifetime["carry"], old_arms=counts["tests"],
                  old_trace=load_stage("summary")["proposals"], match_summary=alignment["limit"]["summary"],
                  five_groups=counts["rounds"], qwen_judge_job=graded["job"], qwen_unique=graded["distinct"],
                  sampled_matches={k:v["counts"] for k,v in recurrence["results"].items()},
                  m69={ref:{k:row[k] for k in ("key","f","unchanged","prior_is_first","old_pair_in_body",
                                               "old_names_in_interaction","new_sources")}
                       for ref,row in lifetime["path"].items()})
    (dest/"counts.json").write_text(json.dumps(detail, indent=2, ensure_ascii=False)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path)
    parser.add_argument("qwen_regrade", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    emit(args.audit, args.qwen_regrade, args.output)
