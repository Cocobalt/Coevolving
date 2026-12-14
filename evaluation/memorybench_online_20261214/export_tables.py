"""Export numerical evidence from local, private MManager runs. Raw traces are never copied."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import os
from pathlib import Path

DOMAINS = ("Legal", "Academic&Knowledge", "Open-Domain")
JUDGE = "29e1012f165e7e8bb42bc4c6d97a9f799db2011d"


def load(path):
    return json.loads(path.read_bytes())


def table(path, rows):
    with path.open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: int(v) if type(v) is bool else v for k, v in row.items()})


def message_id(ids, messages):
    # Each question has its own equality labels. There is no public content digest.
    key = json.dumps(messages, ensure_ascii=False, sort_keys=True)
    return ids.setdefault(key, len(ids))


def question(args, entry):
    domain, name, idx, history, group = entry
    rows, inputs, answers = [], {}, {}
    off = None
    if group and args.offline:
        p = args.offline / "outputs/base_tf" / group / "answers" / name / f"{idx}.json"
        off = load(p)["dialog"][:-1]
    for step, s in enumerate(history):
        p = args.run / "memorybench" / domain / f"step_{step:02d}"
        r = load(p / "test" / name / f"{idx}.json")
        assert not r["feedback"] and (r["dataset"], r["test_idx"], r["step"]) == (name, idx, step)
        a, = r["answers"]
        assert hashlib.sha256(a["text"].encode()).hexdigest() == s["answer_sha256"]
        if step == 0:
            initial = r["request"]
            query0 = (r["prepare"].get("plan") or {}).get("case_query")
        assert r["request"] == initial
        if off is not None:
            assert off == initial, (name, idx)
        t = r["prepare"]
        assert 0 <= s["score"] <= 1
        query = (t.get("plan") or {}).get("case_query")
        rows.append(dict(domain=domain, dataset=name, test_idx=idx, step=step, score=s["score"],
                         offline_group=group, input_id=message_id(inputs, r["first_messages"]),
                         answer_id=answers.setdefault(a["text"], len(answers)),
                         no_supplement=r["first_messages"] == initial, length=a["finish"] == "length",
                         candidate=bool(t["candidate_versions"]), read=bool(t["read_versions"]),
                         proposed=bool(t["delivery_review"]), delivered=bool(t["delivered_items"]),
                         task=bool(t["delivered_versions"]), indirect=bool(t["indirect_versions"]),
                         note=any("text" in x for x in t["delivered_items"]),
                         opened=any(x["tool"] == "open" for x in t["steps"]), noop=t["status"] == "noop",
                         query_same_as_zero=(query == query0) if query and query0 else None))
    return rows


def panel(args, jobs):
    manifest = load(Path(__file__).resolve().parents[1] / "uno_manifest.json")["groups"]
    groups = {(r["dataset"], r["test_idx"]): part for part in ("Short-Short", "Short-Long", "Long-Short")
              for r in manifest[part]["test"]}
    jobs["offline_request_match_checked"] = bool(args.offline)
    order, batches = [], []
    for d in DOMAINS:
        folder = args.run / "memorybench" / d
        plan = load(folder / "plan.json")
        ids = [tuple(x) for x in plan["test_ids"]]
        history = {key: [] for key in ids}
        info = load(folder / "read_write.json")
        for step in range(11):
            path = folder / f"step_{step:02d}"
            report = load(path / "generated.json")
            jobs["generation"][f"{d}/{step}"] = report["job"]
            for s in load(path / "verified_scores.json"):
                history[s["dataset"], s["test_idx"]].append(s)
            train = load(path / "train_counts.json") if step else {}
            changed = info["changes_per_step"].get(str(step), {})
            batches.append(dict(domain=d, step=step, n_test=len(ids), train=train.get("completed", 0),
                                answers=train.get("answers", 0), feedback=train.get("text_feedback", 0),
                                **{k: changed.get(k, 0) for k in
                                   ("edited", "keep", "no_supported_change", "failed", "capacity")}))
        for n, j in ids:
            assert len(history[n, j]) == 11
            order.append((d, n, j, history[n, j], groups.get((n, j), "")))
    assert len(order) == len({(n, i) for _, n, i, _, _ in order}) == 819
    with ThreadPoolExecutor(max_workers=16) as pool:
        rows = [row for block in pool.map(lambda item: question(args, item), order) for row in block]
    assert all(row["no_supplement"] != row["delivered"] for row in rows)
    table(args.out / "panel.csv", rows)
    table(args.out / "batches.csv", batches)
    print("online rows", len(rows), "overlap", sum(r["step"] == 0 and bool(r["offline_group"]) for r in rows))


def probes(args, jobs):
    root = args.run / "first_round"
    probe = root / "probe"
    pairs, grids, order = [], [], []
    for q in load(probe / "simple/pairs.json"):
        for arm, t in q["by"].items():
            pairs.append(dict(dataset=q["name"], test_idx=q["idx"], arm=arm, score=t["score"],
                              delivery=t["delivery"], n_refs=len(t["refs"]), gold_sent=t["gold_sent"]
                              if q["name"].startswith("Locomo-") else None, length=t["finish"] == "length"))
    for q in load(probe / "cross/pairs.json"):
        for arm, t in q["records"].items():
            loco = q["n"].startswith("Locomo-")
            grids.append(dict(dataset=q["n"], test_idx=q["j"], arm=arm, score=t["score"],
                              n_refs=len(t["refs"]), cand_gold=t["cand_gold"] if loco else None,
                              read_gold=t["read_gold"] if loco else None, length=t["finish"] == "length"))
    tested = load(root / "write/contrast/summary.json")
    for arm, records in tested["rows"].items():
        for r in records:
            order.append(dict(domain=r["domain"], sample=r["index"], arm=arm, valid=r["valid"],
                              op=r["op"], refs="|".join(r["refs"]), at_first=r["at_first"],
                              original_choice=r["original_choice"], finish=r["finish"]))
    table(args.out / "compiler.csv", pairs)
    table(args.out / "snapshots.csv", grids)
    table(args.out / "order.csv", order)
    jobs["order"] = tested["job"]
    for src in (probe, probe / "simple", probe / "cross"):
        stats = load(src / "stats.json")
        jobs[src.name] = {k: stats[k] for k in ("job", "inference", "generator", "judge", "gradejob") if k in stats}
    jobs["judge_model"] = load(probe / "stats.json")["model"]
    jobs["judge_branch"] = JUDGE
    jobs["generation_commit"] = (args.run / "frozen_commit.txt").read_text().strip()
    jobs["main_grading"] = load(args.run / "grading_status.json")["job"]
    # Only counts, never the judge prompts themselves.
    check = load(root / "protocol/judge_prompts.json")
    jobs["prompt_check"] = check["job"]
    counts = []
    for s in ("0", "1", "10"):
        for n in ("JuDGE", "LimitGen-Syn"):
            counts.append(dict(dataset=n, step=int(s), **{k: check[s][n][k] for k in ("n", "system", "user")}))
    table(args.out / "judge_inputs.csv", counts)
    print("compiler, bank/plan, order rows", len(pairs), len(grids), len(order))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--offline", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    jobs = dict(export=os.environ.get("CONNECTION_JOB_ID", "local"), generation={})
    probes(args, jobs)
    panel(args, jobs)
    (args.out / "runs.json").write_text(json.dumps(jobs, indent=2) + "\n")


if __name__ == "__main__":
    main()
