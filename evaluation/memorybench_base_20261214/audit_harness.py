"""Audit base_tf snapshots and frozen answers without exporting conversation text."""
import argparse
from collections import Counter
from contextlib import closing
import csv
import json
from pathlib import Path
import re
import sqlite3


TARGETS = ("task", "memory_policy", "context_policy")
VERSION = re.compile(r"m\d+@\d+")


def audit_bank(path):
    counts = Counter({f"{stage}_{t}": 0 for t in TARGETS for stage in ("proposed", "versions")})
    changed_histories = set()
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        db.execute("PRAGMA mmap_size=134217728")
        counts["histories"] = db.execute("SELECT count(*) FROM requests").fetchone()[0]
        for target, n in db.execute("SELECT target, count(*) FROM memories GROUP BY target"):
            counts[f"versions_{target}"] = n
        for request, body in db.execute("SELECT request, body FROM events WHERE role='manager' AND kind='refine'"):
            trace = json.loads(body)
            if trace.get("base_harness") != "base_tf":
                raise ValueError(f"Expected a base_tf snapshot in {path}")
            counts["updates"] += 1
            counts["with_feedback_ref"] += bool(trace.get("feedback_ref"))
            counts["outcome_" + trace["outcome"]] += 1
            if trace["changed"]:
                changed_histories.add(request)
            for step in trace["steps"]:
                if step["tool"] != "interpret":
                    continue
                counts["interpret_calls"] += 1
                # Count from the raw model output, before scope and citation checks.
                try:
                    changes = json.loads(step["output"])["changes"]
                    targets = [item["target"] for item in changes]
                except (ValueError, KeyError, TypeError):
                    counts["unparseable_interpret"] += 1
                    continue
                counts["parsed_interpret"] += 1
                counts["nonempty_interpret"] += bool(targets)
                for target in targets:
                    counts[f"proposed_{target}"] += 1
    counts["histories_changed"] = len(changed_histories)
    return counts


def audit_answer(path):
    row = json.loads(path.read_bytes())
    trace, = row["manager_trace"]
    if trace.get("base_harness") != "base_tf":
        raise ValueError(f"Expected a base_tf answer in {path}")
    items = [review["item"] for review in trace["delivery_review"]]
    proposed = any(VERSION.fullmatch(ref) for item in items
                   for ref in ([item["ref"]] if "ref" in item else item["sources"]))
    flags = dict(candidate=bool(trace["candidate_versions"]), read=bool(trace["read_versions"]),
                 proposed=proposed, approved=bool(trace["approved_versions"]),
                 delivered=bool(trace["delivered_versions"]),
                 same_source_only=bool(trace["indirect_versions"]) and not trace["delivered_versions"],
                 nonempty=bool(trace["delivered_items"]), failed=trace["status"] == "noop")
    return (row["dataset"], row["test_idx"]), {k: int(v) for k, v in flags.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--banks", nargs="+", type=Path, required=True, help="Frozen bank.sqlite files")
    parser.add_argument("--answers", nargs="+", type=Path, required=True, help="Frozen answers/ directories")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    per_dataset, flags = {}, {}
    for path in sorted(args.banks):
        name = path.parent.name
        if name in per_dataset:
            raise ValueError(f"Duplicate bank for {name}")
        per_dataset[name] = audit_bank(path)
    for root in args.answers:
        for path in sorted(root.glob("*/*.json")):
            key, values = audit_answer(path)
            if key in flags:
                raise ValueError(f"Duplicate answer for {key}")
            flags[key] = values
            counts = per_dataset[key[0]]
            counts["questions"] += 1
            counts.update({"questions_" + k: v for k, v in values.items()})
    if not flags or any(not c["questions"] for c in per_dataset.values()):
        raise ValueError("Expected answers for every bank")
    totals = Counter()
    for counts in per_dataset.values():
        totals.update(counts)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "read_flags.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["dataset", "test_idx", *next(iter(flags.values()))])
        for key in sorted(flags):
            writer.writerow([*key, *flags[key].values()])
    result = dict(total=totals, datasets=per_dataset)
    (args.output / "audit.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(totals, sort_keys=True))


if __name__ == "__main__":
    main()
