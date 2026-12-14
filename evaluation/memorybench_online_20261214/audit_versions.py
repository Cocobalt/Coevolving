"""Link each committed version to its creating request in a frozen base-TF bank.

A change of request is a review flag. Distinct requests may legitimately correct the same rule.
No dialogue text or request identifier leaves the database audit.
"""
import argparse
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import sqlite3


def audit(path):
    counts = Counter()
    owners = {}
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA mmap_size=268435456")
        memory = {f"m{r['id']}@{r['version']}": r for r in db.execute("SELECT * FROM memories")}
        requests = {f"e{i}": key for i, key in db.execute("SELECT id, request FROM events")}
        events = db.execute("SELECT request, body FROM events WHERE kind='refine' ORDER BY id")
        for key, body in events:
            t = json.loads(body)
            counts["events"] += 1
            counts[t["outcome"]] += 1
            counts["capacity"] += t.get("reason", "").startswith("Active memory needs")
            for change in t.get("changes", []):
                counts["scope_" + change["scope"]] += 1
                counts["target_" + change["target"]] += 1
            if t["outcome"] != "edited":
                continue
            edits = json.loads(t["steps"][-1]["output"])["edits"]
            writes = [edit for edit in edits if edit["op"] != "retire"]
            commit = t["commit"]["memory"]
            counts["retired"] += len(set(commit["retire_ids"]) & set(t["changed"]))
            # Store.patch returns new versions in upsert order, followed by retirements.
            assert len(writes) == len(commit["upserts"])
            for edit, rec, ref in zip(writes, commit["upserts"], t["changed"]):
                m = memory[ref]
                assert ref not in owners and rec["content"] == m["content"] and edit.get("ref") == rec.get("ref")
                owners[ref] = key
                counts["versions"] += 1
                sources = set(json.loads(m["sources"]))
                if m["active"]:
                    counts["active"] += 1
                    origins = {requests[r.split(":")[0]] for r in sources}
                    counts["active_multiple_requests"] += len(origins) > 1
                if "ref" not in edit:
                    counts["add"] += 1
                    continue
                prev = edit["ref"]
                old = memory[prev]
                counts["revision"] += 1
                counts["merged"] += edit["op"] == "merge"
                counts["all_previous_sources"] += set(json.loads(old["sources"])) <= sources
                if len(t["related_read"]) > 1:
                    counts["multiple"] += 1
                    counts["first_of_multiple"] += prev == t["related_read"][0]
                if owners[prev] != key:
                    counts["different_request"] += 1
                    # Online batches can sample the same train row in later rounds.
                    counts["different_row"] += owners[prev].split("/")[-2:] != key.split("/")[-2:]
                    counts["different_dataset"] += owners[prev].split("/")[-2] != key.split("/")[-2]
                    counts["unchanged_pair"] += all(m[k] == old[k] for k in ("condition", "content"))
        assert set(owners) == set(memory)
    return counts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--offline-banks", type=Path, help="Directory of per-partition base_tf banks")
    p.add_argument("--online", type=Path, help="Directory containing the domain subdirectories")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    result = {}
    for name, root, pattern in [
        ("offline", args.offline_banks, "*/*/bank.sqlite"),
        ("online_step01", args.online, "*/step_01/bank.sqlite"),
        ("online_step10", args.online, "*/step_10/bank.sqlite"),
    ]:
        if root is None:
            continue
        banks = {str(f.parent.relative_to(root)): audit(f) for f in sorted(root.glob(pattern))}
        if not banks:
            raise ValueError(f"Missing snapshots for {name}")
        total = sum(banks.values(), Counter())
        result[name] = dict(total=total, banks=banks)
        print(name, total, flush=True)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
