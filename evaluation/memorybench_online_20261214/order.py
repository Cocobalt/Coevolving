"""Reconstruct the first batch's cross-request revisions. Vary display order, never commit."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import json
from pathlib import Path
import random
import sqlite3
from types import SimpleNamespace

from jsonschema import Draft202012Validator

from evaluation.common import load, model_arguments, save, TokenCounter
from continual_harness import ContinualTF, Limits, Store
from continual_harness.base_update import RECONCILE, _edit_schema
from continual_harness.clients import Endpoints
from continual_harness.runtime import CURRENT_POLICY
from continual_harness.storage import compact


def candidates(db):
    """One first-answer feedback, one change, one successful edit, no retry, several choices."""
    owners, active, eligible, seen = {}, {}, [], set()
    for key, body in db.execute("SELECT request, body FROM events WHERE kind='refine' ORDER BY id"):
        t = json.loads(body)
        first = key not in seen
        seen.add(key)
        if t["outcome"] != "edited":
            continue
        patch = t["commit"]["memory"]
        upserts = patch["upserts"]
        if (first and len(t["related_read"]) >= 2 and len(t["changed"]) == len(t["changes"]) == 1
                and len(upserts) == 1 and "ref" in upserts[0] and owners[upserts[0]["ref"]] != key
                and sum(s["tool"] == "reconcile" for s in t["steps"]) == 1):
            assert all(ref in active.values() for ref in t["related_read"])
            eligible.append((key, t, list(active.values())))
        for ref in t["changed"][:len(upserts)]:
            active[ref.split("@")[0]] = ref
            owners[ref] = key
        for ref in t["changed"][len(upserts):]:
            del active[ref.split("@")[0]]
    return eligible


def reconstruct(folder, store, key, trace, active):
    db = store.db
    counter = store.counter
    observed = {}

    def capture(request_id, role, obs, view, supplement, decisions, **kwargs):
        observed.update(obs)
        return view, supplement

    limits = Limits(answers=1)
    manager = SimpleNamespace(policy_evolution=True, visible_policy_targets=["context_policy", "memory_policy"])
    harness = SimpleNamespace(store=store, limits=limits, policy_version=CURRENT_POLICY,
                              manager=manager, _decision=capture)
    req = [dict(ref=f"e{i}", role=role, text=text) for i, role, text in db.execute(
        "SELECT id, role, body FROM events WHERE request=? AND kind='request' ORDER BY id", (key,))]
    ar, fr = trace["answer_ref"], trace["feedback_ref"]
    answer, feedback = store.resolve(ar), store.resolve(fr)
    n, idx = key.split("/")[-2:]
    r = load(folder / "train" / n / f"{idx}.json")
    first = dict(ref=ar, context=answer["reply_to"], text=answer["text"], finish=r["answers"][0]["finish"],
                 feedback=dict(json.loads(feedback["text"]), ref=fr, reply_to=ar))
    state = dict(answers=[first], request=req, view=r["prepare"]["delivered_items"], supplement="", decisions=[])
    ContinualTF._refine(harness, key, None, state, 0)

    def item(ref):
        return {k: v for k, v in store.resolve(ref).items() if k in ("ref", "condition", "content", "sources")}

    old = {m: item(m) for m in trace["related_read"]}
    changes = {"c1": trace["changes"][0]}
    assert counter.count(compact(list(old.values()))) == trace["usage"]["read_tokens"]
    assert not trace["policy_pages"] and trace["steps"][0]["tool"] == "interpret"
    cap = limits.output - trace["steps"][0]["output_tokens"]
    budget = dict(tools=limits.tools - trace["usage"]["tool_calls"],
                  read=limits.read - trace["usage"]["read_tokens"], output=cap, this_call=cap)
    payload = dict(interaction=observed, changes=changes, policies=[], complete_task_versions=list(old.values()),
                   omitted_matches=len(trace["related_candidates"]) - len(old),
                   free_memory_tokens=limits.memory - counter.count(compact([item(m) for m in active])),
                   budget=budget)
    schema = _edit_schema(SimpleNamespace(cycle=SimpleNamespace(adoptable={})), changes, old)
    step = trace["steps"][-1]
    original, = json.loads(step["output"])["edits"]
    assert original["op"] == "update"
    return dict(domain=folder.parent.name, key=key, payload=payload, schema=schema, original=original,
                original_tokens=step["input_tokens"])


def examples(folder, counter):
    with closing(sqlite3.connect((folder / "bank.sqlite").resolve().as_uri() + "?mode=ro&immutable=1",
                                 uri=True)) as db:
        # Read-only view. Do not create tables or fit indices during diagnosis.
        db.row_factory = sqlite3.Row
        store = Store.__new__(Store)
        store.db, store.counter = db, counter
        pool = candidates(db)
        print(folder.parent.name, "eligible", len(pool), flush=True)
        return [reconstruct(folder, store, *v) for v in random.Random(42).sample(pool, 8)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    model_arguments(parser)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--inputs-only", action="store_true")
    args = parser.parse_args()
    counter = TokenCounter(args.manager_tokenizer)
    rows = [r for bank in sorted((args.work_dir / "memorybench").glob("*/step_01"))
            for r in examples(bank, counter)]
    assert len(rows) == 24
    save(args.output / "inputs.json", rows)
    if args.inputs_only:
        return
    api = Endpoints(args.output / "calls.jsonl")
    models = {"4": api.chat(args.manager_url, args.manager_model, manager=True),
              "9": api.chat(args.actor_url, args.actor_model, manager=True)}

    def call(task):
        i, arm = task
        r = rows[i]
        payload = dict(r["payload"])
        if arm.endswith("reverse"):
            payload["complete_task_versions"] = payload["complete_task_versions"][::-1]
        msg = [dict(role="system", content=RECONCILE), dict(role="user", content=compact(payload))]
        a = models[arm[0]](msg, payload["budget"]["this_call"], response_schema=r["schema"])
        valid = a.finish == "stop" and Draft202012Validator(r["schema"]).is_valid(json.loads(a.text))
        edits = json.loads(a.text)["edits"] if valid else []
        op = "failed" if not valid else "keep" if not edits else edits[0]["op"] if len(edits) == 1 else "multi"
        refs = [e["ref"] for e in edits if "ref" in e]
        first = payload["complete_task_versions"][0]["ref"]
        result = dict(arm=arm, index=i, domain=r["domain"], valid=valid, finish=a.finish, op=op, refs=refs,
                      aligned=a.input_tokens == r["original_tokens"], at_first=bool(refs and refs[0] == first),
                      original_choice=op == "update" and refs == [r["original"]["ref"]])
        save(args.output / f"{arm}_{i:02}.json", dict(result, text=a.text))
        return result

    by_arm = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for order in ("original", "reverse"):
            tasks = [(i, m + "_" + order) for i in range(len(rows)) for m in models]
            for r in pool.map(call, tasks):
                by_arm.setdefault(r["arm"], []).append(r)
    save(args.output / "summary.json", dict(rows=by_arm))
    for arm, records in by_arm.items():
        print(arm, Counter(r["op"] for r in records))
    api.http.close()


if __name__ == "__main__":
    main()
