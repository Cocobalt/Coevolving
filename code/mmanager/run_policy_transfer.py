"""Compare management-policy arms and isolate each policy on a shared task bank."""
import argparse
from contextlib import closing
from itertools import product
import json
from pathlib import Path
import sys

sys.path.insert(1, str(Path(__file__).resolve().parents[1]))
from coevolving_memory.model import TokenCounter
from continual_harness import Limits, MManager, Store
from continual_harness.clients import Endpoints


def ingest(harness, key, entry):
    roles = ("user", "assistant", "user")
    messages = [dict(role=role, content=text) for role, text in zip(roles, entry, strict=True)]
    return harness.ingest_dialog(key, messages, initial_count=1)


def score(harness, questions):
    results = []
    for index, item in enumerate(questions):
        prompt = [dict(role="user", content=item["q"])]
        row = harness.serve(f"eval/{index}", prompt, frozen=True, max_tokens=128)
        answer = row["first_response"].strip()
        results.append(dict(expected=item["answer"], answer=answer,
                            correct=answer.casefold() == item["answer"].casefold(),
                            messages=row["messages"], trace=row["manager_trace"]))
    return results


def inventory(store):
    return [dict(row) for row in store.db.execute(
        "SELECT id,version,active,target,condition,content,sources FROM memories ORDER BY id,version")]


def updates(store, key):
    rows = store.db.execute("SELECT body FROM events WHERE request=? AND kind='refine' ORDER BY id", (key,))
    return [json.loads(row[0]) for row in rows]


def index_evidence(store):
    with store.transaction():
        for target in ("source", "memory"):
            store.index_vectors(target, primary_evidence=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stream", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    for role in ("manager", "actor", "embedding"):
        parser.add_argument(f"--{role}-url", required=True)
    for role in ("manager", "actor"):
        parser.add_argument(f"--{role}-tokenizer", required=True)
    args = parser.parse_args()
    data = json.loads(args.stream.read_bytes())
    out = args.work_dir
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        parser.error("Use an empty run directory for an independent probe")
    summary = {}

    def save(name, value):
        (out / (name + ".json")).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")

    def report(name, rows, **details):
        save(name, dict(rows=rows, **details))
        summary[name] = [int(row["correct"]) for row in rows]
        save("summary", summary)
        print(name, summary[name], flush=True)

    manager_tokens = TokenCounter(args.manager_tokenizer)
    actor_tokens = TokenCounter(args.actor_tokenizer)
    client = Endpoints(out / "calls.jsonl")
    with closing(client.http):
        manager = client.chat(args.manager_url, "Qwen3.5-4B", manager=True)
        actor = client.chat(args.actor_url, "Qwen3.5-9B", decode=dict(temperature=.1, top_p=.95, top_k=20, seed=42))
        embed = client.embeddings(args.embedding_url, "Qwen3-Embedding-0.6B")

        def harness(store, memory="fixed", context="fixed", visible=None):
            return MManager(store, manager, actor, actor_tokens, policy_evolution=True, limits=Limits(answers=1),
                            memory_policy=memory, context_policy=context, visible_policy_targets=visible)

        for memory, context in product(("fixed", "dynamic"), repeat=2):
            store = Store(":memory:", manager_tokens, embed)
            with closing(store.db):
                learner = harness(store, memory, context)
                traces = []
                for index, log in enumerate(data["induction"]):
                    key = f"h/{index}"
                    ingest(learner, key, log)
                    traces.extend(updates(store, key))
                index_evidence(store)
                arm = f"{memory}-{context}"
                (out / (arm + ".sqlite")).write_bytes(store.snapshot())
                report(arm, score(learner, data["context_probes"]), inventory=inventory(store), updates=traces)

        snapshot = (out / "dynamic-dynamic.sqlite").read_bytes()
        for use_new in (False, True):
            store = Store.from_snapshot(snapshot, manager_tokens, embed)
            with closing(store.db):
                reader = harness(store, visible=("context_policy",) if use_new else ())
                report(f"context-{int(use_new)}", score(reader, data["context_probes"]))

            store = Store.from_snapshot(snapshot, manager_tokens, embed)
            with closing(store.db):
                learner = harness(store, visible=("memory_policy",) if use_new else ())
                ingest(learner, "new-log", data["next_log"])
                index_evidence(store)
                reader = harness(store, visible=())
                report(f"memory-{int(use_new)}", score(reader, data["future_probes"]),
                       inventory=inventory(store), updates=updates(store, "new-log"))


if __name__ == "__main__":
    main()
