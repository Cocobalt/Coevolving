"""Run one of the three evaluated MemoryBench partitions with single-dataset or mixed banks."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
from pathlib import Path
import random

from .common import (BASE_MODES, BASE_PROTOCOL, SCOPED_MODES, SCOPED_PROTOCOL, EVOLUTION_PROTOCOL, Harness, ROOT,
                     index_history, load, model_arguments, save, write_bytes)
from .memorybench_scoped_20261215.cache import actor_profile, manager_profile, frozen
from continual_harness import memorybench as mb

PARTITIONS = ("Short-Short", "Short-Long", "Long-Short")
MANIFEST = Path(__file__).with_name("uno_manifest.json")


def key(row):
    return f"{row['dataset']}/{row['test_idx']}"


def bank_splits(spec, scope):
    if scope == "mixed":
        yield "mixed", spec["train"], spec["test"]
    else:
        for name in spec["datasets"]:
            train = [row for row in spec["train"] if row["dataset"] == name]
            random.Random(42).shuffle(train)
            yield name, train, [row for row in spec["test"] if row["dataset"] == name]


def frozen_bank(factory, directory, train, data):
    bank = directory / "bank.sqlite"
    if not bank.exists():
        with factory.open(path=directory / "ingest.sqlite") as harness:
            done = [r[0] for r in harness.store.db.execute("SELECT key FROM requests ORDER BY rowid")]
            if done != ["train/" + key(row) for row in train[:len(done)]]:
                raise ValueError("Training checkpoint is not a prefix of this bank's ordered history")
            for entry in train[len(done):]:
                name = entry["dataset"]
                row = data[name].row(entry["test_idx"], "shared-log")
                mb.shared_log(harness, name, row, key="train/" + key(entry))
            index_history(harness)
            write_bytes(bank, harness.store.snapshot())
        # The published bank contains the entire committed training prefix and its indexes.
        (directory / "ingest.sqlite").unlink()
    return bank.read_bytes()


def read_bank(factory, snapshot, test, data, spec, args, out):
    fingerprint = hashlib.sha256(snapshot).hexdigest()
    def path(entry):
        return out / "answers" / (key(entry) + ".json")
    pending = []
    for entry in test:
        if not path(entry).exists():
            pending.append(entry)
            continue
        old = load(path(entry))
        if (key(old) != key(entry) or old["bank_sha256"] != fingerprint or
                old["read_policy"] != args.read_policy or not old["first_response"].strip()):
            raise ValueError(f"Incompatible prior readout for {key(entry)}")

    cached = args.read_policy in SCOPED_MODES or getattr(args, "cache_frozen", False)
    if cached:
        profiles = actor_profile(args), manager_profile(args)
    def shard(entries):
        with factory.open(snapshot, feedback_gate=args.read_policy == "feedback") as harness:
            for entry in entries:
                name = entry["dataset"]
                row = data[name].row(entry["test_idx"], "test")
                query, prompt = "test/" + key(entry), mb.initial_messages(row)
                budget = spec["datasets"][name]["uno_init_max_tokens"]
                if cached:
                    result = frozen(harness, query, prompt, budget, args.work_dir/"frozen_answers", *profiles)
                else:
                    result = harness.serve(query, prompt, frozen=True, max_tokens=budget)
                if len(result["answers"]) != 1 or not result["first_response"].strip():
                    raise ValueError(f"Incomplete first answer for {key(entry)}")
                save(path(entry), dict(entry, bank_sha256=fingerprint, read_policy=args.read_policy, **result))

    if pending:
        count = min(args.workers, len(pending))
        with ThreadPoolExecutor(max_workers=count) as pool:
            list(pool.map(shard, [pending[i::count] for i in range(count)]))


def run(args):
    spec = load(args.manifest)["groups"][args.group]
    manifest_hash = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    data = {name: mb.LocalDataset(name, args.data_root, args.benchmark_code) for name in spec["datasets"]}
    for name, ds in data.items():
        for split in ("train", "test"):
            ordered = [r["test_idx"] for r in spec[split] if r["dataset"] == name]
            if ds.ids[split] != ordered:
                raise ValueError(f"Unexpected MemoryBench data release for {split}/{name}")
    base = args.work_dir / args.bank_scope / args.group
    if getattr(args, "collect_decisions", False):
        # A bank or answer cached without raw calls cannot supply a decision trace.
        base = base / "decision_capture"
    if args.read_policy == "coevolution":
        base = base / EVOLUTION_PROTOCOL / f"memory-{args.memory_policy}_context-{args.context_policy}"
    elif args.read_policy in BASE_MODES:
        protocol = SCOPED_PROTOCOL if args.read_policy in SCOPED_MODES else BASE_PROTOCOL
        base = base / protocol / args.read_policy
    out = base / args.read_policy
    for bank_id, train, test in bank_splits(spec, args.bank_scope):
        directory = base / "banks" / bank_id
        directory.mkdir(parents=True, exist_ok=True)
        stream = dict(group=args.group, scope=args.bank_scope, bank=bank_id, manifest=manifest_hash,
                      train_seed=42 if args.bank_scope == "single" else None)
        with (directory / "run.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            factory = Harness(args, directory, stream)
            try:
                snapshot = frozen_bank(factory, directory, train, data)
                read_bank(factory, snapshot, test, data, spec, args, out)
            finally:
                factory.client.http.close()
    answers = []
    for entry in spec["test"]:
        answer = load(out / "answers" / (key(entry) + ".json"))
        answers.append(dict(entry, response=answer["first_response"]))
    save(out / "predict.json", answers)
    print(f"{len(answers)} frozen first answers: {out / 'predict.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    model_arguments(parser)
    parser.add_argument("--group", choices=PARTITIONS, required=True)
    parser.add_argument("--bank-scope", choices=("single", "mixed"), required=True)
    parser.add_argument("--read-policy", choices=("open", "feedback", "coevolution", *BASE_MODES), required=True)
    parser.add_argument("--cache-frozen", action="store_true")
    parser.add_argument("--template-revision", default="native")
    parser.add_argument("--collect-decisions", action="store_true",
                        help="Record Manager inputs, schemas and outputs in the training bank and frozen answers")
    parser.add_argument("--memory-policy", choices=("fixed","dynamic"))
    parser.add_argument("--context-policy", choices=("fixed","dynamic"))
    parser.add_argument("--data-root", type=Path, default=ROOT / "benchmarks/MemoryBench/balanced")
    parser.add_argument("--benchmark-code", type=Path, default=ROOT / "benchmarks/MemoryBench/code")
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.read_policy == "coevolution" and (args.memory_policy is None or args.context_policy is None):
        parser.error("Choose both management-policy states for the four-arm comparison")
    if args.read_policy != "coevolution" and (args.memory_policy or args.context_policy):
        parser.error("Management-policy states apply to --read-policy coevolution")
    if args.workers < 1:
        parser.error("--workers must be positive")
    run(args)


if __name__ == "__main__":
    main()
