#!/usr/bin/env python3
"""Run the 2026-12-07 paper's frozen MManager Prepare/Refine harness."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, ExitStack
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
import sqlite3
import sys
import tempfile

# The shared model and artifact utilities live next to the MManager project.
CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(1, str(CODE_DIR))

from coevolving_memory.model import TokenCounter
from coevolving_memory.paths import artifact_path
from continual_harness import ContinualTF, Feedback, Limits, Store
from continual_harness.clients import Endpoints
from continual_harness.coevolution import PROTOCOL as EVOLUTION_PROTOCOL
from continual_harness.base_harness import MODES, PROTOCOL as BASE_PROTOCOL, SCOPED_MODES, SCOPED_PROTOCOL
from continual_harness.base_harness import FEEDBACK, feedback_protocol
from continual_harness.policy import CURRENT_POLICY, POLICY_VERSIONS
from continual_harness import memorybench as mb
from continual_harness.storage import compact

ROOT = CODE_DIR.parent
BENCH = ROOT / "benchmarks" / "MemoryBench"


def positive_count(value):
    try:
        count = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected a positive integer") from exc
    if count < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return count


class ServiceParser(argparse.ArgumentParser):
    def parse_args(self, args=None, namespace=None):
        options = super().parse_args(args, namespace)
        if options.command == "export":
            return options
        if options.feedback_version == "v10" and not options.base_harness:
            options.base_harness = FEEDBACK
        if options.credit_mode is None:
            options.credit_mode = "frozen" if options.feedback_version == "v10" else "off"
        if options.feedback_batch < 2:
            self.error("--feedback-batch must be at least 2")
        if options.joint_feedback and options.base_harness != FEEDBACK:
            self.error("--joint-feedback requires --base-harness " + FEEDBACK)
        if options.actor_rendering == "method-checks" and options.base_harness != FEEDBACK:
            self.error("--actor-rendering method-checks requires --base-harness " + FEEDBACK)
        options.feedback_review = {"v8.1":"usage", "v8.2":"revision", "v8.3":"operation",
                                   "v8.5":"joint", "v9":"scope", "v9.1":"grounded",
                                   "v9.2":"demand", "v9.3":"focus", "v9.4":"edit",
                                   "v9.5":"trigger", "v9.5.1":"amend",
                                   "v9.6":"task_goal", "v9.7":"task_evidence", "v10":"v10"}.get(options.feedback_version)
        if (options.credit_mode != "off" or options.freeze_experience) and options.feedback_review != "v10":
            self.error("--credit-mode requires --feedback-version v10")
        if options.feedback_version == "v8" or options.feedback_review:
            if options.base_harness != FEEDBACK or options.actor_rendering != "evidence":
                self.error("Feedback versions supply their own rendering and require --base-harness " + FEEDBACK)
            options.actor_rendering = "project"
        if options.trusted_user_scope and (not options.base_harness or options.command != "stream"):
            self.error("--trusted-user-scope is for isolated single-user base-harness streams")
        if options.base_harness:
            if options.policy_evolution or (options.base_harness != FEEDBACK and (options.memory_policy or options.context_policy)):
                self.error("Use --base-harness alone to select a matched base protocol")
            options.policy_evolution = True
            if options.base_harness in SCOPED_MODES and options.base_harness != FEEDBACK:
                options.memory_policy = options.context_policy = "fixed"
        if options.policy_evolution:
            if options.policy_version != CURRENT_POLICY:
                self.error("--policy-evolution requires the current MManager policy")
            if options.actor_rendering not in ("evidence", "method-checks", "project"):
                self.error("--policy-evolution requires --actor-rendering evidence")
            if options.feedback_gate or options.max_answers not in (None, 1) or options.refine_retrieval == "optional":
                self.error("--policy-evolution uses --no-feedback-gate --max-answers 1 --refine-retrieval memory-first")
            options.feedback_gate = False
            options.max_answers = 1
            options.refine_retrieval = "memory-first"
            options.memory_policy = options.memory_policy or "dynamic"
            options.context_policy = options.context_policy or "dynamic"
        else:
            if options.memory_policy or options.context_policy:
                self.error("--memory-policy and --context-policy require --policy-evolution")
            if options.feedback_gate is None:
                options.feedback_gate = True
            options.max_answers = options.max_answers or Limits().answers
            options.refine_retrieval = options.refine_retrieval or "optional"
        return options


def parser(default_policy="legacy-v1"):
    p = ServiceParser(description="MManager continual service and public-history ingestion")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--work-dir", required=True, type=artifact_path, help="Persistent state and model usage directory")
    common.add_argument("--policy-version", choices=POLICY_VERSIONS, default=default_policy,
                        help="Frozen manager policy and action interface")
    common.add_argument("--manager-url", required=True, help="OpenAI-compatible /v1 endpoint")
    common.add_argument("--actor-url", required=True)
    common.add_argument("--embedding-url", required=True)
    common.add_argument("--prepare-retrieval", choices=("dual", "single"), default="dual",
                        help="Initial candidate coverage for the current MManager policy")
    common.add_argument("--refine-retrieval", choices=("optional", "memory-first"),
                        help="Optionally search existing memory before a Refine with no visible active version")
    common.add_argument("--max-answers", type=positive_count,
                        help="Maximum answers per live request; 1 still receives feedback and runs terminal Refine")
    common.add_argument("--actor-rendering", choices=("evidence", "legacy", "method-checks"), default="evidence",
                        help="Actor layout. With the feedback harness, method-checks presents methods as optional checks.")
    common.add_argument("--policy-evolution", action="store_true",
                        help="Use one formal answer, memory-first Update and feedback-driven management policies")
    common.add_argument("--base-harness", choices=MODES, help="Feedback cases with or without persistent edits")
    common.add_argument("--credit-mode", choices=("off", "induction", "success", "fixed", "adaptive", "frozen"),
                        help="v10 defaults to frozen value. Use fixed or adaptive only in a controlled simulation.")
    common.add_argument("--freeze-experience", action="store_true",
                        help="Archive actual feedback without revising facts or policies. Independent of value updates.")
    common.add_argument("--credit-seed", type=int, default=42)
    common.add_argument("--credit-epoch", default="v10")
    common.add_argument("--feedback-version", choices=("v7", "v8", "v8.1", "v8.2", "v8.3", "v8.5", "v9", "v9.1", "v9.2", "v9.3", "v9.4", "v9.5", "v9.5.1", "v9.6", "v9.7", "v10"), default="v7",
                        help="v8 projects shared operations. v8.1 reviews value with history. "
                             "v8.2 revises an independent decision. v8.3 retrieves cases by operation. "
                             "v8.5 revisits supporting evidence and checks applicability after compression. "
                             "v9 reviews each check separately. v9.1 verifies one proposed operation against "
                             "feedback and binds its application to retained evidence after selecting passages. "
                             "v9.2 isolates the feedback signal and identifies an unmet need before method selection. "
                             "v9.3 preserves the current request and selects a conditional method alongside evidence. "
                             "v9.4 lets management policies revise a decision without supplying task text. "
                             "v9.5 checks their scope against the current source before showing choices. "
                             "v9.5.1 allows restoring grounded text and reconsidering read material. "
                             "v9.6 selects methods against an independent task reading. "
                             "v9.7 uses feedback-derived requirements during selection and revisits actual uses. "
                             "v10 freezes a blind context, then values one optional evidence edit.")
    common.add_argument("--feedback-batch", type=positive_count, default=Limits().feedback_batch,
                        help="Accumulate this many eligible feedback events before inducing shared methods")
    common.add_argument("--joint-feedback", action="store_true",
                        help="Compatibility option. The feedback harness now always compares task and policy edits together.")
    common.add_argument("--trusted-user-scope", action="store_true",
                        help="Only use when all requests in this isolated stream belong to the same verified user")
    common.add_argument("--memory-policy", choices=("fixed", "dynamic"),
                        help="Fix or update the write strategy during policy evolution (default: dynamic)")
    common.add_argument("--context-policy", choices=("fixed", "dynamic"),
                        help="Fix or update the context strategy during policy evolution (default: dynamic)")
    common.add_argument("--feedback-gate", action=argparse.BooleanOptionalAction,
                        help="Verify proposed memory against user feedback before current MManager delivers it")
    common.add_argument("--manager-model", default="Qwen3.5-4B")
    common.add_argument("--actor-model", default="Qwen3.5-9B" if default_policy == CURRENT_POLICY else "Qwen3.5-27B")
    common.add_argument("--collect-decisions", action="store_true",
                        help="Archive training samples from committed December 8 decisions in the stream database")
    common.add_argument("--embedding-model", default="Qwen3-Embedding-0.6B")
    common.add_argument("--manager-tokenizer", type=Path)
    common.add_argument("--actor-tokenizer", type=Path)
    common.add_argument("--model-revision", default="", help="Deployment revision if a model name is reused")
    sub = p.add_subparsers(dest="command", required=True)
    export = sub.add_parser("export", help="Export recorded manager decisions from one stream database as JSONL")
    export.add_argument("--state", type=Path, required=True)
    export.add_argument("--output", type=artifact_path, required=True)
    stream = sub.add_parser("stream", parents=[common], help="Consume public JSONL history, dialog or ask operations")
    stream.add_argument("--input", type=Path, help="Default: stdin")
    stream.add_argument("--actor-max-tokens", type=int, default=4096)
    bench = sub.add_parser("memorybench", parents=[common], help="Sequential online or shared-log adaptation")
    bench.add_argument("--mode", required=True, choices=["online", "shared-log"])
    bench.add_argument("--dataset", required=True, help="One official dataset configuration per stream")
    bench.add_argument("--data-root", type=Path, default=BENCH / "balanced")
    bench.add_argument("--manifest", type=Path, help='Single-dataset {"train":[IDs],"test":[IDs]}; '
                       'the December 8 policy defaults to the full official splits when omitted')
    bench.add_argument("--seed", type=int, default=42)
    bench.add_argument("--readout-workers", type=int, default=1,
                       help="Independent frozen-test readers per checkpoint")
    bench.add_argument("--feedback-url", help="Required for online language feedback")
    bench.add_argument("--feedback-model", default="Qwen3.5-27B")
    persona = sub.add_parser("persona", parents=[common], help="Build one linked text history and answer public queries")
    persona.add_argument("--persona-id", required=True)
    persona.add_argument("--history-file", required=True, type=Path)
    persona.add_argument("--prefix-messages", type=int, help="Only ingest the given chronological prefix")
    persona.add_argument("--input", type=Path, help="Public query JSONL, including pre-permuted MCQ options if applicable")
    persona.add_argument("--actor-max-tokens", type=int, default=4096)
    return p


def atomic_file(path, writer):
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        temp = Path(folder) / path.name
        writer(temp)
        temp.replace(path)


def checkpoint(store, path):
    def backup(dest):
        with closing(sqlite3.connect(str(dest))) as clone:
            store.db.backup(clone)
    atomic_file(path, backup)


def manifest_ids(split_ids, supplied, split):
    allowed = set(split_ids)
    ids = list(supplied)
    if len(set(ids)) != len(ids) or not set(ids).issubset(allowed):
        raise ValueError(f"Duplicate or out-of-split {split} IDs in manifest")
    return ids


def run_benchmark(args, dataset, train, test, open_harness, simulator):
    import math
    run_dir = args.work_dir
    readout_dir = run_dir
    read_protocol = None
    if args.policy_version == CURRENT_POLICY:
        read_protocol = {"revision": "20261211-feedback" if args.feedback_gate else "20261210",
                         "retrieval": args.prepare_retrieval,
                         "rendering": args.actor_rendering}
        if args.policy_evolution:
            read_protocol.update(revision=EVOLUTION_PROTOCOL, memory_policy=args.memory_policy,
                                 context_policy=args.context_policy)
            readout_dir = run_dir / "readout" / f"memory-{args.memory_policy}_context-{args.context_policy}"
            if args.base_harness:
                revision = SCOPED_PROTOCOL if args.base_harness in SCOPED_MODES else BASE_PROTOCOL
                if args.base_harness == FEEDBACK:
                    revision = feedback_protocol(args.joint_feedback, args.actor_rendering, review=args.feedback_review)
                read_protocol.update(revision=revision, base_harness=args.base_harness)
                readout_dir = run_dir / "readout" / revision / args.base_harness
                if args.base_harness == FEEDBACK:
                    readout_dir /= f"memory-{args.memory_policy}_context-{args.context_policy}"
    identity = {"dataset": args.dataset, "mode": args.mode, "data": str(args.data_root.resolve()),
                "seed": args.seed, "train": train, "test": test,
                "feedback_model": args.feedback_model if args.mode == "online" else None}
    if args.mode == "online" and args.policy_version == CURRENT_POLICY and args.feedback_gate:
        identity["feedback_gate"] = True
    with open_harness(run_dir / "state.sqlite", identity) as harness:
        mb.load_background(harness, dataset)
        markers = {math.ceil(i * len(train) / 4) for i in range(5)} if args.mode == "online" else {len(train)}
        completed = [row[0] for row in harness.store.db.execute(
            "SELECT key FROM requests WHERE key LIKE 'train/%' ORDER BY rowid")]
        if completed != ["train/" + str(i) for i in train[:len(completed)]]:
            raise ValueError("Existing state does not match the requested adaptation order")
        for position in range(len(completed), len(train) + 1):
            if position in markers:
                dest = run_dir / f"after-{position}.sqlite"
                if not dest.exists():
                    checkpoint(harness.store, dest)
            if position == len(train):
                break
            row = dataset.row(train[position], args.mode)
            if simulator is None:
                mb.shared_log(harness, args.dataset, row)
            else:
                mb.online_request(harness, dataset, row, simulator)
    for position in sorted(markers):
        path = run_dir / f"after-{position}.sqlite"
        if not path.is_file():
            raise ValueError(f"Missing original checkpoint {path}")
        if not test:
            continue
        def predict(dest):
            with open_harness(path, identity) as frozen, dest.open("w", encoding="utf-8") as output:
                # Build deterministic indexes from the frozen archive once, before any test input.
                with frozen.store.transaction():
                    for target in ("source", "memory"):
                        frozen.store.index_vectors(target, primary_evidence=frozen.policy_version == CURRENT_POLICY)
                def read(reader, idx):
                    row = dataset.row(idx, "test")
                    result = {"dataset": args.dataset, "test_idx": idx, **mb.readout(reader, dataset, row)}
                    if read_protocol is not None:
                        result["read_protocol"] = read_protocol
                    return compact(result)
                workers = min(args.readout_workers, len(test))
                if workers < 1:
                    raise ValueError("--readout-workers must be positive")
                if workers == 1:
                    for idx in test:
                        output.write(read(frozen, idx) + "\n")
                    return
                def independent_reads(ids):
                    with closing(sqlite3.connect(str(path))) as source, open_harness(":memory:", identity) as reader:
                        source.backup(reader.store.db)
                        return {idx: read(reader, idx) for idx in ids}
                chunks = [test[i::workers] for i in range(workers)]
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    by_id = {idx: value for shard in pool.map(independent_reads, chunks) for idx, value in shard.items()}
                for idx in test:
                    output.write(by_id[idx] + "\n")
        readout_dir.mkdir(parents=True, exist_ok=True)
        output = readout_dir / f"predictions-after-{position}.jsonl"
        if read_protocol is not None and output.exists():
            # Preserve historical predictions and keep paired reads of the same bank distinct.
            with output.open(encoding="utf-8") as existing:
                first = next(existing, "")
            if not first or json.loads(first).get("read_protocol") != read_protocol:
                suffix = "-".join(read_protocol.values())
                output = readout_dir / f"predictions-after-{position}-{suffix}.jsonl"
        if not output.exists():
            atomic_file(output, predict)


def persona_messages(path):
    data = json.loads(path.read_text())
    if isinstance(data, dict):
        if "conversations" in data:
            data = data["conversations"]
        else:
            candidates = [v.get("conversations") if isinstance(v, dict) else v for v in data.values()]
            histories = [v for v in candidates if isinstance(v, list) and all(
                isinstance(m, dict) and "role" in m and "content" in m for m in v)]
            if len(histories) == 1:
                data = histories[0]
    if not isinstance(data, list):
        raise ValueError("Expected the linked text history file containing conversation messages")
    return data


def run_stream(args, harness, src):
    for line in src:
        if not line.strip():
            continue
        row = json.loads(line)
        op = "ask" if args.command == "persona" else row["op"]
        if op == "ask":
            result = harness.serve(str(row["id"]), row["messages"], max_tokens=args.actor_max_tokens, frozen=True)
        elif op == "serve":
            def receive(dialog):
                key = str(row["id"])
                print(compact({"id": key, "await_feedback": True, "answer": dialog[-1]["content"]}), flush=True)
                line = src.readline()
                if not line:
                    raise EOFError("Resume this request and supply a feedback or close event")
                event = json.loads(line)
                if str(event.get("id")) != key or event.get("op") not in ("feedback", "close"):
                    raise ValueError("Expected feedback or close for the displayed request ID")
                if event["op"] == "close":
                    return None
                return Feedback(event.get("text", ""), tuple(event.get("actions", [])),
                                event.get("can_continue", False))
            result = harness.serve(str(row["id"]), row["messages"], receive if row.get("interactive") else None,
                                   max_tokens=args.actor_max_tokens)
        elif op == "delayed_feedback":
            result = harness.receive_delayed_feedback(str(row["id"]), row["answer_ref"], Feedback(
                row.get("text", ""), tuple(row.get("actions", [])), row.get("can_continue", False)))
        elif op == "history":
            result = harness.ingest_history(str(row["id"]), row["messages"])
        elif op == "dialog":
            actions = mb.native_actions(row.get("implicit_feedback", []))
            result = harness.ingest_dialog(str(row["id"]), row["messages"], actions, initial_count=row.get("initial_count"),
                                           feedback_protocol=row.get("feedback_protocol"))
        else:
            raise ValueError(f"Unknown public stream operation {op}")
        print(compact(result), flush=True)


def export_decisions(state, output):
    if output.resolve() == state.resolve():
        raise ValueError("The exported JSONL must have a different path from the stream database")
    with closing(sqlite3.connect(state.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='decision_samples'").fetchone():
            raise ValueError("This state has no recorded manager calls; enable --collect-decisions during service")
        output.parent.mkdir(parents=True, exist_ok=True)
        def write(path):
            with path.open("w", encoding="utf-8") as stream:
                rows = db.execute("""
                    SELECT s.sample, c.body, a.body, f.kind, f.body
                    FROM decision_samples s
                    LEFT JOIN events c ON c.reply_to = 'e' || s.event_id AND c.kind='delivered_context'
                    LEFT JOIN events a ON a.reply_to = 'e' || c.id AND a.kind='answer'
                    LEFT JOIN events f ON f.id = (
                        SELECT outcome.id FROM events outcome WHERE outcome.reply_to = 'e' || a.id
                          AND outcome.kind IN ('feedback','closed_without_feedback')
                        ORDER BY (outcome.kind='feedback') DESC, outcome.id LIMIT 1)
                    ORDER BY s.event_id
                """)
                for sample, context, answer, event_kind, body in rows:
                    row = json.loads(sample)
                    row["subsequent_answer"] = None if context is None else {
                        "messages": json.loads(context), "answer": answer, "feedback_event": event_kind,
                        "feedback": json.loads(body) if event_kind == "feedback" else None}
                    stream.write(compact(row) + "\n")
        atomic_file(output, write)


def main(default_policy="legacy-v1"):
    from contextlib import contextmanager
    argument_parser = parser(default_policy)
    args = argument_parser.parse_args()
    if args.command == "export":
        export_decisions(args.state, args.output)
        return
    if args.refine_retrieval != "optional" and args.policy_version != CURRENT_POLICY:
        argument_parser.error("--refine-retrieval memory-first requires the current MManager policy")
    args.work_dir.mkdir(parents=True, exist_ok=True)
    manager_path = (args.manager_tokenizer or ROOT.parent / "models" / args.manager_model).resolve()
    actor_path = (args.actor_tokenizer or ROOT.parent / "models" / args.actor_model).resolve()
    manager_counter = TokenCounter(manager_path)
    actor_counter = TokenCounter(actor_path)
    limits = Limits(answers=args.max_answers, feedback_batch=args.feedback_batch)
    clients = Endpoints(args.work_dir / "calls.jsonl")
    harness_tag = {"legacy-v1": "continual-tf-20261207", "grounded-v2": "continual-tf-grounded-v2",
                   CURRENT_POLICY: "continual-1208"}[args.policy_version]
    config = {"harness": harness_tag, "manager": args.manager_model, "actor": args.actor_model,
              "embedding": args.embedding_model, "revision": args.model_revision, "limits": asdict(limits),
              "manager_tokenizer": str(manager_path), "actor_tokenizer": str(actor_path)}
    # The historical default keeps its original identity. An opt-in writer must
    # not resume a bank created by a different Refine protocol.
    if args.refine_retrieval != "optional":
        config["refine_retrieval"] = args.refine_retrieval
    strategy = {}
    if args.policy_evolution:
        strategy = dict(policy_evolution=True, memory_policy=args.memory_policy, context_policy=args.context_policy)
        if args.base_harness:
            strategy.update(base_harness=args.base_harness, trusted_user_scope=args.trusted_user_scope)
        revision = SCOPED_PROTOCOL if args.base_harness in SCOPED_MODES else BASE_PROTOCOL
        if args.base_harness == FEEDBACK:
            revision = feedback_protocol(args.joint_feedback, args.actor_rendering, review=args.feedback_review)
        if args.feedback_review == "v10":
            strategy.update(credit_epoch=args.credit_epoch, credit_seed=args.credit_seed,
                            credit_mode=args.credit_mode, freeze_experience=args.freeze_experience)
        config.update(strategy, evolution_protocol=revision if args.base_harness else EVOLUTION_PROTOCOL)

    @contextmanager
    def open_harness(path, stream):
        store = Store(path, manager_counter, clients.embeddings(args.embedding_url, args.embedding_model),
                      identity={**config, "stream": stream})
        with closing(store.db):
            harness = ContinualTF(store, clients.chat(args.manager_url, args.manager_model, manager=True),
                                  clients.chat(args.actor_url, args.actor_model), actor_counter,
                                  limits=limits, policy_version=args.policy_version,
                                  collect_decisions=args.collect_decisions, actor_rendering=args.actor_rendering,
                                  feedback_review=args.feedback_review,
                                  **strategy)
            if args.policy_version == CURRENT_POLICY:
                harness.manager.prepare_retrieval = args.prepare_retrieval
                harness.manager.refine_retrieval = args.refine_retrieval
                harness.manager.feedback_gate = args.feedback_gate
            yield harness

    with ExitStack() as stack:
        stack.callback(clients.http.close)
        if args.command == "memorybench":
            sys.path.insert(0, str(BENCH / "code"))
            dataset = mb.LocalDataset(args.dataset, args.data_root, BENCH / "code")
            selected = json.loads(args.manifest.read_text()) if args.manifest else {}
            if args.manifest and (not isinstance(selected, dict) or
                                  not all(isinstance(selected.get(split), list) for split in ("train", "test"))):
                raise ValueError("Expected one dataset's manifest with train and test ID arrays. "
                                 "A grouped UNO manifest cannot be used as a single-dataset stream.")
            train = manifest_ids(dataset.ids["train"], selected.get("train", dataset.ids["train"]), "train")
            default_test = dataset.ids["test"] if args.policy_version == CURRENT_POLICY else []
            test = manifest_ids(dataset.ids["test"], selected.get("test", default_test), "test")
            if args.mode == "online":
                random.Random(args.seed).shuffle(train)
            simulator = None
            if args.mode == "online":
                if not args.feedback_url and not args.dataset.lower().startswith(("locomo-", "dialsim-")):
                    raise ValueError("Online language feedback requires --feedback-url")
                simulator = mb.feedback_environment(clients.user_simulator(args.feedback_url, args.feedback_model))
            run_benchmark(args, dataset, train, test, open_harness, simulator)
            return
        identity = {"mode": args.command}
        db_path = args.work_dir / "state.sqlite"
        if args.command == "persona":
            history = persona_messages(args.history_file)
            prefix = len(history) if args.prefix_messages is None else args.prefix_messages
            if not 0 <= prefix <= len(history):
                raise ValueError("Requested prefix is outside the linked history")
            identity.update(persona=args.persona_id, history=str(args.history_file.resolve()), prefix=prefix)
            tag = hashlib.sha256(compact([config, identity]).encode()).hexdigest()[:24]
            db_path = args.work_dir / f"persona-{tag}.sqlite"
        harness = stack.enter_context(open_harness(db_path, identity))
        if args.command == "persona" and prefix:
            harness.ingest_history("linked-prefix", history[:prefix])
            with harness.store.transaction():
                for target in ("source", "memory"):
                    harness.store.index_vectors(target, primary_evidence=harness.policy_version == CURRENT_POLICY)
        src = stack.enter_context(args.input.open(encoding="utf-8")) if args.input else sys.stdin
        run_stream(args, harness, src)


if __name__ == "__main__":
    main()
