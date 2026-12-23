"""Model clients, frozen snapshots and output files for the two evaluation protocols."""
from contextlib import closing, contextmanager
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "code/mmanager"), str(ROOT / "code")]

from coevolving_memory.model import TokenCounter
from continual_harness import Limits, MManager, Store
from continual_harness.clients import Endpoints
from continual_harness.coevolution import PROTOCOL as EVOLUTION_PROTOCOL
from continual_harness.base_harness import MODES as BASE_MODES, PROTOCOL as BASE_PROTOCOL, SCOPED_MODES, SCOPED_PROTOCOL
from continual_harness.base_harness import INDUCTION_MODES, INDUCTION_PROTOCOL, FEEDBACK, feedback_protocol
from continual_harness.policy import CURRENT_POLICY
from continual_harness.storage import compact

ACTOR_DECODE = dict(temperature=0.1, top_p=0.95, top_k=20, seed=42, repetition_penalty=1.0,
                    chat_template_kwargs={"enable_thinking": False})


def model_arguments(parser):
    for role, default in (("manager", "Qwen3.5-4B"), ("actor", "Qwen3.5-9B"),
                          ("embedding", "Qwen3-Embedding-0.6B")):
        parser.add_argument(f"--{role}-url", required=True, help="OpenAI-compatible /v1 endpoint")
        parser.add_argument(f"--{role}-model", default=default)
    parser.add_argument("--manager-tokenizer", type=Path, required=True, help="Directory containing tokenizer.json")
    parser.add_argument("--actor-tokenizer", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--model-revision", default="", help="Distinguishes deployments reusing a model name")


def load(path):
    return json.loads(Path(path).read_bytes())


def write_bytes(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with temp:
            temp.write(data)
        os.replace(temp.name, path)
    finally:
        Path(temp.name).unlink(missing_ok=True)


def save(path, data):
    write_bytes(path, (json.dumps(data, ensure_ascii=False, allow_nan=False) + "\n").encode())


def index_history(harness):
    with harness.store.transaction():
        for target in ("source", "memory"):
            harness.store.index_vectors(target, primary_evidence=True,
                                        public_only=bool(harness.manager.base_harness) and target == "source")


class Harness:
    def __init__(self, args, directory, stream):
        directory.mkdir(parents=True, exist_ok=True)
        self.manager_counter = TokenCounter(args.manager_tokenizer)
        self.actor_counter = TokenCounter(args.actor_tokenizer)
        self.collect_decisions = getattr(args, "collect_decisions", False)
        self.policy_options = {}
        protocol = EVOLUTION_PROTOCOL
        if getattr(args, "read_policy", None) == "coevolution":
            self.policy_options = dict(policy_evolution=True, memory_policy=args.memory_policy,
                                       context_policy=args.context_policy)
        elif getattr(args, "read_policy", None) in BASE_MODES:
            self.policy_options = dict(base_harness=args.read_policy)
            protocol = (INDUCTION_PROTOCOL if args.read_policy in INDUCTION_MODES else
                        SCOPED_PROTOCOL if args.read_policy in SCOPED_MODES else BASE_PROTOCOL)
            if args.read_policy == FEEDBACK:
                joint = getattr(args, "joint_feedback", False)
                version = getattr(args, "feedback_version", "v7")
                review = {"v7": None, "v9.2": "demand", "v9.7": "task_evidence", "v10": "v10"}[version]
                if review == "v10":
                    self.policy_options.update(credit_mode=args.credit_mode, credit_epoch=args.credit_epoch,
                                               credit_seed=args.credit_seed, freeze_experience=args.freeze_experience)
                rendering = "project" if review else "evidence"
                protocol = feedback_protocol(joint, rendering, review=review)
                if review:
                    self.policy_options.update(actor_rendering=rendering, feedback_review=review)
                self.policy_options.update(memory_policy=getattr(args,"memory_policy","dynamic"),
                                           context_policy=getattr(args,"context_policy","dynamic"))
        self.limits = Limits(answers=1) if self.policy_options else Limits()
        self.identity = dict(policy=CURRENT_POLICY, manager=args.manager_model, actor=args.actor_model,
                             embedding=args.embedding_model, revision=args.model_revision, limits=asdict(self.limits),
                             actor_decode=ACTOR_DECODE, stream=stream)
        if self.policy_options:
            self.identity["management"] = dict(protocol=protocol, **self.policy_options)
        settings = directory / "settings.json"
        if settings.exists() and load(settings) != self.identity:
            raise ValueError(f"Output contains a different model or stream: {directory}")
        save(settings, self.identity)
        self.client = Endpoints(directory / "calls.jsonl")
        self.client.http.timeout = 1800
        self.manager = self.client.chat(args.manager_url, args.manager_model, manager=True)
        self.actor = self.client.chat(args.actor_url, args.actor_model, decode=ACTOR_DECODE)
        self.embed = self.client.embeddings(args.embedding_url, args.embedding_model)

    @contextmanager
    def open(self, snapshot=None, *, feedback_gate=False, path=":memory:"):
        if snapshot is None:
            store = Store(path, self.manager_counter, self.embed, identity=self.identity)
        else:
            store = Store.from_snapshot(snapshot, self.manager_counter, self.embed)
        with closing(store.db):
            row = store.db.execute("SELECT value FROM meta WHERE key='identity'").fetchone()
            if row is None or row[0] != compact(self.identity):
                raise ValueError("Frozen bank belongs to a different stream or configuration")
            yield MManager(store, self.manager, self.actor, self.actor_counter, limits=self.limits,
                           feedback_gate=feedback_gate, collect_decisions=self.collect_decisions,
                           **self.policy_options)
