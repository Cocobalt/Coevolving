"""Collect decisions at real service boundaries on an ordered parameter-training split."""
from __future__ import annotations

from contextlib import closing, contextmanager, ExitStack
from dataclasses import dataclass
import json
from pathlib import Path
import random
import sys

from . import memorybench as mb
from .clients import Endpoints
from .collection_1208 import BranchOutcome, RequestScore, TrainingRoot
from .policy import Limits
from .runtime import Feedback, MManager
from .storage import Store


@dataclass(frozen=True)
class RootState:
    snapshot: bytes
    index: int


class MatchedServiceStream:
    """A replayable environment whose public feedback depends on the actual dialog.

    Each request has a key, public messages, output limit, a feedback callback,
    and a separate score(answer) callback. A request's environment is reconstructed
    from its schedule index, seed and public dialog; it has no other mutable state.
    """

    def __init__(self, store, actor, actor_counter, size, request_at, *, limits=Limits()):
        self.store, self.actor, self.counter = store, actor, actor_counter
        self.size, self.request_at, self.limits = size, request_at, limits
        self.resources = ExitStack()
        self._score_group = None
        self._scores = {}

    def close(self):
        self.resources.close()

    def _harness(self, store, chat, **hooks):
        return MManager(store, chat, self.actor, self.counter, limits=self.limits, **hooks)

    @staticmethod
    def _serve(harness, request):
        return harness.serve(request.key, request.messages, request.feedback, max_tokens=request.limit)

    def collect_roots(self, manager_chat, *, roots_per_phase, horizon, seed):
        eligible = self.size - horizon
        if not 0 < roots_per_phase <= eligible or horizon < 0:
            raise ValueError("The training split needs enough requests before its reserved future horizon")
        rng = random.Random(seed)
        selected = {stage: set(rng.sample(range(eligible), roots_per_phase))
                    for stage in ("prepare", "refine")}
        result = {}
        with self._branch_store() as store:
            def capture(harness, phase, can_continue):
                if index not in selected[phase]:
                    return
                # Sample one of this request's actual Refines, including its terminal decision.
                seen[phase] = seen.get(phase, 0) + 1
                if rng.randrange(seen[phase]) == 0:
                    result[index, phase] = TrainingRoot(phase, can_continue, RootState(store.snapshot(), index))

            harness = self._harness(store, manager_chat, before_root=capture)
            for index in range(1 + max(set.union(*selected.values()))):
                seen = {}
                self._serve(harness, self.request_at(index, seed))
        return [result[idx, phase] for phase in ("prepare", "refine") for idx in sorted(selected[phase])]

    @contextmanager
    def _branch_store(self, snapshot=None):
        branch = self.store.fork(snapshot)
        with closing(branch.db):
            yield branch

    def _branch(self, root, root_chat, later_chat, horizon, seed, demonstration):
        captured = {}
        tool_returns = []

        class RootFinished(Exception):
            pass

        def before(harness, phase, can_continue):
            if not captured:
                if (phase, can_continue) != (root.phase, root.can_continue):
                    raise ValueError("Restored request reached a different decision boundary")
                harness.manager.chat = root_chat
                def capture_tool(step):
                    if "tool_result" in step:
                        tool_returns.append({"tool": step["tool"], "text": step["tool_result"]})
                harness.manager.on_step = capture_tool
            else:
                harness.manager.chat = later_chat
                harness.manager.on_step = None

        def after(phase, observed, view, supplement, trace):
            if not captured:
                captured.update(phase=phase, observation=observed, view_after=view, supplement_after=supplement,
                                trace=trace, tool_results=tool_returns)
                if demonstration:
                    raise RootFinished

        index = root.state.index
        if horizon < 0 or index + horizon >= self.size:
            raise ValueError("Continuation exceeds the parameter-training split")
        group = (index, root.phase, seed)
        if self._score_group != group:
            self._scores.clear()
            self._score_group = group

        def score(request, answer):
            # Identical answers on matched branches share a single blind judgment.
            key = (request.key, answer)
            if key not in self._scores:
                self._scores[key] = request.score(answer)
            return self._scores[key]

        with self._branch_store(root.state.snapshot) as store:
            harness = self._harness(store, root_chat, before_root=before, after_decision=after)
            schedule, trajectories, scores = [], [], []
            for i in range(index, index + horizon + 1):
                request = self.request_at(i, seed)
                schedule.append(request.key)
                try:
                    report = self._serve(harness, request)
                except RootFinished:
                    break
                for answer in report["answers"]:
                    answer["delivered_messages"] = json.loads(store.resolve(answer["context"])["text"])
                for decision in report["decisions"]:
                    operation = json.loads(store.resolve(decision["ref"])["text"])
                    decision["commit"] = operation.get("commit")
                    decision["changed"] = operation.get("changed", [])
                trajectories.append(report)
                first = score(request, report["first_response"])
                final = score(request, report["response"])
                scores.append(RequestScore(first, final))
        if not captured:
            raise RuntimeError("The restored service returned without reaching the requested root")
        evidence = {"schedule": schedule, "schedule_ids": schedule[1:], "root": captured, "requests": trajectories}
        return BranchOutcome(captured["trace"]["status"] == "accepted", scores[0] if scores else None,
                             tuple(scores[1:]), evidence)

    def demonstrate(self, root, root_chat, *, environment_seed):
        return self._branch(root, root_chat, None, 0, environment_seed, True)

    def rollout(self, root, root_chat, continuation_chat, *, horizon, environment_seed):
        return self._branch(root, root_chat, continuation_chat, horizon, environment_seed, False)


@dataclass(frozen=True)
class ServiceRequest:
    key: str
    messages: list
    limit: int
    feedback: object
    score: object


def memorybench_environment(config):
    """Build the collector against public train prompts and the dataset's configured native score."""
    from coevolving_memory.model import TokenCounter
    from coevolving_memory.paths import artifact_path

    repo = Path(__file__).resolve().parents[3]
    bench = repo / "benchmarks/MemoryBench"
    sys.path.insert(0, str(bench / "code"))
    dataset = mb.LocalDataset(config["dataset"], config.get("data_root", bench / "balanced"), bench / "code")
    ids = list(config.get("train_ids", dataset.ids["train"]))
    if not ids or len(set(ids)) != len(ids) or not set(ids).issubset(dataset.ids["train"]):
        raise ValueError("train_ids must select distinct examples from the parameter-training split")
    manager_name = config.get("manager_model", "Qwen3.5-4B")
    actor_name = config.get("actor_model", "Qwen3.5-9B")
    models = repo.parent / "models"
    directory = artifact_path(config["work_dir"])
    directory.mkdir(parents=True, exist_ok=True)
    endpoints = Endpoints(directory / "environment_calls.jsonl")
    store = Store(":memory:", TokenCounter(config.get("manager_tokenizer", models / manager_name)),
                  endpoints.embeddings(config["embedding_url"], config.get("embedding_model","Qwen3-Embedding-0.6B")))
    actor = endpoints.chat(config["actor_url"], actor_name)
    actor_counter = TokenCounter(config.get("actor_tokenizer", models / actor_name))
    limits = Limits(**config.get("limits", {}))

    def request_at(index, seed):
        row = dataset.row(ids[index], "online")
        messages = mb.initial_messages(row)
        def feedback(dialog):
            def generate(prompt, **opts):
                transport = endpoints.user_simulator(config["feedback_url"], config.get("feedback_model","Qwen3.5-27B"))
                return transport(prompt, **{**opts, "seed": (seed + 31 * index + len(dialog)) % (2**31)})
            simulator = mb.feedback_environment(generate)
            stop, text, implicit = simulator.get_feedback(messages=dialog, data=row, dataset_instance=dataset)
            action = getattr(implicit, "value", implicit)
            actions = (action,) if action in ("like","dislike","copy") else ()
            return Feedback(text or "", actions, not stop) if text or actions else None

        def score(answer):
            # Match BaseDataset.evaluate for both plain prompts and chat-message datasets.
            prompt = row.get("input_prompt") or mb.decode(row["input_chat_messages"])
            metrics = dataset.evaluate_single(user_prompt=prompt, info=row["info"],
                                              llm_response=answer)
            # The selected native metric and its scale belong to the dataset protocol.
            return float(metrics[config["score_metric"]]) / float(config.get("score_scale", 1.0))
        return ServiceRequest("train/" + str(ids[index]), messages, dataset.max_output_len, feedback, score)

    stream = MatchedServiceStream(store, actor, actor_counter, len(ids), request_at, limits=limits)
    stream.resources.callback(store.db.close)
    stream.resources.callback(endpoints.http.close)
    # Use the same initialization order as live service. A corpus in an unmarked
    # database would otherwise be classified as legacy history when a branch opens it.
    try:
        mb.load_background(stream._harness(store, None), dataset)
    except BaseException:
        stream.close()
        raise
    return stream
