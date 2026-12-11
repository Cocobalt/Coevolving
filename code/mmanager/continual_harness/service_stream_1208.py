"""Collect decisions at real service boundaries on an ordered parameter-training split."""
from __future__ import annotations

from contextlib import closing, contextmanager, ExitStack
from dataclasses import dataclass
from hashlib import sha256
from itertools import accumulate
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

    def root_indices(self, phase, horizon):
        return range(self.size - horizon)

    def collect_roots(self, manager_chat, *, roots_per_phase, horizon, seed):
        eligible = self.size - horizon
        if not 0 < roots_per_phase <= eligible or horizon < 0:
            raise ValueError("The training split needs enough requests before its reserved future horizon")
        rng = random.Random(seed)
        selected = {stage: set(rng.sample(self.root_indices(stage, horizon), roots_per_phase))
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


class FeedbackPolicyStream(MatchedServiceStream):
    """Matched single-answer roots. Only an Update root sees a subsequent recorded Update."""
    short_feedback_rollout = True

    def __init__(self, *args, recorded_update, has_log=None, **kwargs):
        super().__init__(*args, **kwargs)
        if self.limits.answers != 1:
            raise ValueError("The feedback-policy protocol requires one formal answer")
        self.recorded_update = recorded_update
        self.has_log = has_log

    def root_indices(self, phase, horizon):
        candidates = super().root_indices(phase, horizon)
        if horizon and phase == "refine" and self.has_log is not None:
            return [i for i in candidates if self.has_log(i + 1)]
        return candidates

    def collect_roots(self, manager_chat, *, roots_per_phase, horizon, seed):
        """Sample actual linked outcomes from one chronological pass through the prefix."""
        slots = self.root_indices("prepare", horizon)
        if horizon < 0 or not 0 < roots_per_phase <= len(slots):
            raise ValueError("The training split needs enough requests before its reserved future horizon")
        rng = random.Random(seed)
        prepare_ids = set(rng.sample(slots, roots_per_phase))
        candidates = self.root_indices("refine", horizon)
        if len(candidates) < roots_per_phase:
            raise ValueError(f"Only {len(candidates)} candidate Update roots have the required recorded "
                             f"continuation; requested {roots_per_phase}")
        order = rng.sample(candidates, len(candidates))
        rank = {idx: position for position, idx in enumerate(order)}
        # Once all earlier priorities have already been observed, no unseen request can displace a winner.
        through = list(accumulate(order, max))
        prepare, updates = {}, {}
        with self._branch_store() as store:
            def capture(harness, phase, can_continue):
                if phase == "prepare":
                    if idx in prepare_ids:
                        prepare[idx] = TrainingRoot(phase, can_continue, RootState(store.snapshot(), idx))
                    return
                priority = rank.get(idx)
                if priority is None or len(updates) == roots_per_phase and priority > max(updates):
                    return
                pending = store.db.execute(
                    "SELECT json_extract(state,'$.answers[#-1]') FROM inflight WHERE slot=1 AND phase='refine'"
                ).fetchone()
                answer = json.loads(pending[0])
                feedback = answer.get("feedback") or {}
                if not (feedback.get("text", "").strip() or feedback.get("actions")):
                    return
                if store.resolve(feedback["ref"])["reply_to"] != answer["ref"]:
                    raise ValueError("Stored feedback is not linked to the actual root answer")
                if len(updates) == roots_per_phase:
                    del updates[max(updates)]
                updates[priority] = TrainingRoot(phase, can_continue, RootState(store.snapshot(), idx))

            h = self._harness(store, manager_chat, before_root=capture)
            for idx in slots:
                self._serve(h, self.request_at(idx, seed))
                if len(prepare) == len(prepare_ids) and len(updates) == roots_per_phase and idx >= through[max(updates)]:
                    break
        if len(updates) < roots_per_phase:
            raise ValueError(f"Only {len(updates)} Update roots had nonempty user feedback linked to their actual "
                             f"answer in {len(candidates)} eligible requests; requested {roots_per_phase}")
        return [prepare[i] for i in sorted(prepare)] + sorted(updates.values(), key=lambda r: r.state.index)

    def _harness(self, store, chat, **hooks):
        return MManager(store, chat, self.actor, self.counter, limits=self.limits,
                        policy_evolution=True, **hooks)

    def _short(self, root, root_chat, continuation, seed, demo, outcome_cache=None):
        index = root.state.index
        if root.can_continue:
            raise ValueError("A single-answer Update must be terminal")
        current = self.request_at(index, seed)
        captured = {}
        schedule = []
        class DemoComplete(Exception):
            pass
        class CachedOutcome(Exception):
            pass
        def capture(phase, obs, view, supplement, trace):
            if not captured:
                if phase != root.phase:
                    raise ValueError("Restored a different phase")
                captured.update(phase=phase, observation=obs, trace=trace, selected=view, supplement=supplement)
                if demo:
                    raise DemoComplete
                if trace["status"] == "accepted":
                    if phase == "prepare":
                        # The protected request and actor are fixed at this root.
                        effect = supplement
                    else:
                        # Resolve applied versions (including retirements), not proposed
                        # edits. Loaded/adopted policies and alignment enter later policy history.
                        effect = dict(versions=[store.resolve(ref) for ref in sorted(trace["changed"])],
                                      loaded=sorted(trace.get("policy_loaded", [])),
                                      adopted=sorted(trace.get("policy_adopted", [])),
                                      alignment=sorted(trace.get("policy_alignment", []), key=lambda x: x["ref"]))
                    encoded = json.dumps(effect, sort_keys=True, ensure_ascii=False).encode()
                    captured["effect_id"] = sha256(encoded).hexdigest()
                    if outcome_cache is not None and captured["effect_id"] in outcome_cache:
                        raise CachedOutcome

        with self._branch_store(root.state.snapshot) as store:
            h = self._harness(store, root_chat, after_decision=capture)
            try:
                if root.phase == "prepare":
                    answer = h.serve(current.key, current.messages, max_tokens=current.limit, frozen=True)
                    target = current
                else:
                    # Resume the pending Update. The current answer and feedback were committed before the root.
                    self._serve(h, current)
                    h.manager.chat = continuation
                    h.after_decision = None
                    history = self.recorded_update(h, index + 1)
                    schedule.append(history["request_id"])
                    target = self.request_at(index + 2, seed)
                    schedule.append(target.key)
                    answer = h.serve(target.key, target.messages, max_tokens=target.limit, frozen=True)
            except DemoComplete:
                return BranchOutcome(captured["trace"]["status"] == "accepted", None, (),
                                     {"root":captured, "schedule_ids":[]})
            except CachedOutcome:
                first = outcome_cache[captured["effect_id"]]
                return BranchOutcome(True, first.current, first.future,
                                     {**first.evidence, "root":captured, "continuation_reused":True})
            if len(answer["answers"]) != 1:
                raise ValueError("Expected one frozen answer")
            text = answer["first_response"]
            group = (root.phase, index, seed)
            if group != self._score_group:
                self._scores.clear()
                self._score_group = group
            key = (target.key, text)
            if key not in self._scores:
                self._scores[key] = target.score(text)
            value = self._scores[key]
            scored = RequestScore(value, value)
            evidence = {"root":captured, "schedule_ids":schedule, "evaluated_request":target.key,
                        "answer":text, "messages":answer["messages"]}
            if root.phase == "refine":
                evidence["intermediate_update"] = [json.loads(store.resolve(d["ref"])["text"])
                                                   for d in history["decisions"]]
            outcome = BranchOutcome(captured["trace"]["status"] == "accepted",
                                    scored if root.phase == "prepare" else None,
                                    (scored,) if root.phase == "refine" else (),
                                    {**evidence, "continuation_reused":False})
            if outcome.valid and outcome_cache is not None:
                outcome_cache[captured["effect_id"]] = outcome
            return outcome

    def demonstrate(self, root, root_chat, *, environment_seed):
        return self._short(root, root_chat, None, environment_seed, True)

    def rollout(self, root, root_chat, continuation_chat, *, horizon, environment_seed, outcome_cache=None):
        if horizon != 2:
            raise ValueError("Update credit uses one later log and one future request")
        return self._short(root, root_chat, continuation_chat, environment_seed, False, outcome_cache)


@dataclass(frozen=True)
class ServiceRequest:
    key: str
    messages: list
    limit: int
    feedback: object
    score: object


def first_recorded_feedback_turn(row, dataset_name):
    """Keep the first logged answer and only feedback addressed to that answer."""
    suffix = "_bm25" if dataset_name.lower().startswith(("locomo-", "dialsim-")) else ""
    messages = mb.public_messages(mb.decode(row["dialog" + suffix]))
    prompt = mb.initial_messages(row)
    initial = len(prompt)
    if [m["role"] for m in messages[:initial]] != [m["role"] for m in prompt]:
        raise ValueError("Training log has a different initial role sequence")
    i = next((j for j in range(initial, len(messages)) if messages[j]["role"] == "assistant"), None)
    if i is None:
        return None
    actions = mb.native_actions(mb.decode(row["implicit_feedback" + suffix]) or []).get(1, ())
    end = i + 1
    text = ""
    if end < len(messages) and messages[end]["role"] == "user":
        text = messages[end]["content"]
        end += 1
    if not (text.strip() or actions):
        return None
    return messages[:end], {1: actions}, initial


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
    short = config.get("protocol") == "feedback-coevolution"
    decode = dict(temperature=0.1, top_p=0.95, top_k=20, seed=42) if short else None
    actor = endpoints.chat(config["actor_url"], actor_name, decode=decode)
    actor_counter = TokenCounter(config.get("actor_tokenizer", models / actor_name))
    options = {"answers": 1} if short else {}
    limits = Limits(**{**options, **config.get("limits", {})})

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

    def first_recorded_turn(index):
        return first_recorded_feedback_turn(dataset.row(ids[index], "shared-log"), dataset.name)

    def recorded_update(harness, index):
        messages, actions, initial = first_recorded_turn(index)
        return harness.ingest_dialog("recorded/" + str(ids[index]), messages, actions, initial_count=initial)

    args = (store, actor, actor_counter, len(ids), request_at)
    if short:
        stream = FeedbackPolicyStream(*args, recorded_update=recorded_update,
                                    has_log=lambda i: first_recorded_turn(i) is not None, limits=limits)
    else:
        stream = MatchedServiceStream(*args, limits=limits)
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
