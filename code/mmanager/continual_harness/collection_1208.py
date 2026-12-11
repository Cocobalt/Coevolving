"""Collect demonstrations and matched-state continuations of the December 8 manager."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import random
from tempfile import NamedTemporaryFile

from .runtime import Reply

SHORT_CREDIT_VERSION = "mmanager-feedback-coevolution-v2"
SHORT_ROOT_SAMPLING = "observed-linked-user-feedback-v1"


@dataclass(frozen=True)
class TrainingRoot:
    phase: str
    can_continue: bool
    state: object


@dataclass(frozen=True)
class RequestScore:
    first: float
    final: float

    def __post_init__(self):
        if not (0 <= self.first <= 1 and 0 <= self.final <= 1):
            raise ValueError("Request scores must be normalized to [0,1]")

    @property
    def utility(self):
        return (self.first + self.final) / 2


@dataclass(frozen=True)
class BranchOutcome:
    valid: bool
    current: RequestScore | None
    future: tuple[RequestScore, ...]
    evidence: dict = field(default_factory=dict)


def return_components(root, outcome, horizon):
    if outcome.current is None or len(outcome.future) != horizon:
        raise ValueError("A branch must finish the current request and the requested training horizon")
    if root.phase == "prepare":
        current = outcome.current.utility
    elif root.phase == "refine":
        current = outcome.current.final / 2 if root.can_continue else 0.0
    else:
        raise ValueError(f"Unexpected manager phase {root.phase}")
    later = [score.utility for score in outcome.future]
    return {"current_scores": asdict(outcome.current), "current_credit": current,
            "future_scores": [asdict(score) for score in outcome.future],
            "future_utilities": later, "return": current + math.fsum(later)}


class ManagerDraw:
    """A seeded chat callback. Only completions from the sampled root are targets."""

    def __init__(self, backend, model, url, temperature, seed, *, record=False, token_ids=False):
        self.backend, self.model, self.url = backend, model, url
        self.temperature = temperature
        self.rng = random.Random(seed)
        self.record, self.token_ids = record, token_ids
        self.calls = []

    def __call__(self, messages, limit, *, response_schema=None):
        seed = self.rng.randrange(2**31)
        body = {"model": self.model, "messages": messages, "max_tokens": limit, "seed": seed,
                "temperature": self.temperature, "top_p": 1.0,
                "response_format": {"type": "json_object"}}
        if "qwen" in self.model.lower():
            body.update(chat_template_kwargs={"enable_thinking": False}, top_k=-1, min_p=0.0,
                        repetition_penalty=1.0)
        if response_schema is not None:
            body["response_format"] = {"type": "json_schema", "json_schema": {
                "name": "mmanager_action", "strict": True, "schema": response_schema}}
        if self.record and self.token_ids:
            body.update(logprobs=True, return_token_ids=True)
        result = self.backend._post(self.url, "/chat/completions", "manager", body)
        choice = result["choices"][0]
        usage = result["usage"]
        reply = Reply(choice["message"].get("content") or "", int(usage["prompt_tokens"]),
                      int(usage["completion_tokens"]), choice["finish_reason"])
        if self.record:
            # A search result in the next call is part of that call's input, never its target.
            call = {"messages": deepcopy(messages), "manager_output": reply.text,
                    "response_format": body["response_format"], "finish": reply.finish, "seed": seed,
                    "max_tokens": limit, "model": self.model, "temperature": self.temperature,
                    "usage": {"prompt_tokens": reply.input_tokens, "completion_tokens": reply.output_tokens}}
            if self.token_ids:
                call["prompt_token_ids"] = result.get("prompt_token_ids")
                call["output_token_ids"] = choice.get("token_ids")
                logs = (choice.get("logprobs") or {}).get("content") or []
                call["served_token_logprobs"] = [t.get("logprob") for t in logs]
                call["tokens_aligned"] = bool(call["prompt_token_ids"]) and bool(call["output_token_ids"]) and (
                    len(call["served_token_logprobs"]) == len(call["output_token_ids"]) == reply.output_tokens
                    and all(isinstance(x,(int,float)) and math.isfinite(x) for x in call["served_token_logprobs"]))
            self.calls.append(call)
        return reply


def store_root(root, directory):
    """The same database image backs every branch. Environment state stays private to the adapter."""
    image = getattr(root.state, "snapshot", None)
    if image is None:
        return None
    name = sha256(image).hexdigest() + ".sqlite"
    relative = Path("snapshots") / name
    dest = directory / relative
    dest.parent.mkdir(exist_ok=True)
    if not dest.exists():
        with NamedTemporaryFile(dir=dest.parent, delete=False) as stream:
            stream.write(image)
        os.replace(stream.name, dest)
    return str(relative)


def root_action_key(sample):
    """Canonical identity of a branch's root commit (None when the root was rejected)."""
    root = (sample.get("trajectory") or {}).get("root") or {}
    if "effect_id" in root:
        return root["effect_id"]
    commit = root.get("trace", {}).get("commit")
    return json.dumps(commit, sort_keys=True, ensure_ascii=False) if commit is not None else None


def short_advantages(group):
    """Identical outcomes share a scored continuation. Only a contrast of legal outcomes gives credit."""
    branches = group["branches"]
    valid_rewards = [s["scores"]["return"] for s in branches if s["valid"]]
    signal = group["distinct_root_actions"] >= 2 and len(set(valid_rewards)) >= 2
    group["has_training_signal"] = signal
    for s in branches:
        s["root_advantage"] = 0.
    if signal:
        mean = math.fsum(valid_rewards) / len(valid_rewards)
        std = math.sqrt(math.fsum((r - mean) ** 2 for r in valid_rewards) / len(valid_rewards))
        for s in branches:
            if s["valid"]:
                s["root_advantage"] = (s["scores"]["return"] - mean) / (std + 1e-8)


def collect_batch(environment, draw, mode, directory, *, batch_id, roots_per_phase, horizon,
                  branch_count, seed, root_temperature=1.0, continuation_temperature=0.1):
    """Yield complete roots, keeping invalid branches in groups and filtering invalid demos.

    root_temperature and continuation_temperature are forwarded to draw; the continuation
    runs the frozen behaviour policy over the H future requests and should be much colder
    than the root, which needs diversity for its K samples.
    """
    rng = random.Random(seed)

    def new_seed():
        return rng.randrange(2**31)

    def sampled(seed, temperature, **options):
        return draw(seed, temperature=temperature, **options)

    short = getattr(environment, "short_feedback_rollout", False)
    prefix_policy = sampled(new_seed(), continuation_temperature)
    env_seed = new_seed()
    roots = list(environment.collect_roots(prefix_policy, roots_per_phase=roots_per_phase,
                                           horizon=horizon, seed=env_seed))
    if Counter(root.phase for root in roots) != {"prepare": roots_per_phase, "refine": roots_per_phase}:
        raise ValueError("Environment did not supply the requested Prepare/Refine roots")
    for i, root in enumerate(roots):
        group_id = f"{batch_id:06}/{i:04}"
        record = {"format": "mmanager-1208-v1", "mode": mode, "root_id": group_id,
                  "phase": root.phase, "can_continue": root.can_continue,
                  "branches": []}
        if short:
            record["format"] = SHORT_CREDIT_VERSION
            record["root_sampling"] = SHORT_ROOT_SAMPLING
            shared_continuation_seed = new_seed()
        rollout_options = {"outcome_cache": {}} if short else {}
        for k in range(1 if mode == "demonstrations" else branch_count):
            root_seed, continuation_seed = new_seed(), new_seed()
            if short:
                continuation_seed = shared_continuation_seed
            root_chat = sampled(root_seed, root_temperature, record=True)
            if mode == "demonstrations":
                outcome = environment.demonstrate(root, root_chat, environment_seed=env_seed)
            else:
                outcome = environment.rollout(root, root_chat, sampled(continuation_seed, continuation_temperature),
                                              horizon=horizon, environment_seed=env_seed, **rollout_options)
            if mode == "demonstrations" and (not outcome.valid or not root_chat.calls):
                continue
            sample = {"branch": k, "valid": outcome.valid, "environment_seed": env_seed,
                      "root_seed": root_seed, "continuation_seed": continuation_seed,
                      "root_manager_calls": root_chat.calls, "trajectory": outcome.evidence}
            if mode == "branches":
                schedule = outcome.evidence["schedule_ids"]
                expected = 0 if short and root.phase == "prepare" else horizon
                if len(schedule) != expected or record.setdefault("schedule_ids", list(schedule)) != list(schedule):
                    raise ValueError("Matched branches must receive the same H future requests in order")
                if short:
                    result = outcome.current if root.phase == "prepare" else outcome.future[0]
                    sample["scores"] = {"return": result.first, "evaluated_request": outcome.evidence["evaluated_request"]}
                else:
                    sample["scores"] = return_components(root, outcome, horizon)
            record["branches"].append(sample)
        if record["branches"]:
            keys = [root_action_key(sample) for sample in record["branches"]]
            record["distinct_root_actions"] = len({key for key in keys if key is not None})
            record["rejected_roots"] = sum(1 for key in keys if key is None)
            if short and mode == "branches":
                short_advantages(record)
            record["root_temperature"] = root_temperature
            record["continuation_temperature"] = continuation_temperature
            record["database_snapshot"] = store_root(root, directory)
            yield record
