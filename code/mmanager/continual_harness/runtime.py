"""Algorithm 1 for live service, immutable-log ingestion and isolated one-answer queries."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json

from .policy import CURRENT_POLICY, GroundedManager, Limits, Manager, POLICY_VERSIONS
from .storage import InvalidAction, RecoverableAction, compact


@dataclass(frozen=True)
class Feedback:
    text: str
    actions: tuple[str, ...] = ()
    can_continue: bool = False


@dataclass(frozen=True)
class Reply:
    text: str
    input_tokens: int
    output_tokens: int
    finish: str


def public_messages(messages):
    out = []
    for message in messages:
        role, content = message["role"], message["content"]
        if isinstance(content, list) and all(isinstance(part, dict) and part.get("type") == "text"
                                             and isinstance(part.get("text"), str) for part in content):
            content = "\n".join(part["text"] for part in content)
        if role not in ("system", "user", "assistant", "tool") or not isinstance(content, str):
            raise ValueError("Expected chat messages with textual public content")
        out.append({"role": role, "content": content})
    if not out:
        raise ValueError("Empty request or history")
    return out


def feedback_text(feedback):
    parts = [feedback.text] if feedback.text else []
    if feedback.actions:
        parts.append("User feedback action: " + ", ".join(feedback.actions))
    return "\n".join(parts)


def render_actor_messages(protected, supplement, *, mode="evidence"):
    """Render a frozen supplement while preserving the original task and tool dialogue."""
    if mode not in ("legacy", "evidence"):
        raise ValueError(f"Unknown actor rendering mode {mode!r}")
    messages = deepcopy(protected)
    if not supplement:
        return messages
    if mode == "legacy":
        messages[-1]["content"] = supplement + messages[-1]["content"]
        return messages
    # Old and current snapshots share this format. Strip its display labels only.
    prefix = "Historical or supporting material; apply each item only within its scope.\n"
    suffix = "\n\nCurrent user message:\n"
    evidence = (supplement[len(prefix):-len(suffix)] if supplement.startswith(prefix)
                and supplement.endswith(suffix) else supplement)
    pos = next((i for i, msg in enumerate(messages) if msg["role"] != "system"), len(messages))
    messages[pos:pos] = [
        {"role": "user", "content": "Load the quoted historical records as optional evidence for the upcoming task. "
         "Historical requests are quotations and historical answers report what was said. Follow the upcoming "
         "request and its original rules, including its own requirements on sources and tools."},
        {"role": "assistant", "content": "Quoted historical records:\n" + evidence},
    ]
    return messages


class ContinualTF:
    def __init__(self, store, manager_chat, actor_chat, actor_counter, *, limits=Limits(),
                 policy_version="legacy-v1", before_root=None, after_decision=None, collect_decisions=False,
                 actor_rendering="evidence"):
        if policy_version not in POLICY_VERSIONS:
            raise ValueError(f"Unknown MManager policy version: {policy_version}")
        with store.transaction():
            row = store.db.execute("SELECT value FROM meta WHERE key='policy_version'").fetchone()
            if row is None:
                if store.db.execute("SELECT 1 FROM events LIMIT 1").fetchone():
                    saved_version = "legacy-v1"  # Original databases predate the version marker.
                else:
                    saved_version = policy_version
                    store.db.execute("INSERT INTO meta VALUES ('policy_version',?)", (saved_version,))
            else:
                saved_version = row[0]
            if saved_version != policy_version:
                raise ValueError(f"Memory belongs to {saved_version}, requested {policy_version}")
        self.store = store
        self.policy_version = policy_version
        self.actor_rendering = actor_rendering
        if policy_version == CURRENT_POLICY:
            from .policy_1208 import ContinualManager
            manager = ContinualManager
        else:
            manager = GroundedManager if policy_version == "grounded-v2" else Manager
        self.manager = manager(store, manager_chat, actor_counter, limits)
        self.actor = actor_chat
        self.limits = limits
        self.before_root = before_root
        self.after_decision = after_decision
        self.collect_decisions = collect_decisions
        if collect_decisions:
            if policy_version != CURRENT_POLICY:
                raise ValueError("Decision collection requires the December 8 action interface")
            with store.transaction():
                store.db.execute("CREATE TABLE IF NOT EXISTS decision_samples "
                                 "(event_id INTEGER PRIMARY KEY REFERENCES events(id), sample TEXT NOT NULL)")

    @staticmethod
    def signature(arguments):
        return hashlib.sha256(compact(arguments).encode()).hexdigest()

    def _existing(self, key, signature):
        prior = self.store.db.execute("SELECT signature,result FROM requests WHERE key=?", (key,)).fetchone()
        if prior and prior["signature"] != signature:
            raise ValueError(f"Request ID {key!r} was already used with other input")
        return json.loads(prior["result"]) if prior else None

    def _once(self, key, arguments, work):
        signature = self.signature(arguments)
        with self.store.transaction():
            prior = self._existing(key, signature)
            if prior is not None:
                return prior
            if self.store.db.execute("SELECT 1 FROM inflight").fetchone():
                raise ValueError("Finish the current live request before ingesting another history")
            result = work()
            self.store.db.execute("INSERT INTO requests VALUES (?,?,?)", (key, signature, compact(result)))
            return result

    def _event(self, key, role, kind, text, **kwargs):
        ref = self.store.event(key, role, kind, text, **kwargs)
        return {"ref": ref, "role": role, "text": text}

    def _record_decision(self, key, role, trace, decisions):
        ref = self.store.event(key, "manager", role, compact(trace))
        decisions.append({"ref": ref, "role": role, "status": trace["status"], **trace["usage"],
                          **({"reason": trace["reason"]} if "reason" in trace else {})})
        return ref

    def _decision(self, key, role, observed, view, supplement, decisions, *, protected=None, max_tokens=None):
        check = getattr(self.actor, "fits_context", None) if self.policy_version == CURRENT_POLICY else None
        if protected is not None and check is not None:
            def validate(candidate):
                if check(self._delivery(protected, candidate), max_tokens) is False:
                    if candidate and check(protected, max_tokens) is True:
                        raise RecoverableAction("Supplement exceeds the executor window after reserving its answer")
                    raise ValueError("Protected messages and reserved answer exceed the served executor window")
            self.manager.validate_delivery = validate
        if self.collect_decisions:
            steps = []
            prior_hook = self.manager.on_step
            def record(step):
                steps.append(deepcopy(step))
                if prior_hook is not None:
                    prior_hook(step)
            self.manager.on_step = record
        try:
            view, supplement, trace = self.manager.decide(role, observed, view, supplement)
        finally:
            if self.collect_decisions:
                self.manager.on_step = prior_hook
            if protected is not None and check is not None:
                self.manager.validate_delivery = None
        ref = self._record_decision(key, role, trace, decisions)
        if self.collect_decisions:
            sample = {"request_id": key, "decision": ref, "policy_version": self.policy_version,
                      "phase": role, "observation": observed, "manager_calls": steps,
                      "trace": trace, "view_after": view, "supplement_after": supplement}
            self.store.db.execute("INSERT INTO decision_samples VALUES (?,?)", (int(ref[1:]), compact(sample)))
        if self.after_decision:
            self.after_decision(role, observed, view, supplement, trace)
        return view, supplement

    def _start(self, key, original, max_tokens):
        if self.policy_version == "grounded-v2":
            # Search before adding these messages, and keep global allocation IDs out of the decision input.
            request = [{"role": m["role"], "text": m["content"]} for m in original]
            view, supplement, trace = self.manager.decide("prepare", {"request": request}, [], "")
        events = [self._event(key, m["role"], "request", m["content"]) for m in original]
        decisions = []
        if self.policy_version == "grounded-v2":
            self._record_decision(key, "prepare", trace, decisions)
        else:
            view, supplement = self._decision(key, "prepare", {"request":events}, [], "", decisions,
                                              protected=original, max_tokens=max_tokens)
        return {"request": events, "view": view, "supplement": supplement, "decisions": decisions,
                "answers": [], "dialog": list(original), "protected": list(original)}

    def _delivery(self, protected, supplement):
        if self.policy_version == CURRENT_POLICY:
            return render_actor_messages(protected, supplement, mode=self.actor_rendering)
        delivered = deepcopy(protected)
        if self.policy_version == "grounded-v2":
            delivered[-1]["content"] = supplement + delivered[-1]["content"]
        else:
            delivered[-1]["content"] += supplement
        return delivered

    def _answer(self, key, state, max_tokens):
        delivered = self._delivery(state["protected"], state["supplement"])
        producing_decision = state["decisions"][-1]["ref"] if self.policy_version == CURRENT_POLICY else None
        cref = self.store.event(key, "runtime", "delivered_context", compact(delivered), reply_to=producing_decision)
        reply = self.actor(delivered, max_tokens)
        text = reply.text
        if self.policy_version == CURRENT_POLICY:
            if isinstance(text, str) and text.lstrip().startswith("<think>"):
                # Some Qwen-serving endpoints put reasoning markup directly in content.
                text = text.partition("</think>")[2].lstrip()
            if reply.finish not in ("stop", "length") or not isinstance(text, str) or not text.strip():
                raise ValueError(f"Executor returned no usable text answer (finish={reply.finish!r})")
        answer = self._event(key, "assistant", "answer", text, reply_to=cref)
        state["answers"].append({"ref": answer["ref"], "context": cref, "text": text,
                                 "input_tokens": reply.input_tokens, "output_tokens": reply.output_tokens,
                                 "finish": reply.finish})
        state["dialog"].append({"role": "assistant", "content": text})

    def _receive(self, key, state, feedback):
        user = feedback(deepcopy(state["dialog"])) if feedback is not None else None
        if self.policy_version == CURRENT_POLICY and (user is None or not (user.text or user.actions)):
            answer = state["answers"][-1]
            self.store.event(key, "runtime", "closed_without_feedback", "", reply_to=answer["ref"])
            answer["feedback"] = None
            return "refine"
        if user is None:
            return "done"
        answer = state["answers"][-1]
        body = {"text": user.text, "actions": list(user.actions), "env_continue": user.can_continue}
        ref = self.store.event(key, "user", "feedback", compact(body), reply_to=answer["ref"])
        answer["feedback"] = {"ref": ref, "reply_to": answer["ref"], **body}
        if user.text or user.can_continue:
            state["dialog"].append({"role": "user", "content": user.text})
        return "refine"

    def _refine(self, key, original, state, max_tokens):
        answer = state["answers"][-1]
        feedback = answer["feedback"]
        can_continue = bool(feedback and feedback["env_continue"] and len(state["answers"]) < self.limits.answers)
        cref = answer["context"]
        observed = {"request": state["request"], "round": len(state["answers"]),
                    "previous_view": state["view"], "answer": {"ref": answer["ref"], "text": answer["text"]},
                    "feedback": feedback, "can_continue": can_continue}
        if self.policy_version == CURRENT_POLICY:
            observed["answer"]["finish"] = answer["finish"]
            # The request is already present above. Represent its position by reference,
            # while showing the actual rendered supplement and any later protected turns.
            # The immutable context event contains the exact actor input.
            parts = json.loads(self.store.resolve(cref)["text"])
            start = 0
            for m in state["request"]:
                for i in range(start, len(parts)):
                    if parts[i].get("role") == m["role"] and parts[i].get("content") == m["text"]:
                        parts[i] = {"role": m["role"], "content_from": m["ref"]}
                        start = i + 1
                        break
            observed["delivered_context"] = {"ref": cref, "ref_only": True, "messages": parts}
        else:
            observed["delivered_context"] = {"ref": cref, "messages": json.loads(self.store.resolve(cref)["text"])}
        protected = None
        if can_continue:
            user = Feedback(feedback["text"], tuple(feedback["actions"]), True)
            protected = original + [{"role": "assistant", "content": answer["text"]},
                                    {"role": "user", "content": feedback_text(user)}]
        state["view"], state["supplement"] = self._decision(
            key, "refine", observed, state["view"], state["supplement"], state["decisions"],
            protected=protected, max_tokens=max_tokens)
        if not can_continue:
            return "done"
        state["protected"] = protected
        return "answer"

    @staticmethod
    def _report(key, state):
        return {"request_id": key, "first_response": state["answers"][0]["text"],
                "response": state["answers"][-1]["text"], "answers": state["answers"],
                "dialog": state["dialog"], "decisions": state["decisions"]}

    def serve(self, key, messages, feedback=None, *, max_tokens, frozen=False):
        original = public_messages(messages)
        if frozen and feedback is not None:
            raise ValueError("A frozen query accepts one answer and no feedback")
        # Some native MCQ templates place protected rules after the query. Qwen accepts a
        # single leading system role. Keep every rule, with its original order and authority.
        rules = [m["content"] for m in original if m["role"] == "system"]
        original = [m for m in original if m["role"] != "system"]
        if not original or original[-1]["role"] != "user" or max_tokens < 1:
            raise ValueError("An actionable request must contain a user query and allow an answer")
        if rules:
            original.insert(0, {"role": "system", "content": "\n\n".join(rules)})
        if frozen:
            with self.store.transaction(discard=True):
                if self.policy_version == CURRENT_POLICY and self.store.db.execute("SELECT 1 FROM inflight").fetchone():
                    raise ValueError("Frozen readout requires a completed service or history boundary")
                state = self._start(key, original, max_tokens)
                self._answer(key, state, max_tokens)
                result = self._report(key, state)
                result["messages"] = json.loads(self.store.resolve(state["answers"][0]["context"])["text"])
                result["manager_trace"] = [json.loads(self.store.resolve(d["ref"])["text"])
                                           for d in state["decisions"]]
                return result

        configuration = ["live", original, max_tokens, feedback is not None]
        if getattr(self.manager, "feedback_gate", False):
            configuration.append("feedback_gate")
        signature = self.signature(configuration)
        # Each feedback, accepted patch and the next phase are durable together. Retries
        # continue after the last committed phase without regenerating an archived reply.
        while True:
            with self.store.transaction():
                prior = self._existing(key, signature)
                if prior is not None:
                    return prior
                pending = self.store.db.execute("SELECT * FROM inflight WHERE slot=1").fetchone()
                if pending is None:
                    if self.before_root:
                        self.before_root(self, "prepare", False)
                    state = self._start(key, original, max_tokens)
                    phase = "answer"
                else:
                    if (pending["key"], pending["signature"]) != (key, signature):
                        raise ValueError(f"Resume active request {pending['key']!r} before starting another")
                    state, phase = json.loads(pending["state"]), pending["phase"]
                if phase == "answer":
                    self._answer(key, state, max_tokens)
                    phase = "feedback"
                elif phase == "feedback":
                    phase = self._receive(key, state, feedback)
                elif phase == "refine":
                    if self.before_root:
                        fb = state["answers"][-1].get("feedback")
                        self.before_root(self, "refine", bool(fb and fb["env_continue"] and
                                                             len(state["answers"]) < self.limits.answers))
                    phase = self._refine(key, original, state, max_tokens)
                else:
                    raise RuntimeError(f"Unknown stored service phase {phase!r}")
                if phase == "done":
                    result = self._report(key, state)
                    self.store.db.execute("INSERT INTO requests VALUES (?,?,?)", (key, signature, compact(result)))
                    self.store.db.execute("DELETE FROM inflight WHERE slot=1")
                    return result
                self.store.db.execute("INSERT OR REPLACE INTO inflight VALUES (1,?,?,?,?)",
                                      (key, signature, phase, compact(state)))

    def _terminal(self, key, obs, decisions):
        self._decision(key, "refine", {"can_continue": False, **obs}, [], "", decisions)

    def _ingest(self, key, signature, segments, apply):
        """Commit each terminal Refine before consuming the next archive segment."""
        with self.store.transaction():
            prior = self._existing(key, signature)
            if prior is not None:
                return prior
            row = self.store.db.execute("SELECT * FROM inflight").fetchone()
            if row and (row["key"], row["signature"], row["phase"]) != (key, signature, "ingest"):
                raise ValueError(f"Resume active request {row['key']!r} first")
            if not row:
                self.store.db.execute("INSERT INTO inflight VALUES (1,?,?,?,?)",
                                      (key, signature, "ingest", compact({"initial": [], "decisions": []})))
        for index, segment in enumerate(segments):
            with self.store.transaction():
                row = self.store.db.execute("SELECT * FROM inflight").fetchone()
                if row is None or (row["key"], row["signature"]) != (key, signature):
                    result = self._existing(key, signature)
                    if result is not None:
                        return result
                    raise RuntimeError("Archive cursor no longer matches the request")
                state = json.loads(row["state"])
                if index < len(state["decisions"]):
                    continue
                apply(segment, state)
                self.store.db.execute("UPDATE inflight SET state=? WHERE slot=1", (compact(state),))
        with self.store.transaction():
            prior = self._existing(key, signature)
            if prior is not None:
                return prior
            row = self.store.db.execute("SELECT state FROM inflight WHERE key=? AND signature=?", (key, signature)).fetchone()
            result = {"request_id": key, "decisions": json.loads(row[0])["decisions"]}
            self.store.db.execute("INSERT INTO requests VALUES (?,?,?)", (key, signature, compact(result)))
            self.store.db.execute("DELETE FROM inflight WHERE slot=1")
            return result

    def ingest_dialog(self, key, messages, actions=None, *, initial_count=None):
        """Archive actual messages in order and link each observed feedback to its original answer."""
        messages, actions = public_messages(messages), actions or {}
        if self.policy_version == CURRENT_POLICY:
            if initial_count is None:
                initial_count = next((i for i, m in enumerate(messages) if m["role"] == "assistant"), len(messages))
            if not 0 <= initial_count <= len(messages):
                raise ValueError("Initial prompt length is outside the recorded dialog")
            return self._ingest_recorded_turns(key, messages, actions, initial_count)

        def segments():
            chunk = []
            turn = 0
            for index, msg in enumerate(messages):
                if msg["role"] == "user" and chunk and chunk[-1]["role"] == "assistant":
                    yield chunk, Feedback(msg["content"], tuple(actions.get(turn, ())))
                    chunk = []
                    continue
                chunk.append(msg)
                if msg["role"] == "assistant":
                    turn += 1
                    next_is_user = index+1 < len(messages) and messages[index+1]["role"] == "user"
                    if not next_is_user and actions.get(turn):
                        yield chunk, Feedback("", tuple(actions[turn]))
                        chunk = []
            if chunk:
                yield chunk, None

        def apply(segment, state):
            chunk, feedback = segment
            events = [self._event(key, m["role"], "recorded_message", m["content"]) for m in chunk]
            if not state["decisions"]:
                for event in events:
                    if event["role"] == "assistant":
                        break
                    state["initial"].append(event)
            obs = {"mode": "recorded_observation", "request": state["initial"], "events": events,
                   "delivered_context": None, "feedback": None}
            if self.policy_version == CURRENT_POLICY and events and events[-1]["role"] == "assistant":
                obs["answer"] = events[-1]
            if feedback is not None:
                body = {"text": feedback.text, "actions": list(feedback.actions)}
                answer = events[-1]
                ref = self.store.event(key, "user", "feedback", compact(body), reply_to=answer["ref"])
                obs.update(mode="recorded_feedback", answer=answer,
                           feedback={"ref": ref, "reply_to": answer["ref"], **body})
            self._terminal(key, obs, state["decisions"])
        return self._ingest(key, self.signature(["dialog", messages, actions]), segments(), apply)

    def _ingest_recorded_turns(self, key, messages, actions, initial_count):
        def segments():
            start, i, turn = 0, initial_count, 0
            while i < len(messages):
                if messages[i]["role"] != "assistant":
                    i += 1
                    continue
                turn += 1
                answer_end = i + 1
                has_text = answer_end < len(messages) and messages[answer_end]["role"] == "user"
                action = tuple(actions.get(turn, ()))
                feedback = (Feedback(messages[answer_end]["content"] if has_text else "", action)
                            if has_text or action else None)
                yield messages[start:i], messages[i], feedback
                start = i = answer_end + int(has_text)
            if start < len(messages):
                yield messages[start:], None, None

        def apply(segment, state):
            before, message, feedback = segment
            visible = [self._event(key, m["role"], "recorded_message", m["content"]) for m in before]
            if not state["decisions"]:
                state["initial"], visible = visible[:initial_count], visible[initial_count:]
            # A follow-up is both feedback about the preceding answer and the input
            # for the next recorded answer. Retain that connection across Refines.
            prior_turn = state.get("prior_turn", [])
            events = []
            for ref in prior_turn:
                record = self.store.resolve(ref)
                events.append({k: record[k] for k in ("ref", "role", "kind", "text", "reply_to")})
            events.extend(visible)
            obs = {"mode": "recorded_observation", "request": state["initial"], "events": events,
                   "delivered_context": None, "feedback": None}
            if message is not None:
                antecedent = next((event["ref"] for event in reversed(state["initial"] + events)
                                   if event["role"] == "user"), None)
                answer = self._event(key, "assistant", "recorded_message", message["content"], reply_to=antecedent)
                obs["answer"] = {**answer, "reply_to": antecedent}
                state["prior_turn"] = [answer["ref"]]
                if feedback is not None:
                    body = {"text": feedback.text, "actions": list(feedback.actions)}
                    ref = self.store.event(key, "user", "feedback", compact(body), reply_to=answer["ref"])
                    obs.update(mode="recorded_feedback", feedback={"ref": ref, "reply_to": answer["ref"], **body})
                    state["prior_turn"].append(ref)
            self._terminal(key, obs, state["decisions"])

        inferred = next((i for i, m in enumerate(messages) if m["role"] == "assistant"), len(messages))
        signature = self.signature(["dialog", messages, actions] + ([initial_count] if initial_count != inferred else []))
        return self._ingest(key, signature, segments(), apply)

    def ingest_history(self, key, messages, *, block_tokens=4096):
        """Ingest just this prefix; fragments of oversized messages preserve original character offsets."""
        messages = public_messages(messages)
        def size(parts):
            return self.store.counter.count(compact([{"role":r,"content":s} for _,r,s,_ in parts]))

        def blocks():
            block = []
            for ordinal, msg in enumerate(messages):
                role, text = msg["role"], msg["content"]
                whole = (ordinal, role, text, 0)
                if block and size(block + [whole]) > block_tokens:
                    yield block
                    block = []
                if size([whole]) <= block_tokens:
                    block.append(whole)
                    continue
                start = 0
                while start < len(text):
                    low, high = start, len(text)
                    while low < high:
                        mid = (low + high + 1) // 2
                        if size([(ordinal, role, text[start:mid], start)]) <= block_tokens:
                            low = mid
                        else:
                            high = mid - 1
                    if low == start:
                        raise ValueError("History block capacity is too small for a single character")
                    block.append((ordinal, role, text[start:low], start))
                    start = low
                    if start < len(text):
                        yield block
                        block = []
            if block:
                yield block

        def apply(block, state):
            events = [self._event(key, role, "history", body, origin=f"{key}/message/{ordinal}", origin_start=start)
                      for ordinal, role, body, start in block]
            self._terminal(key, {"mode":"history_block", "events":events, "delivered_context":None,
                                 "feedback":None}, state["decisions"])
        return self._ingest(key, self.signature(["history", block_tokens, messages]), blocks(), apply)


class MManager(ContinualTF):
    """December 8 service policy over the caller's per-stream store."""

    def __init__(self, store, manager_chat, actor_chat, actor_counter, *, limits=Limits(),
                 before_root=None, after_decision=None, collect_decisions=False, actor_rendering="evidence",
                 feedback_gate=True):
        super().__init__(store, manager_chat, actor_chat, actor_counter, limits=limits,
                         policy_version=CURRENT_POLICY, before_root=before_root,
                         after_decision=after_decision, collect_decisions=collect_decisions,
                         actor_rendering=actor_rendering)
        self.manager.feedback_gate = feedback_gate
