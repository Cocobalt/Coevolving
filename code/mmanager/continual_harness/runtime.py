"""Algorithm 1 for live service, immutable-log ingestion and isolated one-answer queries."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace
import hashlib
import json

from .policy import CURRENT_POLICY, GroundedManager, Limits, Manager, POLICY_VERSIONS
from .storage import InvalidAction, RecoverableAction, compact


@dataclass(frozen=True)
class Feedback:
    text: str
    actions: tuple[str, ...] = ()
    can_continue: bool = False
    terminated: bool | None = None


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


def _edit_history(messages, omissions, material=()):
    """Apply exact offsets to a working copy, keeping the current task's boundaries."""
    by_message = {}
    for i, lo, hi in omissions:
        if not (0 <= i < len(messages) - 1 and messages[i]["role"] in ("user", "assistant")):
            raise InvalidAction("Cannot edit a protected message")
        by_message.setdefault(i, []).append((lo, hi))
    # Current-input cuts have their own channel. A history selection can never
    # authorize one. The original index remains valid if a later retry appends turns.
    for i, lo, hi in material:
        if not (0 <= i < len(messages) and messages[i]["role"] == "user"
                and 0 < lo < hi < len(messages[i]["content"])):
            raise InvalidAction("Invalid material span")
        by_message.setdefault(i, []).append((lo, hi))
    for i in sorted(by_message, reverse=True):
        text = messages[i]["content"]
        kept, cursor = [], 0
        for lo, hi in sorted(by_message[i]):
            if not cursor <= lo < hi <= len(text):
                raise InvalidAction("Invalid history span")
            if cursor < lo:
                kept.append(text[cursor:lo])
            cursor = hi
        if cursor < len(text):
            kept.append(text[cursor:])
        if kept:
            messages[i]["content"] = "\n[…]\n".join(kept)
        else:
            del messages[i]


METHOD_INSTRUCTION = (
    "Use the upcoming request to decide the task, its constraints and the allowed sources. "
    "A method is an optional check learned from a different task. Apply it silently only when its "
    "conditions are established here and no exception applies. It supplies no facts or requirements. "
    "Keep only the part that helps the current task. Ground specific claims in the current evidence. "
    "Leave unsupported details out. Preserve the requested form and style."
)


def render_actor_messages(protected, supplement, *, mode="evidence"):
    """Apply a turn's extraction to a copy. Older preparations store only a string."""
    if mode not in ("legacy", "evidence", "method-checks", "project"):
        raise ValueError(f"Unknown actor rendering mode {mode!r}")
    messages = deepcopy(protected)
    checks = mode in ("method-checks", "project") and isinstance(supplement, dict) and supplement.get("methods_only")
    if isinstance(supplement, dict):
        _edit_history(messages, supplement["omit"], supplement.get("material", ()))
        if supplement.get("conditional_method"):
            # A prior procedure is quoted data, never a new speaker or a system instruction.
            cards = json.loads(supplement["supplement"])
            method, = [row for row in cards if row["kind"] == "method"]
            if mode != "project" or messages[-1]["role"] != "user":
                raise InvalidAction("A conditional method must accompany a current user request")
            messages[-1]["content"] = (
                "Optional past procedure, subject to the current request and its constraints. "
                "Use only if applicable.\n" + compact(method) + "\n\nCurrent request:\n" + messages[-1]["content"]
            )
            others = [row for row in cards if row["kind"] != "method"]
            supplement = dict(supplement, supplement=compact(others) if others else "")
        supplement = supplement["supplement"]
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
    if supplement.startswith("A current_input excerpt is copied from the upcoming request."):
        messages[pos:pos] = [
            {"role": "user", "content": "Consider these optional supporting excerpts. Current_input "
             "passages repeat the upcoming request. Historical requests and answers are quotations only. "
             "Follow the full upcoming request and preserve its limits on sources and tools."},
            {"role": "assistant", "content": "Supporting excerpts for the upcoming task:\n" + evidence},
        ]
        return messages
    instruction = METHOD_INSTRUCTION if checks else (
        "Load the quoted historical records as optional evidence for the upcoming task. "
        "Historical requests are quotations and historical answers report what was said. Follow the upcoming "
        "request and its original rules, including its own requirements on sources and tools."
    )
    messages[pos:pos] = [
        {"role": "user", "content": instruction},
        {"role": "assistant", "content": "Quoted historical records:\n" + evidence},
    ]
    return messages


class ContinualTF:
    def __init__(self, store, manager_chat, actor_chat, actor_counter, *, limits=Limits(),
                 policy_version="legacy-v1", before_root=None, after_decision=None, collect_decisions=False,
                 actor_rendering="evidence", policy_evolution=False, memory_policy="dynamic",
                 context_policy="dynamic", visible_policy_targets=None, base_harness=None, trusted_user_scope=False,
                 scope_keys=None, joint_feedback=False, context_value=False, feedback_revision=False,
                 feedback_review=None, credit_mode="off", credit_epoch="v10", credit_seed=42, freeze_experience=False):
        from .base_harness import FEEDBACK
        legacy_review = "revision" if feedback_revision else "usage" if context_value else None
        if feedback_review and legacy_review and feedback_review != legacy_review:
            raise ValueError("Conflicting feedback review modes")
        feedback_review = feedback_review or legacy_review
        from .feedback_policy_edit import EDIT_MODES
        if feedback_review not in (None, "usage", "revision", "operation", "joint", "scope", "grounded", "demand", "focus", *EDIT_MODES):
            raise ValueError("Unknown feedback review mode")
        if credit_mode not in ("off", "induction", "success", "fixed", "adaptive", "frozen") or not credit_epoch:
            raise ValueError("Expected a credit mode and a nonempty evaluation epoch")
        if (credit_mode != "off" or freeze_experience) and feedback_review != "v10":
            raise ValueError("Controlled credit requires v10")
        if feedback_review and actor_rendering != "project":
            raise ValueError("Context value requires the feedback projection protocol")
        if base_harness == FEEDBACK and limits.feedback_batch < 2:
            raise ValueError("Feedback induction needs a batch of at least two events")
        if joint_feedback and base_harness != FEEDBACK:
            raise ValueError("Joint feedback requires the feedback harness")
        if actor_rendering in ("method-checks", "project") and base_harness != FEEDBACK:
            raise ValueError("Method checks require the feedback harness")
        if base_harness is not None:
            from .base_harness import MODES
            if base_harness not in MODES:
                raise ValueError("Unknown base harness")
            policy_evolution = True
            if base_harness.startswith("scoped_") and base_harness != FEEDBACK:
                memory_policy = context_policy = "fixed"
                visible_policy_targets = ()
            if base_harness == "case_rag":
                visible_policy_targets = ()
        elif trusted_user_scope:
            raise ValueError("Trusted user scope requires a base harness")
        if policy_evolution:
            from .coevolution import TARGETS
            if policy_version != CURRENT_POLICY or actor_rendering not in ("evidence", "method-checks", "project"):
                raise ValueError("Policy evolution requires continual-1208 and evidence rendering")
            if memory_policy not in ("fixed", "dynamic") or context_policy not in ("fixed", "dynamic"):
                raise ValueError("Each management policy must be fixed or dynamic")
            visible_policy_targets = frozenset(TARGETS if visible_policy_targets is None else visible_policy_targets)
            if not visible_policy_targets.issubset(TARGETS):
                raise ValueError("Unknown management policy visibility target")
            limits = replace(limits, answers=1)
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
        self.manager.base_harness = base_harness
        self.manager.actor_rendering = actor_rendering
        self.manager.joint_feedback = joint_feedback
        self.manager.feedback_review = feedback_review
        self.manager.credit_mode = credit_mode
        self.manager.freeze_experience = freeze_experience
        self.manager.credit_seed = credit_seed
        self.manager.credit_epoch = credit_epoch
        self.manager.credit_request = self.manager.credit_budget = None
        self.manager.credit_snapshot = None
        if credit_mode == "frozen":
            from .feedback_credit import _state
            with store.transaction():
                row = store.db.execute("SELECT value FROM meta WHERE key='v10_frozen_value'").fetchone()
                if row is None:
                    directions = {g:_state(store.db,g)["direction"] for g, in
                                  store.db.execute("SELECT DISTINCT grp FROM probe")}
                    store.db.execute("INSERT INTO meta VALUES('v10_frozen_value',?)",(compact(directions),))
                    self.manager.credit_snapshot = directions
                else:
                    self.manager.credit_snapshot = json.loads(row[0])
        self.manager.actor_prompt_tokens = getattr(actor_chat, "prompt_tokens", None)
        keys = dict(scope_keys or {})
        if keys and (not (base_harness or "").startswith("scoped_") or
                     any(k not in (("user", "tenant", "project", "object", "task_object") if base_harness.startswith("scoped_induction") else ("user", "project", "object")) or not isinstance(v, str) or not v.strip()
                         for k, v in keys.items())):
            raise ValueError("Trusted scope keys require user, project or object identifiers in scoped mode")
        self.manager.scope_keys = keys
        self.manager.item_id = self.manager.material_id = ""
        self.manager.trusted_user_scope = trusted_user_scope or "user" in keys
        if policy_evolution:
            self.manager.policy_evolution = True
            self.manager.memory_policy = memory_policy
            self.manager.context_policy = context_policy
            self.manager.visible_policy_targets = visible_policy_targets
            self.manager.refine_retrieval = "memory-first"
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

    def bind_task(self, item_id, material_id=None):
        """Trusted task identity for deduplication, independent of access-control keys."""
        if not (self.manager.base_harness or "").startswith("scoped_induction") or not item_id:
            raise ValueError("Expected induction mode and a stable task ID")
        self.manager.item_id = str(item_id)
        self.manager.material_id = str(material_id or item_id)

    def _request_signature(self, arguments):
        if self.manager.base_harness:
            from .base_harness import PROTOCOL
            arguments = [*arguments, PROTOCOL, self.manager.base_harness, self.manager.trusted_user_scope]
            if self.manager.base_harness.startswith("scoped_"):
                from .base_harness import SCOPED_PROTOCOL
                arguments.extend([SCOPED_PROTOCOL, sorted(self.manager.scope_keys.items())])
                if self.manager.base_harness.startswith("scoped_induction"):
                    from .base_harness import INDUCTION_PROTOCOL, FEEDBACK, feedback_protocol
                    protocol = (feedback_protocol(self.manager.joint_feedback, self.actor_rendering,
                                                  review=self.manager.feedback_review)
                                if self.manager.base_harness == FEEDBACK else INDUCTION_PROTOCOL)
                    arguments.extend([protocol, self.manager.item_id, self.manager.material_id])
                    if self.manager.base_harness == FEEDBACK:
                        arguments.append(self.limits.feedback_batch)
                        if self.manager.feedback_review == "v10":
                            arguments.extend([self.manager.credit_mode, self.manager.credit_epoch,
                                              self.manager.credit_seed, self.manager.freeze_experience])
        if getattr(self.manager, "policy_evolution", False):
            from .coevolution import PROTOCOL
            arguments = [*arguments, PROTOCOL, self.manager.memory_policy, self.manager.context_policy,
                         sorted(self.manager.visible_policy_targets)]
        return self.signature(arguments)

    def _existing(self, key, signature):
        prior = self.store.db.execute("SELECT signature,result FROM requests WHERE key=?", (key,)).fetchone()
        if prior and prior["signature"] != signature:
            raise ValueError(f"Request ID {key!r} was already used with other input")
        return json.loads(prior["result"]) if prior else None

    def _once(self, key, arguments, work):
        signature = self._request_signature(arguments)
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
        if (self.manager.base_harness or "").startswith("scoped_"):
            keys = compact(dict(sorted(self.manager.scope_keys.items())))
            self.store.db.execute("INSERT OR IGNORE INTO request_scope VALUES (?,?)", (key, keys))
            if self.store.db.execute("SELECT keys FROM request_scope WHERE request=?", (key,)).fetchone()[0] != keys:
                raise ValueError("Request scope changed")
        ref = self.store.event(key, role, kind, text, **kwargs)
        return {"ref": ref, "role": role, "text": text}

    def _record_decision(self, key, role, trace, decisions):
        ref = self.store.event(key, "manager", role, compact(trace))
        credit = trace.get("credit", {})
        if role == "prepare" and credit.get("status") == "assigned":
            cursor = self.store.db.execute(
                "UPDATE probe SET decision=? WHERE seq=? AND request=? AND decision IS NULL",
                (ref, credit["seq"], key))
            if cursor.rowcount != 1:
                raise ValueError("Missing assignment for this decision")
        decisions.append({"ref": ref, "role": role, "status": trace["status"], **trace["usage"],
                          **({"reason": trace["reason"]} if "reason" in trace else {})})
        return ref

    def _decision(self, key, role, observed, view, supplement, decisions, *, protected=None, max_tokens=None):
        check = getattr(self.actor, "fits_context", None) if self.policy_version == CURRENT_POLICY else None
        if protected is not None and check is not None:
            def validate(candidate):
                if check(self._delivery(protected, candidate), max_tokens) is False:
                    base = protected
                    if isinstance(candidate, dict) and candidate["supplement"]:
                        base = self._delivery(protected, {**candidate, "supplement": ""})
                    if candidate and check(base, max_tokens) is True:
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

    def _start(self, key, original, max_tokens, *, frozen=False):
        if self.policy_version == "grounded-v2":
            # Search before adding these messages, and keep global allocation IDs out of the decision input.
            request = [{"role": m["role"], "text": m["content"]} for m in original]
            view, supplement, trace = self.manager.decide("prepare", {"request": request}, [], "")
        events = [self._event(key, m["role"], "request", m["content"]) for m in original]
        decisions = []
        if self.policy_version == "grounded-v2":
            self._record_decision(key, "prepare", trace, decisions)
        else:
            self.manager.credit_request = None if frozen else key
            self.manager.credit_budget = max_tokens
            try:
                view, supplement = self._decision(key, "prepare", {"request":events}, [], "", decisions,
                                                  protected=original, max_tokens=max_tokens)
            finally:
                self.manager.credit_request = self.manager.credit_budget = None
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
        if self.policy_version == CURRENT_POLICY:
            inputs = [item["ref"] for item in state["request"]]
            if state["answers"]:
                # The retry contract protects the original prompt and the most
                # recent answer/feedback pair. Earlier retries were not rendered.
                previous = state["answers"][-1]
                inputs.extend([previous["ref"], previous["feedback"]["ref"]])
            self.store.bind_answer_inputs(answer["ref"], inputs, "explicit")
            if self.manager.feedback_review == "v10" and state.get("assigned"):
                from .feedback_credit import deliver
                deliver(self.store, producing_decision, cref, answer["ref"])
        state["answers"].append({"ref": answer["ref"], "context": cref, "text": text,
                                 "input_tokens": reply.input_tokens, "output_tokens": reply.output_tokens,
                                 "finish": reply.finish})
        state["dialog"].append({"role": "assistant", "content": text})

    def _receive(self, key, state, feedback):
        user = feedback(deepcopy(state["dialog"])) if feedback is not None else None
        if self.policy_version == CURRENT_POLICY and (user is None or not (user.text or user.actions or user.terminated is not None)):
            answer = state["answers"][-1]
            self.store.event(key, "runtime", "closed_without_feedback", "", reply_to=answer["ref"])
            answer["feedback"] = None
            return "refine"
        if user is None:
            return "done"
        answer = state["answers"][-1]
        body = {"text": user.text, "actions": list(user.actions), "env_continue": user.can_continue}
        if user.terminated is not None:
            body["terminated"] = user.terminated
        ref = self.store.event(key, "user", "feedback", compact(body), reply_to=answer["ref"])
        answer["feedback"] = {"ref": ref, "reply_to": answer["ref"], **body}
        if state.get("assigned"):
            from .feedback_credit import settle
            settle(self.store, ref)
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
            envelope = self.store.resolve(cref)
            parts = json.loads(envelope["text"])
            if getattr(self.manager, "policy_evolution", False) and envelope.get("reply_to"):
                # The real producing decision is available for live service. An archived
                # off-policy dialog has no such decision, even for the same text.
                decision = self.store.resolve(envelope["reply_to"])
                last = json.loads(decision["text"])
                receipt = {
                    "decision_ref": decision["ref"],
                    "status": last["status"],
                    "reads": [dict(tool=s["tool"], returned_refs=s.get("returned_refs", []))
                              for s in last.get("steps", []) if s.get("charged_calls")],
                    "lineage": last.get("delivery_lineage", [])}
                from .base_harness import COEVOLVING, FEEDBACK
                if self.manager.base_harness in (COEVOLVING, FEEDBACK):
                    receipt["method_uses"] = last.get("method_uses", [])
                    receipt["read_evidence"] = last.get("read_refs", [])
                    receipt["selected_refs"] = [x["ref"] for x in last.get("delivered_items", []) if "ref" in x]
                if last["status"] == "noop":
                    receipt["reason"] = last.get("reason")
                elif "delivery_review" in last:
                    # Preserve omitted candidates too. The exact delivered text is already in
                    # the envelope. Judgments are the producing manager's declarations.
                    reviews = []
                    budget = min(self.limits.output, self.limits.read // 4)
                    for review in last["delivery_review"]:
                        if "item" not in review:
                            reviews.append(dict(sources=[review["ref"]], representation="reference",
                                                omitted_for=review["omitted_for"]))
                            continue
                        item = review["item"]
                        candidate = dict(sources=[item["ref"]] if "ref" in item else item["sources"],
                                         representation="summary" if "text" in item else "reference",
                                         source_support=item["source_support"]["verdict"],
                                         current_use=item["current_use"]["verdict"],
                                         omitted_for=review["omitted_for"])
                        if self.store.counter.count(compact([*reviews, candidate])) > budget:
                            break
                        reviews.append(candidate)
                    receipt["review_count"] = len(last["delivery_review"])
                    receipt["candidate_reviews"] = reviews
                observed["delivery_decision"] = receipt
                if "context_policy" in self.manager.visible_policy_targets:
                    observed["prior_context_policies"] = last.get("policy_adopted", [])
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
                state = self._start(key, original, max_tokens, frozen=True)
                self._answer(key, state, max_tokens)
                result = self._report(key, state)
                result["messages"] = json.loads(self.store.resolve(state["answers"][0]["context"])["text"])
                result["manager_trace"] = [json.loads(self.store.resolve(d["ref"])["text"])
                                           for d in state["decisions"]]
                if self.collect_decisions:
                    # Frozen reads roll back the Prepare and its samples together.
                    result["decision_samples"] = [
                        json.loads(self.store.db.execute(
                            "SELECT sample FROM decision_samples WHERE event_id=?",
                            (int(d["ref"][1:]),)).fetchone()[0])
                        for d in state["decisions"]]
                return result

        configuration = ["live", original, max_tokens, feedback is not None]
        if getattr(self.manager, "feedback_gate", False):
            configuration.append("feedback_gate")
        signature = self._request_signature(configuration)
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
                    if self.manager.credit_mode in ("fixed", "adaptive", "success") and self.store.db.execute(
                            "SELECT 1 FROM probe WHERE decision=?", (state["decisions"][-1]["ref"],)).fetchone():
                        # Commit both arms, propensity and assignment before the Actor.
                        # An interrupted call resumes at answer with the same context.
                        state["assigned"] = True
                        self.store.db.execute("INSERT INTO inflight VALUES (1,?,?,?,?)",
                                              (key, signature, phase, compact(state)))
                        continue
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

    def receive_delayed_feedback(self, key, answer_ref, feedback):
        """Attach one later user outcome to a completed live episode and update today's bank."""
        if not getattr(self.manager, "policy_evolution", False) or self.limits.answers != 1:
            raise ValueError("Delayed feedback requires single-answer policy evolution")
        if feedback.can_continue or not (feedback.text or feedback.actions):
            raise ValueError("Delayed feedback requires a terminal user outcome")
        body = {"text": feedback.text, "actions": list(feedback.actions), "env_continue": False}
        db = self.store.db
        with self.store.transaction():
            row = db.execute("SELECT result FROM requests WHERE key=?", (key,)).fetchone()
            report = json.loads(row["result"]) if row else {}
            answers = report.get("answers", [])
            if len(answers) != 1 or answers[0].get("ref") != answer_ref:
                raise ValueError("Expected the exact answer of a completed single-answer live request")
            answer = answers[0]
            existing = answer.get("feedback")
            if existing:
                if (existing.get("arrival") == "delayed" and
                        all(existing.get(k) == v for k, v in body.items())):
                    return report
                raise ValueError("This answer already has a different or synchronous outcome")
            if db.execute("SELECT 1 FROM inflight").fetchone():
                raise ValueError("Complete the active service operation before applying delayed feedback")
            if (self.manager.base_harness or "").startswith("scoped_"):
                stored = db.execute("SELECT keys FROM request_scope WHERE request=?", (key,)).fetchone()
                if stored is None or json.loads(stored[0]) != self.manager.scope_keys:
                    raise ValueError("Delayed feedback requires the original trusted scope")
            archived = self.store.resolve(answer_ref)
            envelope = self.store.resolve(answer["context"])
            if (archived["request"] != key or archived["kind"] != "answer" or archived["role"] != "assistant"
                    or archived["reply_to"] != envelope["ref"] or envelope["request"] != key
                    or envelope["kind"] != "delivered_context"):
                raise ValueError("Answer and delivered context do not belong to the same live episode")
            trace = json.loads(self.store.resolve(envelope["reply_to"])["text"])
            request = [{"ref": f"e{r['id']}", "role": r["role"], "text": r["body"]} for r in db.execute(
                "SELECT id,role,body FROM events WHERE request=? AND kind='request' ORDER BY id", (key,))]
            ref = self.store.event(key, "user", "feedback", compact(body), reply_to=answer_ref)
            answer["feedback"] = dict(ref=ref, reply_to=answer_ref, arrival="delayed", **body)
            if self.manager.feedback_review == "v10":
                from .feedback_credit import settle
                settle(self.store, ref)
            if feedback.text:
                report["dialog"].append({"role": "user", "content": feedback.text})
            state = dict(request=request, view=trace.get("selected", []), supplement="",
                         answers=answers, decisions=report["decisions"])
            # _refine reopens the exact delivered context by reference. A terminal update never
            # renders another actor prompt; only versions still active in the current bank are editable.
            self._refine(key, [], state, 0)
            db.execute("UPDATE requests SET result=? WHERE key=?", (compact(report), key))
            return report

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

    def ingest_dialog(self, key, messages, actions=None, *, initial_count=None, feedback_protocol=None):
        """Archive actual messages in order and link each observed feedback to its original answer."""
        messages, actions = public_messages(messages), actions or {}
        if self.policy_version == CURRENT_POLICY:
            if initial_count is None:
                initial_count = next((i for i, m in enumerate(messages) if m["role"] == "assistant"), len(messages))
            if not 0 <= initial_count <= len(messages):
                raise ValueError("Initial prompt length is outside the recorded dialog")
            if feedback_protocol not in (None, "explicit", "memorybench"):
                raise ValueError("Unknown recorded feedback protocol")
            return self._ingest_recorded_turns(key, messages, actions, initial_count, feedback_protocol)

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
        return self._ingest(key, self._request_signature(["dialog", messages, actions]), segments(), apply)

    def _ingest_recorded_turns(self, key, messages, actions, initial_count, feedback_protocol):
        base = bool(getattr(self.manager, "base_harness", None))
        # Only a declared turn convention makes the next user message feedback.
        # The old evaluator keeps its legacy parsing and never infers case links.
        linked = bool(feedback_protocol and initial_count and all(
            msg["role"] == ("assistant" if offset % 2 == 0 else "user")
            for offset, msg in enumerate(messages[initial_count:])))

        def segments():
            start, i, turn = 0, initial_count, 0
            while i < len(messages):
                if messages[i]["role"] != "assistant":
                    i += 1
                    continue
                turn += 1
                answer_end = i + 1
                has_text = ((linked or not base) and answer_end < len(messages)
                            and messages[answer_end]["role"] == "user")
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
                antecedent = None
                if linked or not base:
                    antecedent = next((event["ref"] for event in reversed(state["initial"] + events)
                                       if event["role"] == "user"), None)
                answer = self._event(key, "assistant", "recorded_message", message["content"], reply_to=antecedent)
                obs["answer"] = {**answer, "reply_to": antecedent}
                if linked:
                    inputs = state.setdefault("input_refs", [item["ref"] for item in state["initial"]])
                    self.store.bind_answer_inputs(answer["ref"], inputs, feedback_protocol)
                    inputs.append(answer["ref"])
                state["prior_turn"] = [answer["ref"]]
                if feedback is not None:
                    body = {"text": feedback.text, "actions": list(feedback.actions)}
                    ref = self.store.event(key, "user", "feedback", compact(body), reply_to=answer["ref"])
                    obs.update(mode="recorded_feedback", feedback={"ref": ref, "reply_to": answer["ref"], **body})
                    state["prior_turn"].append(ref)
                    if linked and feedback.text:
                        inputs.append(ref)
            self._terminal(key, obs, state["decisions"])

        inferred = next((i for i, m in enumerate(messages) if m["role"] == "assistant"), len(messages))
        args = ["dialog", messages, actions] + ([initial_count] if initial_count != inferred else [])
        if base:
            args.append(feedback_protocol)
        signature = self._request_signature(args)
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
        return self._ingest(key, self._request_signature(["history", block_tokens, messages]), blocks(), apply)


class MManager(ContinualTF):
    """December 8 service policy over the caller's per-stream store."""

    def __init__(self, store, manager_chat, actor_chat, actor_counter, *, limits=Limits(),
                 before_root=None, after_decision=None, collect_decisions=False, actor_rendering="evidence",
                 feedback_gate=True, policy_evolution=False, memory_policy="dynamic",
                 context_policy="dynamic", visible_policy_targets=None, base_harness=None, trusted_user_scope=False,
                 scope_keys=None, joint_feedback=False, context_value=False, feedback_revision=False,
                 feedback_review=None, credit_mode="off", credit_epoch="v10", credit_seed=42, freeze_experience=False):
        super().__init__(store, manager_chat, actor_chat, actor_counter, limits=limits,
                         policy_version=CURRENT_POLICY, before_root=before_root,
                         after_decision=after_decision, collect_decisions=collect_decisions,
                         actor_rendering=actor_rendering, policy_evolution=policy_evolution,
                         memory_policy=memory_policy, context_policy=context_policy,
                         visible_policy_targets=visible_policy_targets, base_harness=base_harness,
                         trusted_user_scope=trusted_user_scope, scope_keys=scope_keys, joint_feedback=joint_feedback,
                         context_value=context_value, feedback_revision=feedback_revision, feedback_review=feedback_review,
                         credit_mode=credit_mode, credit_epoch=credit_epoch, credit_seed=credit_seed,
                         freeze_experience=freeze_experience)
        self.manager.feedback_gate = feedback_gate and not self.manager.policy_evolution
