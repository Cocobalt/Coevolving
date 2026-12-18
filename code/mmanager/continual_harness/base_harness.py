"""One shared budget and one frozen manager per feedback or preparation decision."""
import json

from jsonschema import Draft202012Validator

from .coevolution import PolicyCycle
from .storage import InvalidAction, compact

PROTOCOL = "feedback_case_base_v1"
SCOPED_PROTOCOL = "scoped_rules_v1"
INDUCTION_PROTOCOL = "feedback_induction_v2"
COEVOLVING = "scoped_induction_coevolving"
FEEDBACK = "scoped_induction_feedback"
FEEDBACK_PROTOCOL = "feedback_semantic_v2"
JOINT_FEEDBACK_PROTOCOL = "feedback_joint_v1"


def feedback_protocol(joint):
    return JOINT_FEEDBACK_PROTOCOL if joint else FEEDBACK_PROTOCOL


INDUCTION_MODES = ("scoped_induction_cases", "scoped_induction_frozen", "scoped_induction", COEVOLVING, FEEDBACK)
SCOPED_MODES = ("scoped_cases", "scoped_frozen", "scoped_tf", *INDUCTION_MODES)
MODES = ("base_tf", "case_rag", *SCOPED_MODES)


class Stage:
    def __init__(self, manager, role, observed):
        self.manager = manager
        self.used = dict(tool_calls=0, read_tokens=0, output_tokens=0, input_tokens=0, manager_calls=0)
        self.trace = dict(role=role, policy_version="continual-1208", base_harness=manager.base_harness,
                          steps=[], usage=self.used, changed=[])
        self.cycle = PolicyCycle(manager, role == "prepare", observed, self.used, self.trace)
        self.scoped = manager.base_harness in SCOPED_MODES
        self.induction = manager.base_harness in INDUCTION_MODES
        self.trace["evolution_protocol"] = INDUCTION_PROTOCOL if self.induction else SCOPED_PROTOCOL if self.scoped else PROTOCOL
        if manager.base_harness == FEEDBACK:
            self.trace["evolution_protocol"] = feedback_protocol(manager.joint_feedback)
        self.pages = []

    @property
    def tools_left(self):
        return self.manager.limits.tools - self.used["tool_calls"]

    @property
    def read_left(self):
        return self.manager.limits.read - self.used["read_tokens"]

    @property
    def output_left(self):
        return self.manager.limits.output - self.used["output_tokens"]

    def charge(self, tool, count=1, **details):
        if not 0 < count <= self.tools_left:
            raise InvalidAction("Stage tool budget exhausted")
        self.used["tool_calls"] += count
        self.trace["steps"].append(dict(tool=tool, charged_calls=count, **details))

    def read(self, value):
        cost = self.manager.counter.count(compact(value))
        if cost > self.read_left:
            raise InvalidAction("Stage read budget exhausted")
        self.used["read_tokens"] += cost

    def load_policies(self):
        if self.scoped or self.manager.base_harness == "case_rag":
            return
        reserve = 2 if self.cycle.prepare else 1
        self.pages = self.cycle.observations(reserve_tools=reserve)
        self.trace["policy_pages"] = self.pages

    def call(self, name, system, payload, schema, *, max_tokens=None):
        limit = self.output_left if max_tokens is None else min(max_tokens, self.output_left)
        if limit <= 0:
            raise InvalidAction("Stage generation budget exhausted")
        budget = dict(tools=self.tools_left, read=self.read_left, output=self.output_left, this_call=limit)
        user = payload if isinstance(payload, str) else compact({**payload, "budget":budget})
        messages = [{"role":"system", "content":system}, {"role":"user", "content":user}]
        reply = self.manager.chat(messages, limit, response_schema=schema)
        raw = reply.text or ""
        cost = max(self.manager.counter.count(raw), reply.output_tokens)
        self.used["input_tokens"] += reply.input_tokens
        self.used["output_tokens"] += cost
        self.used["manager_calls"] += 1
        step = dict(tool=name, output=raw, input_tokens=reply.input_tokens, output_tokens=cost, finish=reply.finish)
        self.trace["steps"].append(step)
        if self.manager.on_step is not None:
            self.manager.on_step(dict(role=self.trace["role"], messages=messages, response_schema=schema, **step))
        if reply.finish != "stop" or cost > limit:
            raise InvalidAction(f"Incomplete {name} output ({reply.finish})")
        try:
            obj = json.loads(raw)
        except ValueError as exc:
            raise InvalidAction(f"Malformed {name} output") from exc
        if not Draft202012Validator(schema).is_valid(obj):
            raise InvalidAction(f"Invalid {name} fields or references")
        return obj


def decide(manager, role, observed, previous_view, previous_text):
    stage = Stage(manager, role, observed)
    trace = stage.trace
    prepare = role == "prepare"
    view, text = ([], "") if prepare else (previous_view, previous_text)
    try:
        if prepare:
            from .base_prepare import prepare as compile_context
            stage.load_policies()
            view, text = compile_context(stage, observed)
        elif manager.base_harness in ("case_rag", "scoped_cases", "scoped_frozen"):
            trace.update(status="accepted", outcome="archive_only")
        elif not stage.cycle.linked:
            trace.update(status="accepted", outcome="no_linked_feedback")
        elif not (observed["feedback"].get("text") or "").strip():
            trace.update(status="accepted", outcome="implicit_outcome_only")
        elif manager.base_harness == FEEDBACK:
            from .feedback_update import update
            update(stage, observed, joint=manager.joint_feedback)
        else:
            if stage.induction:
                from .induction import update
            else:
                from .base_update import update
            stage.load_policies()
            update(stage, observed)
    except InvalidAction as exc:
        trace.update(status="noop", reason=str(exc), outcome="failed")
    return view, text, trace
