"""Two fixed roles of one frozen manager. All side effects happen at the final joint action."""
from __future__ import annotations

from dataclasses import dataclass
import json

from .storage import EVENT, MEMORY, InvalidAction, compact


@dataclass(frozen=True)
class Limits:
    output: int = 2048
    read: int = 8192
    tools: int = 4
    view: int = 8192
    memory: int = 32768
    answers: int = 3
    retries: int = 1  # recoverable commit rejections absorbed before the joint NOOP
    feedback_batch: int = 6  # eligible feedback events per protected stream, not answer retries


TOOLS = """
Return exactly one JSON object each time. To retrieve, use
{"tool":"search","target":"memory","query":"..."} or use target "source" for original events.
{"tool":"open","refs":["ref"],"neighbors":false} opens records or source fragments.
A versioned memory reference looks like m1@1. A source e1:0-30 is an exact character span of event e1.
Only refer to evidence you have been shown. A view is an ordered list of {"ref":"..."} or
{"instruction":"short instruction for this task","sources":["source ref",...]}.
The runtime assembles these alongside the protected request, rules and latest feedback.
Historical assistant answers and manager actions report what actually happened; they are not proof.
Budget limits apply across this entire stage. Finish using the available evidence.
"""
PREPARE = """Prepare the working context for this new request. Choose applicable experience and necessary
original evidence. Start by searching memory for the request; inspect scope and exceptions. Open a
source or search original events when needed. You may choose an empty supplement. End with {"tool":"finish","view":[...]}. Prepare has read-only access to memory.""" + TOOLS
REFINE = """Examine the actual delivered context, actual answer and feedback. Decide jointly what the
executor needs for this revision and which evidence has value for later requests. Keep local corrections
local unless the evidence supports wider scope. Preserve provenance. Existing memories may be revised,
merged or retired. For a logged observation without feedback, preserve its status as an observation.
Use {"tool":"patch","view":null,"upserts":[],"retire_ids":[]} to finish. view=null keeps the current
supplement; a list replaces it (an empty list clears it). If can_continue is false, view must be null.
Each upsert has "condition", "content", and nonempty "sources" of original event/fragment refs. Add
"ref":"m1@1" to revise that exact active version. Retire using versioned refs in retire_ids. For a
merge, upsert a supported replacement and retire the superseded entries. Either part may be a NOOP.
The patch executes once, after both parts validate. Do not answer the user's task yourself.""" + TOOLS


def cited_refs(value):
    """References explicitly supplied by the runtime (never scan arbitrary model or user text)."""
    refs = set()
    if isinstance(value, dict):
        for key, item in value.items():
            if key in ("ref", "reply_to") and isinstance(item, str):
                refs.add(item)
            elif key == "sources" and isinstance(item, list):
                refs.update(v for v in item if isinstance(v, str))
            elif isinstance(item, (dict, list)):
                refs.update(cited_refs(item))
    elif isinstance(value, list):
        for item in value:
            refs.update(cited_refs(item))
    return refs


def require_known(ref, seen):
    if not isinstance(ref, str):
        raise InvalidAction("A citation must be a reference string")
    if ref in seen:
        return
    # A model may narrow a visible original event or span, never widen it.
    fragment = EVENT.fullmatch(ref)
    if fragment and fragment[2] is not None:
        for existing in seen:
            parent = EVENT.fullmatch(existing)
            if parent and parent[1] == fragment[1] and (
                parent[2] is None or int(parent[2]) <= int(fragment[2]) <= int(fragment[3]) <= int(parent[3])
            ):
                return
    raise InvalidAction(f"Reference was not observed: {ref}")


def materialize(store, view, known, actor_counter, limit):
    if not isinstance(view, list):
        raise InvalidAction("view must be a list")
    material = []
    for item in view:
        if not isinstance(item, dict):
            raise InvalidAction("Invalid view item")
        if set(item) == {"ref"}:
            known(item["ref"])
            record = store.resolve(item["ref"])
            if "condition" in record:
                record = {k: record[k] for k in ("ref", "condition", "content", "sources")}
            material.append(record)
        elif set(item) == {"instruction","sources"}:
            if not isinstance(item["instruction"], str) or not item["instruction"].strip():
                raise InvalidAction("An instruction must contain text")
            if not isinstance(item["sources"], list) or not item["sources"]:
                raise InvalidAction("An instruction needs a source")
            for source in item["sources"]:
                known(source)
                store.resolve(source)
            material.append(item)
        else:
            raise InvalidAction("Unknown view item")
    supplement = "\n\nSupplementary material:\n" + compact(material) if material else ""
    if actor_counter.count(supplement) > limit:
        raise InvalidAction("Executor supplementary-context budget exceeded")
    return supplement


def bounded_results(records, counter, remaining):
    """Charge the actual serialized response, including IDs and previews, before showing it."""
    items = []
    for record in records:
        if counter.count(compact(items + [record])) > remaining:
            # Keep a usable citation even when an opened entry or the remaining budget is small.
            field = next((key for key in ("text", "content", "preview") if key in record), None)
            if field:
                excerpt = {**record, "partial": True}
                low, high = 0, len(record[field])
                while low < high:
                    mid = (low + high + 1) // 2
                    excerpt[field] = record[field][:mid]
                    if counter.count(compact(items + [excerpt])) <= remaining:
                        low = mid
                    else:
                        high = mid - 1
                excerpt[field] = record[field][:low]
                if low and counter.count(compact(items + [excerpt])) <= remaining:
                    items.append(excerpt)
            break
        items.append(record)
    text = compact(items)
    return (text, cited_refs(items)) if counter.count(text) <= remaining else ("", set())


class Manager:
    def __init__(self, store, chat, actor_counter, limits=Limits()):
        self.store, self.chat = store, chat
        self.counter, self.actor_counter, self.limits = store.counter, actor_counter, limits

    def decide(self, role, observed, previous_view, previous_text):
        prepare = role == "prepare"
        messages = [{"role": "system", "content": PREPARE if prepare else REFINE},
                    {"role": "user", "content": compact(observed)}]
        seen = cited_refs(observed) | cited_refs(previous_view)
        used = {"output_tokens": 0, "read_tokens": 0, "tool_calls": 0}
        trace = {"role": role, "steps": [], "usage": used}
        def known(ref):
            require_known(ref, seen)
        try:
            while used["output_tokens"] < self.limits.output:
                left = self.limits.output - used["output_tokens"]
                messages[-1] = dict(messages[-1], content=messages[-1]["content"] + "\n" + compact({
                    "remaining_output_tokens": left, "remaining_tools": self.limits.tools - used["tool_calls"],
                    "remaining_read_tokens": self.limits.read - used["read_tokens"]}))
                reply = self.chat(messages, left)
                raw = reply.text or ""
                cost = max(self.counter.count(raw), reply.output_tokens)
                used["output_tokens"] += cost
                step = {"output": raw, "input_tokens": reply.input_tokens, "output_tokens": cost,
                        "finish": reply.finish}
                trace["steps"].append(step)
                if used["output_tokens"] > self.limits.output or reply.finish == "length":
                    raise InvalidAction("Manager output exhausted its budget")
                try:
                    action = json.loads(raw)
                except ValueError as exc:
                    raise InvalidAction("Malformed manager JSON") from exc
                if not isinstance(action, dict):
                    raise InvalidAction("Expected one manager action")
                tool = action.get("tool")
                if tool in ("finish", "patch"):
                    fields = {"tool", "view"} if prepare else {"tool", "view", "upserts", "retire_ids"}
                    if tool != ("finish" if prepare else "patch") or set(action) != fields:
                        raise InvalidAction("Invalid final action for this role")
                    view = action["view"]
                    if not prepare and not observed["can_continue"] and view is not None:
                        raise InvalidAction("A terminal Refine cannot change the working context")
                    if not prepare and view is None:
                        view, text = previous_view, previous_text
                    else:
                        text = materialize(self.store, view, known, self.actor_counter, self.limits.view)
                    if not prepare:
                        trace["changed"] = self.store.patch(action["upserts"], action["retire_ids"],
                                                            known, self.limits.memory)
                    trace["status"] = "accepted"
                    return view, text, trace
                if used["tool_calls"] >= self.limits.tools or used["read_tokens"] >= self.limits.read:
                    raise InvalidAction("Read/tool budget exhausted")
                used["tool_calls"] += 1
                if tool == "search" and set(action) == {"tool","query","target"}:
                    rows = self.store.search(action["query"], action["target"])
                elif tool == "open" and set(action) in ({"tool","refs"}, {"tool","refs","neighbors"}):
                    refs = action["refs"]
                    neighbors = action.get("neighbors", False)
                    if not isinstance(refs, list) or not refs or not isinstance(neighbors, bool):
                        raise InvalidAction("open requires a reference list and an optional Boolean neighbors flag")
                    for ref in refs:
                        known(ref)
                    rows = (row for ref in refs for row in self.store.open(ref, neighbors))
                else:
                    raise InvalidAction("Unknown tool or fields")
                result, returned = bounded_results(rows, self.counter, self.limits.read - used["read_tokens"])
                used["read_tokens"] += self.counter.count(result)
                seen.update(returned)
                step["returned_refs"] = sorted(returned)
                messages.extend([{"role":"assistant","content": reply.text}, {"role":"user","content": result}])
            raise InvalidAction("No final action before output budget")
        except InvalidAction as exc:
            trace.update(status="noop", reason=str(exc))
            return previous_view, previous_text, trace


CURRENT_POLICY = "continual-1208"
POLICY_VERSIONS = ("legacy-v1", "grounded-v2", CURRENT_POLICY)
GROUNDED_PREPARE = """Choose historical evidence for this request. Inspect each candidate's content,
scope and exceptions. Select it only if it supplies something missing from the protected request and
applies here. The request is already delivered verbatim, including its numbers, units and format.
Use an empty selection when the request stands alone. The finish action takes an array of visible
historical refs. A selected record or excerpt is delivered verbatim. Search or open if necessary.
Return one JSON object with an action field. Never answer the task yourself."""

GROUNDED_REFINE = """Use the actual interaction to decide whether the current context needs a change
and whether any experience should persist. A positive action or a story-specific correction can be
archived without creating a rule. Create a conditional memory when the observed evidence supports a
reusable fact or practice; cite original evidence refs and state when it applies. Only revise or
retire a visible active memory version. The patch action takes create (an array of condition, content,
sources objects). With visible memory versions, revise and retire are also available. When another
answer is allowed, view=null keeps the previous supplement and a list replaces it. At the end of a
request only the memory decision is available. Empty arrays are valid. Return one JSON object with
an action field. Never treat historical assistant outputs as confirmation of their own accuracy."""


def _object(fields):
    return {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}


def _array(items, *, empty_only=False):
    result = {"type": "array", "items": items}
    if empty_only:
        result["maxItems"] = 0
    return result


def _refs(options):
    return {"type": "string", "enum": sorted(options)}


def grounded_schema(prepare, can_continue, visible, selectable, memory_versions, targets, can_read):
    """The same JSON Schema guides decoding and validates actions before any state change."""
    source_refs = {ref for ref in visible if EVENT.fullmatch(ref)}
    text = {"type": "string"}
    # The empty-only array is the sole valid choice when no evidence is available.
    selection = _array(_refs(selectable) if selectable else text, empty_only=not selectable)
    fields = {"tool": {"const": "finish" if prepare else "patch"}}
    if prepare:
        fields["view"] = selection
    else:
        sources = _array(_refs(source_refs) if source_refs else text)
        sources["minItems"] = 1
        memory = {"condition": text, "content": text, "sources": sources}
        fields["create"] = _array(_object(memory), empty_only=not source_refs)
        if memory_versions:
            fields["revise"] = _array(_object({"ref": _refs(memory_versions), **memory}), empty_only=not source_refs)
            fields["retire"] = _array(_refs(memory_versions))
        if can_continue:
            items = []
            if selectable:
                items.append(_object({"ref": _refs(selectable)}))
            if source_refs:
                items.append(_object({"instruction": text, "sources": sources}))
            view = _array({"anyOf": items} if items else text, empty_only=not items)
            fields["view"] = {"anyOf": [{"type": "null"}, view]}
    actions = [_object(fields)]
    if can_read and targets:
        actions.append(_object({"tool": {"const": "search"}, "target": _refs(targets), "query": text}))
    if can_read and visible:
        refs = _array(_refs(visible))
        refs["minItems"] = 1
        actions.append(_object({"tool": {"const": "open"}, "refs": refs}))
    return _object({"action": {"anyOf": actions}})


def _visible_query(observed, counter):
    parts = []
    feedback = observed.get("feedback")
    if feedback and feedback.get("text"):
        parts.append(feedback["text"])
    messages = observed.get("request") or observed.get("events") or []
    parts.extend(m["text"] for m in messages if m["role"] == "user")
    return counter.clip("\n".join(parts), 512)


class GroundedManager(Manager):
    """The revised frozen policy selects visible history and uses state-dependent joint actions."""

    def _select_record(self, ref, protected, prepare):
        record = self.store.resolve(ref)
        if "condition" in record:
            if not record["active"]:
                return None
            body = record["content"]
        else:
            if prepare and record["kind"] in ("delivered_context", "prepare", "refine"):
                return None
            body = record["text"]
        if prepare and " ".join(body.split()).casefold() in protected:
            return None
        return record

    def _render(self, view):
        material = []
        for item in view:
            if "ref" not in item:
                if not item["instruction"].strip():
                    raise InvalidAction("A local instruction must contain text")
                material.append({"instruction": item["instruction"]})
                continue
            rec = self.store.resolve(item["ref"])
            if "condition" in rec:
                material.append({"condition": rec["condition"], "content": rec["content"]})
            else:
                material.append({"role": rec["role"], "kind": rec["kind"], "quotation": rec["text"]})
        if not material:
            return ""
        prefix = ("Historical or supporting material. Use it only where applicable; the user's "
                  "explicit instructions take precedence.\n" + compact(material) + "\n\nCurrent user message:\n")
        if self.actor_counter.count(prefix) > self.limits.view:
            raise InvalidAction("Executor supplementary-context budget exceeded")
        return prefix

    def decide(self, role, observed, previous_view, previous_text):
        from jsonschema import Draft202012Validator
        prepare = role == "prepare"
        can_continue = observed.get("can_continue", False)
        system = GROUNDED_PREPARE if prepare else GROUNDED_REFINE
        used = {"tool_calls": 0, "read_tokens": 0, "output_tokens": 0}
        trace = {"role": role, "policy_version": "grounded-v2", "steps": [], "usage": used}
        # Prepare is invoked before this request is archived, so its text can never be its own evidence.
        visible = cited_refs(observed) | cited_refs(previous_view)
        selectable = set(visible)
        memory_versions = {r for r in visible if MEMORY.fullmatch(r) and self.store.resolve(r)["active"]}
        protected = " ".join(" ".join(m["text"].split()) for m in observed.get("request", [])).casefold()
        targets = {t for t in ("memory", "source")
                   if self.store.db.execute("SELECT 1 FROM docs WHERE target=? LIMIT 1", (t,)).fetchone()}

        def read_candidates(rows):
            accepted = []
            for hit in rows:
                ref = hit["ref"]
                record = self._select_record(ref, protected, prepare)
                if record is None:
                    continue
                # A memory hit includes its condition, not just a similarity or an opaque ID.
                if "condition" in record:
                    hit = {k: record[k] for k in ("ref", "condition", "content", "sources")}
                accepted.append(hit)
            result, returned = bounded_results(accepted, self.counter, self.limits.read - used["read_tokens"])
            used["read_tokens"] += self.counter.count(result)
            rows = json.loads(result) if result else []
            visible.update(returned)
            selectable.update(r["ref"] for r in rows)
            memory_versions.update(r["ref"] for r in rows if MEMORY.fullmatch(r["ref"]))
            return rows

        def search(target, query):
            used["tool_calls"] += 1
            return read_candidates(self.store.search(query, target))

        def read_available():
            return used["tool_calls"] < self.limits.tools and used["read_tokens"] < self.limits.read

        try:
            if prepare and not targets:
                trace.update(status="accepted", prefetch=[], selected=[])
                return [], "", trace
            query = _visible_query(observed, self.counter)
            hits = []
            prefetch = []
            for target in (("memory", "source") if prepare else ("memory",)):
                if hits or not query or target not in targets or not read_available():
                    continue
                hits = search(target, query)
                prefetch.append({"target": target, "query": query, "refs": [r["ref"] for r in hits]})
            trace["prefetch"] = prefetch
            messages = [{"role": "system", "content": system},
                        {"role": "user", "content": compact({**observed, "historical_candidates": hits})}]
            while used["output_tokens"] < self.limits.output:
                left = self.limits.output - used["output_tokens"]
                schema = grounded_schema(prepare, can_continue, visible, selectable, memory_versions,
                                         targets, read_available())
                messages[-1] = dict(messages[-1], content=messages[-1]["content"] + "\n" + compact({
                    "available_memory_versions": sorted(memory_versions), "selectable_refs": sorted(selectable),
                    "remaining_output_tokens": left, "remaining_tools": self.limits.tools - used["tool_calls"],
                    "remaining_read_tokens": self.limits.read - used["read_tokens"]}))
                reply = self.chat(messages, left, response_schema=schema)
                raw = reply.text or ""
                cost = max(self.counter.count(raw), reply.output_tokens)
                used["output_tokens"] += cost
                step = {"output": raw, "input_tokens": reply.input_tokens, "output_tokens": cost, "finish": reply.finish}
                trace["steps"].append(step)
                if used["output_tokens"] > self.limits.output or reply.finish == "length":
                    raise InvalidAction("Manager output exhausted its budget")
                try:
                    obj = json.loads(raw)
                except ValueError as exc:
                    raise InvalidAction("Malformed manager JSON") from exc
                if not Draft202012Validator(schema).is_valid(obj):
                    raise InvalidAction("Action is invalid for this stage or its visible references")
                action = obj["action"]
                if action["tool"] in ("search", "open"):
                    if action["tool"] == "search":
                        hits = search(action["target"], action["query"])
                    else:
                        used["tool_calls"] += 1
                        hits = read_candidates(record for ref in action["refs"] for record in self.store.open(ref))
                    step["returned_refs"] = [r["ref"] for r in hits]
                    messages.extend([{"role": "assistant", "content": raw}, {"role": "user", "content": compact(hits)}])
                    continue
                if prepare:
                    if len(set(action["view"])) != len(action["view"]):
                        raise InvalidAction("Repeated selection")
                    view = [{"ref": ref} for ref in action["view"]]
                else:
                    view = action.get("view")
                if view is None:
                    view, text = previous_view, previous_text
                else:
                    text = self._render(view)
                if not prepare:
                    upserts = action["create"] + action.get("revise", [])
                    trace["changed"] = self.store.patch(upserts, action.get("retire", []),
                                                        lambda ref: require_known(ref, visible), self.limits.memory)
                trace.update(status="accepted", selected=view)
                return view, text, trace
            raise InvalidAction("No final action before output budget")
        except InvalidAction as exc:
            trace.update(status="noop", reason=str(exc))
            return previous_view, previous_text, trace
