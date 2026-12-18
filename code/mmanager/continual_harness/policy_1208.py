"""The shared Prepare/Refine policy in the 8 December MManager method."""
from __future__ import annotations

from copy import deepcopy
from itertools import islice, zip_longest
import json

from . import coevolution, feedback_gate
from .policy import Manager, _array, _object, _refs, cited_refs, require_known
from .storage import EVENT, MEMORY, InvalidAction, RecoverableAction, compact


VERSION = "continual-1208"
COMMON = """You manage the working context and long-term experience of an assistant.
At the start of the stage, formulate a query from the actual request, stage and any feedback.
Search for both applicable task knowledge and experience that can guide your own decisions.
To disambiguate a condition, search the original archive or open a cited source. The archive
retains original events and their roles. A historical assistant answer is an observation,
not confirmation that its claims are true. An open_ref is a pointer: open it to read more.
Source search returns primary evidence and executed operations. Follow reply_to to inspect
the exact delivered context and its management decision when diagnosing a past answer.
Use open_case with a known historical event ref to inspect its case's actual answer endings
and any feedback linked to those answers. An answer or feedback anchor selects its own turn.
Return one JSON action per call. All reads count toward the tool and reading budgets. End with one commit.
A REPLACE list can contain a read reference or concise text citing its evidence.
Preserve numbers, units, exceptions, scope and uncertainty. Avoid repeating the same evidence
through multiple records. Write no hidden task score or invented source. Do not answer the task."""
PREPARE = """Prepare a new request. The executor receives the current request and protected rules
verbatim. Inspect relevant candidate conditions, including exceptions the request may not mention.
Deliver only the applicable memory, source excerpt, or sourced summary/instruction needed by the
executor. For each chosen item, briefly state which current condition it matches, what it supports
and any important limit. Keep guidance useful only for your own retrieval or selection out of its context.
An empty REPLACE list is valid. Leave memory unchanged."""
REFINE = """Review the delivered context, actual answer and observed feedback, including which
answer it addressed. When another answer is permitted, jointly decide what to KEEP or REPLACE in
this answer's supplement, and which supported experience should persist. When the task has ended,
KEEP the view. A one-off request may justify a local change alone. New or revised memories must
state their content, applicability and evidence. You may narrow a condition, add a scoped exception,
or merge redundant records while retaining their evidence. You may record supported experience
about how to select or interpret evidence. For a revision, upsert the active ref once; its old version
will be retired automatically. When condition and content stay identical, new sources are appended.
To correct only a source citation on an otherwise unchanged claim, use the separate withdrawal action
with its listed event citations and a reason. A normal revision needs no withdrawal.
When changing the claim or its scope, cite the evidence for the revised statement.
Retire separate superseded records for a merge. An empty patch is valid.
On fixed history the original answer and feedback are immutable; missing feedback does not imply success.
For each experience, record the observed action and its linked feedback before drawing a conclusion.
Scope it to the observed entity, operation, and circumstances. Cite the action and feedback together
and retain relevant counterexamples. A failed outcome rules out the observed complete decision in
that case; the mistaken component and a successful alternative can both remain unknown. A success
supports the observed decision in its own circumstances. An explicit correction can identify a
specific cause or replacement; preserve its stated scope. If new evidence challenges an existing
claim, narrow or revise it or keep the conflict unresolved. If only the wrong evidence was selected,
repair its use while retaining supported facts. Record a management lesson only when its proposed
change is supported by the interaction."""


def _list_of(items, *, possible=True, nonempty=False):
    array = _array(items, empty_only=not possible)
    if nonempty:
        array["minItems"] = 1
    return array


def _ref_schema(refs):
    """A source that was read may be narrowed to an exact character span."""
    events = sorted({EVENT.fullmatch(r)[1] for r in refs if EVENT.fullmatch(r)})
    if not refs:
        return {"type": "string"}
    exact = _refs(refs)
    if not events:
        return exact
    span = {"type": "string", "pattern": "^e(" + "|".join(events) + "):[0-9]+-[0-9]+$"}
    return {"anyOf": [exact, span]}


def _schema(prepare, continuing, readable, openable, active, targets, can_read, *, review_delivery=False,
            assess_delivery=False, case_refs=None):
    text = {"type": "string"}
    refs = _ref_schema(readable)
    sources = _list_of(refs, nonempty=True)
    memory_fields = {"condition": text, "content": text, "sources": sources}
    upsert = [_object(memory_fields)]
    if active:
        revision = {"ref": _refs(active), **memory_fields}
        upsert.append(_object(revision))
        for version, prior_sources in active.items():
            visible_sources = openable.intersection(prior_sources)
            if visible_sources and not prepare:
                withdrawal = _object({"refs": _list_of(_refs(visible_sources), nonempty=True), "reason": text})
                upsert.append(_object({"ref": {"const": version}, "withdraw": withdrawal, "sources": sources}))
    memory = _object({
        "upserts": _list_of({"anyOf": upsert}, possible=not prepare and bool(readable)),
        "retire_ids": _list_of(_refs(active) if active else text, possible=not prepare and bool(active)),
    })
    scope = (coevolution.assessment_fields() if assess_delivery else {"applicability":text}) if prepare else {}
    item = {"anyOf": [_object({"ref": refs, **scope}), _object({"text": text, "sources": sources, **scope})]}
    if review_delivery:
        item = _object({"ref": _refs(active) if active else text})
    keep = _object({"mode": {"const": "KEEP"}})
    selectable = active if review_delivery else readable
    replace = _object({"mode": {"const": "REPLACE"}, "items": _list_of(item, possible=bool(selectable))})
    context = replace if prepare else ({"anyOf": [keep, replace]} if continuing else keep)
    actions = [_object({"tool": {"const": "commit"}, "context": context, "memory": memory})]
    if can_read and targets:
        actions.append(_object({"tool": {"const": "search"}, "query": text, "target": _refs(targets)}))
    if can_read and openable:
        actions.append(_object({"tool": {"const": "open"}, "refs": _list_of(_ref_schema(openable), nonempty=True)}))
        if case_refs is None:
            case_refs = {ref for ref in openable if EVENT.fullmatch(ref)}
        if case_refs:
            actions.append(_object({"tool": {"const": "open_case"}, "ref": _refs(case_refs)}))
    return _object({"action": {"anyOf": actions}})


def _reading(record, endpoint):
    """Return exactly the prefix visible to the manager and an ID for the full record."""
    memory = "condition" in record
    field = "content" if memory else "text"
    value = record[field]
    if endpoint == len(value):
        return record
    item = {**record, field: value[:endpoint], "open_ref": record.get("open_ref") or record["ref"]}
    if memory:
        # A partial immutable record may be opened; forwarding the full version would leak its suffix.
        item.pop("ref", None)
    else:
        match = EVENT.fullmatch(record["ref"])
        start = int(match[2] or 0)
        item["ref"] = f"e{match[1]}:{start}-{start+endpoint}"
        # A narrowed snippet still belongs to the same immutable event.
    return item


def _preview(text, counter):
    clipped = counter.clip(text, 96)
    if text.startswith(clipped):
        return clipped
    # A decoded token prefix can end inside a Unicode character or normalize the
    # original spelling. Use offsets in the original event for citations.
    low, high = 0, len(text)
    while low < high:
        mid = (low + high + 1) // 2
        if counter.count(text[:mid]) <= 96:
            low = mid
        else:
            high = mid - 1
    return text[:low]


def _search_row(row, counter):
    if "condition" not in row:
        snippet = _preview(row["text"], counter)
        return _reading(row, len(snippet))
    body = _preview(row["content"], counter)
    condition = _preview(row["condition"], counter)
    sources = []
    for ref in row["sources"]:
        if counter.count(compact(sources + [ref])) > 96:
            break
        sources.append(ref)
    if (body, condition, sources) == (row["content"], row["condition"], row["sources"]):
        return row
    preview = {**row, "content": body, "condition": condition, "sources": sources}
    preview["open_ref"] = preview.pop("ref")
    if len(sources) != len(row["sources"]):
        preview["source_count"] = len(row["sources"])
    return preview


def _budgeted(rows, counter, budget):
    result = []
    for row in rows:
        value = row.get("content", row.get("text", ""))
        if counter.count(compact(result + [row])) <= budget:
            result.append(row)
            continue
        low, high = 0, len(value) - 1
        while low < high:
            mid = (low + high + 1) // 2
            if counter.count(compact(result + [_reading(row, mid)])) <= budget:
                low = mid
            else:
                high = mid - 1
        if low > 0:
            result.append(_reading(row, low))
            break
        # The leading record's metadata alone may exceed the remaining budget.
        # Later, smaller records can still be delivered in their original ranking.
    return result


class ContinualManager(Manager):
    """Shared policy and validated tools for live service, replay and teacher demonstrations."""

    on_step = None  # Optional per-instance callable for collecting full model I/O outside the archive.
    validate_delivery = None  # Runtime check of D + V plus reserved executor output before committing M.
    prepare_retrieval = "dual"
    refine_retrieval = "optional"
    feedback_gate = False
    policy_evolution = False
    base_harness = None
    trusted_user_scope = False
    memory_policy = "dynamic"
    context_policy = "dynamic"
    visible_policy_targets = frozenset(coevolution.TARGETS)

    def _context(self, items, readable):
        if (self.base_harness or "").startswith("scoped_"):
            if self.base_harness == "scoped_induction_coevolving":
                from .coevolving_prepare import render
            else:
                from .scoped_prepare import render
            return render(self, items, readable)
        rendered = []
        memory_evidence = {}
        source_positions = {}
        for item in items:
            if "ref" in item:
                require_known(item["ref"], readable)
                record = self.store.resolve(item["ref"])
                if "condition" in record:
                    rendered.append({key: record[key] for key in ("ref", "condition", "content")})
                    for ref in record["sources"]:
                        memory_evidence.setdefault((EVENT.fullmatch(ref)[1], record["content"]), []).append(
                            (ref, len(rendered) - 1))
                else:
                    source_positions[len(rendered)] = record
                    rendered.append({key: record[key] for key in ("ref", "role", "kind", "text")})
            else:
                if not item["text"].strip():
                    raise InvalidAction("Empty context summary/instruction")
                self.store.source_refs(item["sources"], lambda ref: require_known(ref, readable))
                rendered.append({"sourced_note": item["text"], "sources": item["sources"]})
            if "applicability" in item:
                if not item["applicability"].strip():
                    raise InvalidAction("Selected evidence requires a brief applicability statement")
                rendered[-1]["applicability"] = item["applicability"]
        # A selected verbatim copy of its own source needs one copy of the text.
        # Preserve the source role, the immutable references and all applicability conditions.
        copies = {}
        for pos, source in source_positions.items():
            event = EVENT.fullmatch(source["ref"])
            candidates = memory_evidence.get((event[1], source["text"]), ())
            lo, hi = (int(event[2] or 0), int(event[3] or len(source["text"])))
            for ref, memory_pos in candidates:
                cited = EVENT.fullmatch(ref)
                if cited[2] is None or (int(cited[2]) <= lo and hi <= int(cited[3])):
                    copies.setdefault(memory_pos, [memory_pos]).append(pos)
                    break
        for positions in copies.values():
            first = min(positions)
            for pos in positions:
                if pos != first:
                    field = "content" if "condition" in rendered[pos] else "text"
                    del rendered[pos][field]
                    rendered[pos][field + "_from"] = rendered[first]["ref"]
        supplement = ("Historical or supporting material; apply each item only within its scope.\n"
                      + compact(rendered) + "\n\nCurrent user message:\n") if rendered else ""
        if self.actor_counter.count(supplement) > self.limits.view:
            raise InvalidAction("Executor supplementary-context budget exceeded")
        return supplement

    def _records(self, action, openable, own_events, case_before=None):
        if action["tool"] == "search" and action["target"] == "both":
            channels = [self._records({**action, "target": t}, openable, own_events, case_before)
                        for t in ("memory", "source")]
            # Alternating ranks give each populated channel five of the usual ten positions.
            # When a channel runs out, the other can fill its remaining positions.
            paired = zip_longest(*channels)
            yield from islice((row for pair in paired for row in pair if row is not None), 10)
            return
        scope = {"memory_target": "task", "public_only": True} if self.policy_evolution else {}
        if action["tool"] == "search":
            hits = self.store.search(action["query"], action["target"], exclude_events=own_events,
                                     primary_evidence=True, **scope)
            records = (self.store.resolve(hit["ref"], with_times=True) for hit in hits)
        elif action["tool"] == "open_case":
            require_known(action["ref"], openable)
            records = self.store.open_case(action["ref"], before_event=case_before, with_times=True,
                                           **({"public_only": True} if self.policy_evolution else {}))
        else:
            refs = dict.fromkeys(action["refs"])
            for ref in refs:
                require_known(ref, openable)
            records = (row for ref in refs for row in self.store.open(ref, with_times=True, **scope))
        for row in records:
            ref = row["ref"]
            event = EVENT.fullmatch(ref)
            if event and int(event[1]) in own_events:
                continue
            if event and event[2] is not None:
                # Read this immutable chunk now. Opening the parent (or a different
                # span of it) is a separate charged tool call, never implicit delivery.
                row = {**row, "event_ref": f"e{event[1]}"}
            # A long applicability clause or provenance list should not consume the
            # result page before the manager gets to see the other ranked candidates.
            if action["tool"] == "search":
                yield {**_search_row(row, self.counter), "channel": action["target"]}
            else:
                yield row

    def decide(self, role, observed, previous_view, previous_text):
        from jsonschema import Draft202012Validator

        if role not in ("prepare", "refine"):
            raise ValueError(f"Unknown manager role {role!r}")
        if self.base_harness:
            from .base_harness import decide
            return decide(self, role, observed, previous_view, previous_text)
        prepare = role == "prepare"
        continuing = bool(observed.get("can_continue"))
        review_delivery = self.feedback_gate and not self.policy_evolution and (prepare or continuing)
        own_events = {int(EVENT.fullmatch(r)[1]) for r in cited_refs(observed.get("request", []))
                      if prepare and EVENT.fullmatch(r)}
        # Only content actually included in the observation earns a directly usable citation.
        observed_records = [*observed.get("request", []), *observed.get("events", []),
                            observed.get("answer"), observed.get("feedback"), observed.get("delivered_context")]
        case_before = min((int(EVENT.fullmatch(row["ref"])[1]) for row in observed_records
                           if row and EVENT.fullmatch(row.get("ref", ""))), default=None)
        if self.policy_evolution and (observed.get("feedback") or {}).get("arrival") == "delayed":
            case_before = int(EVENT.fullmatch(observed["feedback"]["ref"])[1])
        readable = {row["ref"] for row in observed_records
                    if row and row.get("ref") and not row.get("ref_only") and not prepare}
        readable.update(item["ref"] for item in previous_view if "ref" in item)
        openable = readable | cited_refs(observed) | cited_refs(previous_view)
        scope = {"memory_target": "task", "public_only": True} if self.policy_evolution else {}
        if scope:
            readable = {r for r in readable if self.store.visible_ref(r, **scope)}
            openable = {r for r in openable if self.store.visible_ref(r, **scope)}
        if own_events:
            openable = {ref for ref in openable
                        if not EVENT.fullmatch(ref) or int(EVENT.fullmatch(ref)[1]) not in own_events}
        active = {}
        for ref in sorted(readable):
            if MEMORY.fullmatch(ref):
                record = self.store.resolve(ref)
                if record["active"]:
                    active[ref] = record["sources"]
        targets = {name for name in ("memory", "source")
                   if self.store.has_candidates(name, exclude_events=own_events, primary_evidence=True, **scope)}
        if self.prepare_retrieval not in ("dual", "single"):
            raise ValueError(f"Unknown Prepare retrieval mode {self.prepare_retrieval!r}")
        if self.refine_retrieval not in ("optional", "memory-first"):
            raise ValueError(f"Unknown Refine retrieval mode {self.refine_retrieval!r}")
        common = COMMON
        instruction = PREPARE if prepare else REFINE
        if self.policy_evolution:
            common = coevolution.ACCESS
            instruction += "\n" + coevolution.GUIDANCE
            if prepare:
                instruction += "\n" + coevolution.ASSESS
            elif not continuing:
                instruction += "\n" + coevolution.TERMINAL_UPDATE
        if review_delivery:
            instruction = feedback_gate.NOMINATE if prepare else instruction + "\n" + feedback_gate.NOMINATE
        messages = [{"role": "system", "content": common + "\n" + instruction},
                    {"role": "user", "content": compact(observed)}]
        used = {"tool_calls": 0, "read_tokens": 0, "output_tokens": 0, "input_tokens": 0}
        refusals = 0  # recoverable commit rejections this decision has already absorbed
        searched = set()
        opened = set()
        warned_duplicate = False
        paused_targets = set()
        trace = {"role": role, "policy_version": VERSION, "steps": [], "usage": used}
        if prepare:
            trace["retrieval"] = self.prepare_retrieval
        elif self.refine_retrieval != "optional":
            trace["refine_retrieval"] = self.refine_retrieval
        cycle = coevolution.PolicyCycle(self, prepare, observed, used, trace) if self.policy_evolution else None
        if cycle:
            if prepare:
                trace.update(delivery_review=[], delivered_items=[])
            for page in cycle.observations():
                messages[-1]["content"] += "\n" + compact(page)
        preload_calls = used["tool_calls"]
        update_tools = bool(cycle and not prepare)
        # Store.open_case excludes the current request and events at/after the
        # cutoff. Mirror that boundary in the action space, including delayed updates.
        same_case = set()
        if update_tools and case_before is not None:
            same_case = {row[0] for row in self.store.db.execute(
                "SELECT id FROM events WHERE request=(SELECT request FROM events WHERE id=?)",
                (case_before,))}
        try:
            while used["output_tokens"] < self.limits.output:
                left = self.limits.output - used["output_tokens"]
                read_left = self.limits.read - used["read_tokens"]
                # Relevance review reads the cited feedback and costs one tool call.
                calls_left = max(0, self.limits.tools - used["tool_calls"] - int(review_delivery))
                case_refs = None
                if same_case and read_left > 0 and calls_left > 0:
                    case_refs = {ref for ref in openable if (event := EVENT.fullmatch(ref))
                                 and int(event[1]) < case_before and int(event[1]) not in same_case
                                 and ("open_case", (ref,)) not in opened}
                schema = _schema(prepare, continuing, readable, openable, active, targets - paused_targets,
                                 read_left > 0 and calls_left > 0, review_delivery=review_delivery,
                                 assess_delivery=self.policy_evolution and prepare, case_refs=case_refs)
                if cycle:
                    cycle.schema(schema, prepare)
                if (prepare and self.prepare_retrieval == "dual" and used["tool_calls"] == preload_calls
                        and targets and calls_left >= len(targets) and read_left > 0):
                    target = "both" if len(targets) == 2 else next(iter(targets))
                    schema = _object({"action": _object({"tool": {"const": "search"}, "query": {"type": "string"},
                                                         "target": {"const": target}})})
                elif (not prepare and self.refine_retrieval == "memory-first" and not active
                      and "memory" in targets - paused_targets and calls_left > 0 and read_left > 0
                      and not any(target in ("memory", "both") for target, _ in searched)):
                    # A recorded episode does not come with previously read memory.
                    # Give the writer a chance to see editable versions before it
                    # creates another item. The query is still the manager's choice;
                    # clipped/empty results do not guarantee an editable candidate.
                    schema = _object({"action": _object({"tool": {"const": "search"},
                        "query": {"type": "string"}, "target": {"const": "memory"}})})
                    trace["memory_search_required"] = True
                budgets = {"remaining_tools": calls_left, "remaining_read_tokens": read_left,
                           "remaining_output_tokens": left}
                if not prepare:
                    # Without this the model cannot tell that a merge is needed before it commits.
                    budgets["remaining_memory_tokens"] = max(0, self.limits.memory - self.store.memory_usage())
                messages[-1] = {**messages[-1], "content": messages[-1]["content"] + "\n" + compact(budgets)}
                reply = self.chat(messages, left, response_schema=schema)
                raw = reply.text or ""
                cost = max(self.counter.count(raw), reply.output_tokens)
                used["output_tokens"] += cost
                used["input_tokens"] += reply.input_tokens
                step = {"output": raw, "input_tokens": reply.input_tokens, "output_tokens": cost,
                        "finish": reply.finish}
                trace["steps"].append(step)
                capture = dict(role=role, messages=deepcopy(messages), response_schema=schema,
                               **step) if self.on_step is not None else None
                try:
                    if reply.finish == "length" or cost > left:
                        raise InvalidAction("Manager output exhausted its budget")
                    if reply.finish != "stop":
                        raise InvalidAction(f"Incomplete manager output (finish={reply.finish})")
                    try:
                        obj = json.loads(raw)
                    except ValueError as exc:
                        raise InvalidAction("Malformed manager JSON") from exc
                    if not Draft202012Validator(schema).is_valid(obj):
                        raise InvalidAction("Action does not match the current stage and visible references")
                    action = obj["action"]
                    step["tool"] = action["tool"]
                    if action["tool"] == "commit":
                        ctx = action["context"]
                        if review_delivery:
                            nominations = previous_view if ctx["mode"] == "KEEP" else ctx["items"]
                            audit = {}
                            trace["feedback_gate"] = audit
                            view = feedback_gate.review(self, nominations, observed, used, audit, active)
                            supplement = self._context(view, readable)
                        elif ctx["mode"] == "KEEP":
                            view, supplement = previous_view, previous_text
                        elif cycle and prepare:
                            view, audit = coevolution.assess_delivery(ctx["items"])
                            step["delivery_review"] = trace["delivery_review"] = audit
                            supplement = self._context(view, readable)
                        else:
                            # The order of first occurrences matters; exact copies do not add evidence.
                            unique = {}
                            for item in ctx["items"]:
                                unique.setdefault(json.dumps(item, sort_keys=True), item)
                            view = list(unique.values())
                            supplement = self._context(view, readable)
                        try:
                            if self.validate_delivery is not None:
                                self.validate_delivery(supplement)
                            memory = action["memory"]
                            if cycle:
                                if not prepare:
                                    action = cycle.effective_action(action, readable)
                                uses = cycle.adoption(action, readable)
                                evidence = cycle.outcome(action, uses, view, readable)
                                if not prepare:
                                    trace["changed"] = cycle.patch(action, readable)
                                trace.update(evidence)
                            elif not prepare:
                                trace["changed"] = self.store.patch(memory["upserts"], memory["retire_ids"],
                                    lambda r: require_known(r, readable), self.limits.memory,
                                    expand_sources=True, preserve_unchanged_sources=True)
                                if review_delivery:
                                    # The same atomic decision may supersede an approved version.
                                    view = [item for item in view if self.store.resolve(item["ref"])["active"]]
                                    supplement = self._context(view, readable)
                                    audit["accepted"] = [item["ref"] for item in view]
                        except RecoverableAction as exc:
                            if refusals >= self.limits.retries:
                                raise
                            # The proposal is well formed but this bank state rejected it. Show the
                            # reason so one edit can succeed, and keep the budget accounting honest.
                            refusals += 1
                            step["refused"] = str(exc)
                            messages.extend([{"role": "assistant", "content": raw},
                                             {"role": "user", "content": compact(
                                                 {"rejected": str(exc), "note": "Revise this commit and resubmit; "
                                                  "a second rejection ends the decision as a joint NOOP."})}])
                            continue
                        trace.update(status="accepted", commit=action, selected=view)
                        if cycle and prepare:
                            trace["delivered_items"] = view
                        return view, supplement, trace

                    if action["tool"] == "search":
                        target = action["target"]
                        key = (target, action["query"])
                        if key in searched:
                            # Allow a rephrased search on the same target. After another
                            # stalled proposal, require a different read or a commit.
                            if warned_duplicate:
                                paused_targets.add(target)
                            warned_duplicate = True
                            note = (f"Search of {target} is paused. Open a relevant reference, use "
                                    "another available target, or commit." if target in paused_targets else
                                    "Change the query or target, open a relevant reference, or commit.")
                            result = compact({"rejected": "This search was already shown for this target and query.",
                                              "note": note})
                            step.update(executed=False, refused="duplicate_search", returned_refs=[])
                            messages.extend([{"role": "assistant", "content": raw},
                                             {"role": "user", "content": result}])
                            if capture is not None:
                                capture["tool_result"] = result
                            continue
                        if target == "both":
                            searched.update((channel, action["query"]) for channel in ("memory", "source"))
                        searched.add(key)
                    paused_targets.clear()
                    warned_duplicate = False
                    charged = 2 if action.get("target") == "both" else 1
                    used["tool_calls"] += charged
                    step["charged_calls"] = charged
                    try:
                        if update_tools and action["tool"] in ("open", "open_case"):
                            refs = action["refs"] if action["tool"] == "open" else [action["ref"]]
                            read_key = (action["tool"], tuple(dict.fromkeys(refs)))
                            if read_key in opened:
                                raise InvalidAction("This read was already returned in this decision")
                        records = self._records(action, openable, own_events, case_before)
                        rows = _budgeted(records, self.counter, read_left)
                        if update_tools and action["tool"] in ("open", "open_case"):
                            opened.add(read_key)
                        tool_result = compact(rows)
                    except InvalidAction as exc:
                        if not update_tools or action["tool"] not in ("open", "open_case"):
                            raise
                        # A bad read is charged and grants no new citations. The
                        # remaining tool/output budget bounds the recovery loop.
                        rows = []
                        step["refused"] = str(exc)
                        tool_result = compact({"rejected":str(exc),
                            "note":"Use a different shown reference, open a known event ID without guessing offsets, "
                                   "or commit with evidence already in the observation."})
                    if self.counter.count(tool_result) > read_left:
                        tool_result = ""
                    used["read_tokens"] += self.counter.count(tool_result)
                    shown = {row["ref"] for row in rows if "ref" in row}
                    readable.update(shown)
                    openable.update(shown)
                    openable.update(cited_refs(rows))
                    openable.update(row["open_ref"] for row in rows if "open_ref" in row)
                    openable.update(row["event_ref"] for row in rows if "event_ref" in row)
                    if scope:
                        openable = {r for r in openable if self.store.visible_ref(r, **scope)}
                    active.update({row["ref"]: row["sources"] for row in rows if row.get("active") and "ref" in row})
                    step["returned_refs"] = [row.get("ref") or row["open_ref"] for row in rows]
                    messages.extend([{"role": "assistant", "content": raw},
                                     {"role": "user", "content": tool_result}])
                    if capture is not None:
                        capture["tool_result"] = messages[-1]["content"]
                finally:
                    if capture is not None:
                        capture.update(step)
                        self.on_step(capture)
            raise InvalidAction("No commit before output budget")
        except InvalidAction as exc:
            trace.update(status="noop", reason=str(exc))
            return ([], "", trace) if prepare or review_delivery else (previous_view, previous_text, trace)
