"""Typed, stage-local management policies over the same versioned experience store."""
import json

from .policy import _array, _object, _refs, _visible_query, require_known
from .storage import EVENT, MEMORY, InvalidAction, RecoverableAction, compact


PROTOCOL = "coevolution_feedback_provenance_v6"
TARGETS = ("memory_policy", "context_policy")
OPERATIONS = {
    "memory_policy": ("add", "update", "retire", "merge", "keep"),
    "context_policy": ("search", "open_source", "open_case", "select_source",
                       "select_memory", "summarize", "empty"),
}
GUIDANCE = """A task record contains reusable task evidence. Management policies describe how
to decide, which evidence to inspect and which limits to preserve. They are instructions for
the manager alone. Never summarize a management policy for the executor or store it as a task
fact. At commit list only the stage policies you actually adopted, with the evidence checked.
A loaded policy can be inapplicable. For each selected item distinguish what the underlying
evidence supports from its use in a specific current decision. Open original text to preserve
qualifications when compression would lose them. Empty delivery and empty memory patches are
valid. Prefer revising the same old version on a same-scope correction, preserving unaffected
scope on a local exception and retiring an explicit withdrawal. Retiring a version removes the active entry. Rewriting the same withdrawn claim under a new
version keeps it active. Repetition can warrant KEEP.
When feedback critiques the use of a true fact, consider revising the decision procedure.
In Update consider each view separately: task for the scoped fact, memory_policy for how to
ingest future feedback, context_policy for how to select or represent material in future replies.
For each choose KEEP or EDIT and cite the evidence; choose KEEP in all views if appropriate.
To change a policy, cite THIS actual user feedback. The runtime also links its answer. Describe a specific
operation and evidence test, preserve scope and uncertainty. The operation is a predicted
effect; future use and observed outcomes must be checked separately. A vague failure alone
does not identify a better procedure. Fixed-log answers have no reconstructed Prepare trace."""

ACCESS = """You manage the working context and long-term experience of an assistant.
The runtime automatically loads stage-specific management policies when available. Policies
in stage_policy guide this stage. Prior context policies supplied for editing are not task
evidence. Ordinary search, open and open_case expose public task records and original public
interactions only. Use them to inspect task facts, the exact answer and its linked feedback.
Form a query from the actual request, stage and available feedback. A historical assistant
answer by itself does not confirm a claim. Open a cited source to check wording or limits;
open_ref is a pointer. Return one JSON action per call and finish with a commit. All reads
use the tool and reading budgets. Preserve scope, numbers, units, exceptions and uncertainty.
Do not answer the task or invent a source or score."""

ASSESS = """In Prepare, assess each proposed item exactly as it would reach the executor.
In source_support, judge whether its evidence supports that use as stated, considering newer
corrections and scope. Choose supported, contradicted or insufficient, and give a brief reason.
In current_use, judge whether it supplies something needed for a concrete decision in this
request. Choose useful, unnecessary or uncertain and identify the decision or missing link.
Only supported and useful items are delivered. A raw excerpt can establish what was said;
when the task needs a current rule, check whether that rule still applies. A summary may
preserve an exception or explain a correction. Prefer an empty list when nothing helps."""

TERMINAL_UPDATE = """The answer is final. In the commit, context.mode is fixed to KEEP because
there is no next answer to re-render. Now decide the persistent memory fields independently.
Compare the actual feedback with the applicable active records. A new scoped requirement,
correction, exception or withdrawal may warrant a task edit even after the answer is final.
Use KEEP for a view when the evidence supports no reusable change to that view. A fixed log
contains the original answer and feedback; it does not show how this manager prepared them.
The request, answer, and feedback text in the observation can be cited directly. Open other
references when you need missing evidence, and commit once you can decide."""


def assessment_fields():
    reason = {"type":"string", "minLength":1}
    return {key:_object({"verdict":_refs(options), "reason":reason}) for key, options in (
        ("source_support", ("supported", "contradicted", "insufficient")),
        ("current_use", ("useful", "unnecessary", "uncertain")))}


def assess_delivery(items):
    """Apply the manager's two declarations to each proposed representation."""
    reviews, excluded = [], set()
    for item in items:
        evidence = {k:v for k,v in item.items() if k not in ("source_support","current_use")}
        identity = json.dumps(evidence, sort_keys=True)
        support, use = item["source_support"], item["current_use"]
        if not support["reason"].strip() or not use["reason"].strip():
            raise InvalidAction("Both delivery judgments need an explanation")
        reasons = []
        if support["verdict"] != "supported":
            reasons.append("source_support")
        if use["verdict"] != "useful":
            reasons.append("current_use")
        if reasons:
            excluded.add(identity)
        reviews.append((identity,evidence,dict(item=item,omitted_for=reasons)))
    view, audit, seen = [], [], set()
    for identity, evidence, review in reviews:
        if not review["omitted_for"]:
            if identity in excluded:
                review["omitted_for"].append("conflicting_judgment")
            elif identity in seen:
                review["omitted_for"].append("duplicate")
            else:
                seen.add(identity)
                view.append({**evidence,"applicability":review["item"]["current_use"]["reason"]})
        audit.append(review)
    return view, audit


def _schema_field(node, key, schema):
    node["properties"][key] = schema
    node["required"].append(key)


class PolicyCycle:
    """One decision. Policy records are never added to actor-readable evidence references."""

    def __init__(self, manager, prepare, observed, used, trace):
        self.manager, self.prepare = manager, prepare
        self.stage = "context_policy" if prepare else "memory_policy"
        self.observed, self.used, self.trace = observed, used, trace
        self.records = {}
        self.adoptable = {}
        feedback, answer = observed.get("feedback") or {}, observed.get("answer") or {}
        self.feedback = feedback.get("ref")
        self.answer = answer.get("ref")
        self.linked = bool(self.feedback and self.answer and feedback.get("reply_to") == self.answer
                           and (feedback.get("text") or feedback.get("actions")))
        self.writable = {"task"}
        if self.linked and not prepare:
            self.writable.update(t for t in TARGETS if getattr(manager, t) == "dynamic")
        trace.update(evolution_protocol=PROTOCOL, policy_loaded=[], policy_adopted=[], policy_alignment=[], policy_use=[],
                     policy_edit_candidates=[], feedback_ref=self.feedback, answer_ref=self.answer)

    def observations(self, *, reserve_tools=0):
        m = self.manager
        query = _visible_query(self.observed, m.counter)
        if not query:
            return []
        pages = []
        channels = [self.stage]
        if not self.prepare and self.linked:
            channels.append("context_policy")
        for target in channels:
            if target not in m.visible_policy_targets or self.used["tool_calls"] >= m.limits.tools - reserve_tools:
                continue
            budget = min(m.limits.read - self.used["read_tokens"], max(0, m.limits.read // 3))
            if budget <= 0 or not m.store.has_candidates("memory", memory_target=target):
                continue
            self.used["tool_calls"] += 1
            hits = m.store.search(query, "memory", memory_target=target)
            if reserve_tools:
                self.trace["steps"].append(dict(tool="policy_search", target=target, charged_calls=1,
                                                returned_refs=[hit["ref"] for hit in hits]))
            preferred = [r for r in self.observed.get("prior_context_policies", [])
                         if target == "context_policy" and m.store.visible_ref(r, memory_target=target)]
            page = {"use": "stage_policy" if target == self.stage else "prior_context_policy_for_edit",
                    "target": target, "records": []}
            for ref in dict.fromkeys([*preferred, *(hit["ref"] for hit in hits)]):
                record = m.store.resolve(ref)
                entry = {k: record[k] for k in ("ref", "condition", "content", "sources")}
                # A prior policy may have no structured procedure (e.g. a seeded policy).
                try:
                    procedure = json.loads(entry["content"])
                except ValueError:
                    procedure = None
                if isinstance(procedure, dict):
                    entry["content"] = procedure
                if m.counter.count(compact({**page, "records":page["records"]+[entry]})) > budget:
                    continue
                for outcome in m.store.policy_history(ref, limit=2):
                    candidate = {**entry, "history":[*entry.get("history", []), outcome]}
                    if m.counter.count(compact({**page, "records":page["records"]+[candidate]})) <= budget:
                        entry = candidate
                page["records"].append(entry)
                self.records[ref] = record
                if target == self.stage:
                    self.adoptable[ref] = entry
                if len(page["records"]) >= 3:
                    break
            if page["records"]:
                pages.append(page)
                self.used["read_tokens"] += m.counter.count(compact(page))
        self.trace["policy_loaded"] = list(self.adoptable)
        self.trace["policy_edit_candidates"] = [ref for ref in self.records if ref not in self.adoptable]
        return pages

    def schema(self, schema, prepare):
        action = schema["properties"]["action"]["anyOf"][0]
        text = {"type": "string", "minLength": 1}
        checked = _array({"type":"string"})
        checked["minItems"] = 1
        use = _object({"ref": _refs(self.adoptable) if self.adoptable else text,
                       "checked":checked, "reason":text})
        _schema_field(action, "adopted_policies", _array(use, empty_only=not self.adoptable))
        if prepare:
            return
        # Every arm proposes over the same interface. Assignment is applied only
        # after the manager has made its decisions, inside the transaction.
        memory = action["properties"]["memory"]["properties"]
        refs = memory["upserts"]["items"]["anyOf"][0]["properties"]["sources"]["items"]
        keep = _object({"mode":{"const":"KEEP"}, "evidence":_array(refs)})
        evidence = {**_array(refs), "minItems":1}
        task_edit = _object({"mode":{"const":"EDIT"}, "evidence":evidence, **memory})
        views = {"task":{"anyOf":[keep, task_edit]}}
        for target in TARGETS:
            if not self.linked:
                views[target] = keep
                continue
            fields = dict(condition=text, content=text, evidence_check=text,
                          operation=_refs(OPERATIONS[target]), preserve=text)
            edits = [_object(fields)]
            old = [r for r, record in self.records.items() if record.get("target") == target]
            if old:
                edits.append(_object({**fields,"ref":_refs(old)}))
            edit = _object({"mode":{"const":"EDIT"}, "evidence":evidence,
                            "upserts":_array({"anyOf":edits}),
                            "retire_ids":_array(_refs(old) if old else text, empty_only=not old)})
            views[target] = {"anyOf":[keep, edit]}
        action["properties"]["memory"] = _object(views)

    def _check_task_feedback(self, proposal, evidence, readable):
        """Keep claimed feedback support attached to a resulting task version."""
        def includes_feedback(sources):
            return any(ref.partition(":")[0] == self.feedback for ref in sources)

        entries = proposal["upserts"]
        if (not self.linked or not includes_feedback(evidence) or proposal["retire_ids"]
                or any("withdraw" in item for item in entries)):
            # Withdrawals can use feedback to remove support. It need not become a
            # supporting citation on the surviving fact.
            return
        store = self.manager.store
        for item in entries:
            sources = store.source_refs(item["sources"], lambda r: require_known(r, readable))
            if includes_feedback(sources):
                return
            if "ref" in item:
                old = store.resolve(item["ref"])
                if (item["condition"] == old["condition"] and item["content"] == old["content"]
                        and includes_feedback(old["sources"])):
                    # Store.patch preserves prior sources for an unchanged claim.
                    return
        raise RecoverableAction(
            f"Task EDIT claims current feedback {self.feedback} as evidence, but none of the resulting "
            "task records cites it. Add its reference only to the record it supports. If the feedback "
            "only triggered review, remove it from task.evidence and cite the actual grounds there.")

    def effective_action(self, action, readable):
        """Translate independent view decisions to one atomic, versioned bank patch."""
        flat = {"upserts":[], "retire_ids":[]}
        proposals = action["memory"]
        # Store the proposed transaction even if a later validation or capacity check fails.
        # status / changed describe execution; an EDIT in this field is only a proposal.
        blocked = [target for target, view in proposals.items() if view["mode"] == "EDIT"
                   and target not in self.writable]
        self.trace.update(proposed_views=proposals, frozen_policy_edits=blocked)
        for target, proposal in proposals.items():
            if proposal["mode"] == "KEEP":
                continue
            if target not in self.writable:
                continue
            if not proposal["upserts"] and not proposal["retire_ids"]:
                raise InvalidAction("An empty edit should be expressed as KEEP")
            cited = self.manager.store.source_refs(proposal["evidence"], lambda r: require_known(r, readable))
            if target == "task":
                self._check_task_feedback(proposal, cited, readable)
            if target in TARGETS:
                if self.feedback not in {"e"+EVENT.fullmatch(ref)[1] for ref in cited}:
                    raise InvalidAction("A management policy edit needs evidence from the current user feedback")
                # Keep the references the manager actually saw. A read version can
                # carry an original citation whose text was never opened directly.
                # Store.patch validates the submitted refs and expands their lineage.
                sources = list(dict.fromkeys([*proposal["evidence"], self.answer]))
            for entry in proposal["upserts"]:
                if target == "task":
                    flat["upserts"].append(dict(entry, target=target))
                else:
                    flat["upserts"].append(dict(entry, target=target, sources=sources))
            flat["retire_ids"].extend(proposal["retire_ids"])
        return {**action, "memory":flat}

    def patch(self, action, readable):
        edits = []
        for item in action["memory"]["upserts"]:
            row = dict(item)
            if row.get("target") in TARGETS:
                if any(not row[k].strip() for k in ("content", "evidence_check", "preserve")):
                    raise InvalidAction("A management procedure must specify its evidence, action and constraints")
                row["content"] = compact(dict(procedure=row.pop("content"), evidence_check=row.pop("evidence_check"),
                                              operation=row.pop("operation"), preserve=row.pop("preserve")))
            edits.append(row)
        return self.manager.store.patch(edits, action["memory"]["retire_ids"],
            lambda r: require_known(r, readable | self.records.keys()), self.manager.limits.memory,
            expand_sources=True, preserve_unchanged_sources=True, writable_targets=self.writable,
            scoped=getattr(self.manager, "base_harness", None) in (
                "scoped_tf", "scoped_induction", "scoped_induction_coevolving"))

    def adoption(self, action, readable):
        uses = action["adopted_policies"]
        refs = [u["ref"] for u in uses]
        if len(set(refs)) != len(refs):
            raise InvalidAction("A policy can be adopted only once in a decision")
        request_refs = {r["ref"] for r in self.observed.get("request", []) if r.get("ref")}
        for u in uses:
            for ref in u["checked"]:
                require_known(ref, readable | request_refs)
        return uses

    def outcome(self, action, uses, view, readable):
        store = self.manager.store
        operations = set()
        lineage = []
        for pos, item in enumerate(view if self.prepare else ()):
            refs = [item["ref"]] if "ref" in item else item["sources"]
            versions = [r for r in refs if MEMORY.fullmatch(r)]
            typ = "summarize" if "text" in item else ("select_memory" if versions else "select_source")
            if self.prepare:
                operations.add(typ)
            lineage.append(dict(item_index=pos, representation=typ, memory_refs=versions,
                                source_refs=store.source_refs(refs, lambda r: require_known(r,readable))))
        if self.prepare:
            for step in self.trace["steps"]:
                if not step.get("charged_calls"):
                    continue
                if step["tool"] in ("search", "open_case"):
                    operations.add(step["tool"])
                elif step["tool"] == "open" and any(EVENT.fullmatch(ref) for ref in step["returned_refs"]):
                    operations.add("open_source")
            if not view:
                operations.add("empty")
        else:
            mem = action["memory"]
            task_edits = [item for item in mem["upserts"] if item.get("target","task") == "task"]
            for item in task_edits:
                operations.add("withdraw" if "withdraw" in item else "update" if item.get("ref") else "add")
            # Revising a version already deactivates it. A redundant retirement of
            # that version leaves its logical memory active under the new version.
            revised = {i["ref"] for i in task_edits if "ref" in i}
            retires = {r for r in mem["retire_ids"] if r not in revised
                       and store.resolve(r).get("target","task") == "task"}
            if retires:
                operations.add("retire")
                if any(retires.intersection(i["sources"]) for i in task_edits):
                    operations.add("merge")
            if not operations:
                operations.add("keep")
        alignment = []
        for u in uses:
            content = self.adoptable[u["ref"]]["content"]
            expected = content.get("operation") if isinstance(content,dict) else None
            alignment.append(dict(ref=u["ref"], expected_operation=expected,
                actual_operations=sorted(operations), matches=(expected in operations if expected else None)))
        return dict(policy_alignment=alignment, policy_adopted=[u["ref"] for u in uses], policy_use=uses,
                          actual_operations=sorted(operations), delivery_lineage=lineage)
