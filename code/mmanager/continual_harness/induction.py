"""Two frozen decisions. Identity gates edits; distinct raw cases can support a new method."""
import hashlib
import json
import re

from .policy import _array, _object, _refs
from .scoped_update import (CHANGE, TEXT, _generic, _related, _support, interpret,
                            norm, validate_binding)
from .storage import InvalidAction, compact
from .base_harness import COEVOLVING, FEEDBACK

WRITERS = ("scoped_induction", COEVOLVING, FEEDBACK)
CHECK = ". Check against the current input. "
EVIDENCE_FEEDBACK = """
The decision record distinguishes a method used to select evidence from one whose text
was sent to the actor. A missing supplement is not proof of missing information: the actor
always received the full request. A trace is a lead, never user evidence. If the user explicitly
revises a general requirement, preserve the same property and task scope. A complaint about
this answer alone does not authorize changing a general requirement."""
EVIDENCE_EDIT = """
Compare the feedback with selection_review. For each affected judgment distinguish omitted
reference material, already visible information and actor errors. Do not infer causality.
For an explicitly corrected evidence requirement of the SAME allowed method use update
mode evidence when available. Preserve its operation and scope. Supply the full revised
current_evidence (which parts to inspect together and what to do if unknown) and skip_if.
Do not import the old object's facts. Keep local exceptions local. Do not edit for unclear
feedback. When inducing, each independent user quote must support the same specific check."""

EXTRACT = """Read the final user feedback (last field). Compare it to the actual request and answer.
First describe the needed operation, then decide the relation to that specific answer.
- followup: accepts the answer and moves on to ANOTHER deliverable. Different output or
topic, without an identified error in the original. No changes or support.
- critique: asks to clarify, fill in or fix an aspect of the SAME deliverable (even a short
imperative without criticism), or corrects a fact. A local clarification is not a general rule.
- instruction: states a general standard, changes one or withdraws evidence.
- unclear: generic praise or vague dissatisfaction. No changes or support.

Examples of complete outputs (do not copy their contents).
User: "Thank you, that was well done. Can you also turn it into a speech?"
{"need":"adapt text to a speech","signal":"followup","changes":[]}
User: "You omitted the deadline from that memo."
{"need":"check deadlines in memos","signal":"critique","changes":[{"quote":"You omitted the deadline from that memo.","scope":"case","object":"","value":"","field":"deadline","intent":"requirement","condition":"This memo","content":"Check for a deadline in the source."}]}
User: "Invoices require a tax rate."
{"need":"tax rate on invoices","signal":"instruction","changes":[{"quote":"Invoices require a tax rate.","scope":"logical","object":"","value":"","field":"tax rate","intent":"requirement","condition":"Preparing invoices","content":"State the applicable tax rate."}]}
User: "Remove the tax rate requirement for invoices."
{"need":"tax rate on invoices","signal":"instruction","changes":[{"quote":"Remove the tax rate requirement for invoices.","scope":"logical","object":"","value":"","field":"tax rate","intent":"withdrawal","condition":"Preparing invoices","content":"Cancel the tax rate requirement."}]}
Read scope from the quoted USER requirement, not the particular document in the request.
An explicitly stated standard for a class of tasks has logical scope even if the original request
was about a single item. A critique about the present object can be indexed without a durable edit. A personal
preference requires trusted_single_user. Use the shortest verbatim clause supporting each change.
Use a stable property independent of its value. No management policies. Do not infer a problem
from a successful response followed by another request. Always extract explicit instructions,
corrections and withdrawals. A single exception does not cancel a general method."""

COMPARE = """Return two independent lists. Act on specific feedback, even in an empty library.
A new mandatory field for a class of documents, with no match:
{"local_edits":[{"change":"c1","op":"add"}],"induced_rules":[]}
An explicit correction of a matching requirement:
{"local_edits":[{"change":"c1","op":"update","ref":"m7@2","mode":"replace","condition":"Preparing invoices","content":"Report the revised tax rate."}],"induced_rules":[]}
A cancellation:
{"local_edits":[{"change":"c1","op":"retire","ref":"m7@3"}],"induced_rules":[]}
Two different receipts were criticized for missing the same information:
{"local_edits":[],"induced_rules":[{"op":"induce","support_spans":["E1","E2"],"field":"tax amount","condition":"Preparing receipts","operation":"Check whether tax is itemized","current_evidence":"Read the charge breakdown on this receipt","skip_if":"there is no tax information or it is already itemized"}]}
Examples illustrate the interface only. Never copy their content.
Specific corrections to an existing rule take priority over adding another. One clear reusable
instruction is sufficient: use add even when no earlier cases are available.
1. local_edits: edit only an allowed target for the SAME property, object and scope. Add a new
fact or explicit standing instruction with add. Update only verified corrections. For extend keep
what is still supported. Retire on explicit cancellation only. For withdraw remove a wrong edge and
supply the narrower remaining content only if the displayed remaining evidence supports it. Otherwise
return an empty remaining_content to stop use. A pending source review may be restored only by
rewriting from remaining live evidence. Prefer KEEP (empty list) for isolated comments that need
only the case archive. Record no duplicate task rule.
2. induced_rules: even when local_edits is empty, compare the CURRENT and EARLIER real cases.
First test if both users independently requested the SAME concrete action on their own answers.
Two requests for further work, or a shared genre, do not suffice. Different checks mean [].
Do NOT borrow an action from only one of the cases. Compare quoted feedback before generalizing.
When different items demonstrate the SAME actionable check, create a conditional method.
Cite the visible feedback E IDs from BOTH the current and earlier cases. Never cite a need, answer,
or topic match. Distinguish missing vs incomplete coverage. Use field for the stable operation.
Write a complete condition describing task and audience. In operation give a brief reusable check.
In current_evidence say what to verify in the NEW input. In skip_if state when to skip that check.
Use no examples, no e.g., no proper names, no specific terms, no values or codes from the cases.
Use generic category nouns even when the user supplied a name. Never transfer a past defect or
answer. Never generalize personal preferences across users.
Example: two distinct technical explanations omit different constraints. A method may check which
constraints the CURRENT source specifies and report them only if requested and not already present.
If an existing method already matches, use support to add evidence without changing its scope.
Do not create a duplicate. Empty induced_rules is correct if there is no common check.
Both local revision and induction may use the same current feedback. No management policies."""


JOINT = """Compare actual feedback in independent_cases first. Return induced_rules before local_edits.
Look for the shared operation behind different objects. If two users independently identify the
same missing check, create one transferable method. If they have different goals, return [].
Example for two unrelated receipts each criticized for missing taxes:
{"induced_rules":[{"op":"induce","support_spans":["E1","E2"],"field":"tax breakdown","condition":"When preparing a receipt","operation":"Check the tax breakdown","current_evidence":"Consult this receipt's charge details","skip_if":"the check is already satisfied or lacks supporting current evidence"}],"local_edits":[]}
Use actual displayed feedback E IDs from current and earlier cases, never copy examples.
No example names or values, even after "like". Specify when to skip the operation.
For current_evidence name the part of the NEW task input to read, never cite old feedback. Never assume a fault recurs. A follow-up on another subject, or a shared
topic alone, does not support a common rule. An existing equivalent method gets support only.
Then decide local_edits independently. Update a matching allowed target on explicit correction.
Add local facts only if useful for this particular item later. Avoid storing duplicate claims.
Use KEEP [] when a local observation needs no persistent change. A local exception cannot
cancel a general method. Prioritize the user's stated scope, including explicit exceptions."""


def protected(manager):
    # Only this explicitly replaceable slot may vary. In particular 'object' remains an ACL.
    return {k: v for k,v in manager.scope_keys.items() if k != "task_object"}


def binding_keys(manager, scope):
    keys = protected(manager)
    if scope == "case":
        task = manager.scope_keys.get("task_object") or manager.item_id
        if task:
            keys["task_object"] = task
    return dict(sorted(keys.items()))


def extract(stage, observed):
    m = stage.manager
    prompt = EXTRACT
    if m.base_harness == COEVOLVING:
        prompt += EVIDENCE_FEEDBACK
    raw = stage.call("interpret", prompt, dict(
        trusted_single_user=m.trusted_user_scope, request=observed["request"],
        recent=observed.get("events", []), delivery=observed.get("delivery_decision"),
        answer=observed["answer"],feedback=observed["feedback"]),
        _object(dict(need={"type":"string"},signal=_refs(["critique","instruction","followup","unclear"]),
                     changes=_array(CHANGE))),
        max_tokens=stage.output_left//2)
    stage.trace.update(signal=raw["signal"])
    if raw["signal"] in ("followup","unclear"):
        raw["changes"] = []
    stage.trace["learning_need"] = m.counter.clip(raw["need"].strip(), 128)
    return raw


def _identity(manager, observed):
    # No access to task metadata in the Manager prompt. Replayed requests have the same identity.
    request = [norm(x["text"]) for x in observed["request"] if x["role"] == "user"]
    item = (manager.scope_keys.get("task_object") or manager.item_id or
            hashlib.sha256(compact(request).encode()).hexdigest())
    return item, manager.material_id or item


def _cases(stage, observed, changes, trigger):
    m, tr = stage.manager, stage.trace
    store = m.store
    user = observed["feedback"]["text"]
    need = tr.get("learning_need") or " ".join(c["field"] for c in changes.values())
    proofs = [c["support"] for c in changes.values() if c["scope"] != "personal" and
              c["intent"] in ("requirement", "correction", "repetition")]
    if not changes and not tr.get("unsupported") and need and tr.get("signal")=="critique" and not _generic(user):
        proofs = [_support(trigger,user)]
    return case_page(stage, observed, need, proofs, trigger)


def case_page(stage, observed, need, proofs, trigger):
    """Index original evidence and present independent cases within the remaining budget."""
    m, tr = stage.manager, stage.trace
    store = m.store
    proofs = list(dict.fromkeys(proofs))
    item, material = _identity(m, observed)
    scope = protected(m)
    if not need or not store.index_learning_case(trigger["ref"],need,proofs,scope,item,material):
        return [], {}
    tr["case_indexed"] = "case:"+trigger["ref"]
    stage.used["index_tokens"] = m.counter.count(need)
    stage.used["index_vectors"] = 1
    if m.base_harness not in WRITERS or not proofs or not stage.tools_left:
        return [], {}
    hits = store.learning_hits(need,scope,before=int(trigger["ref"][1:]),item=item,material=material)
    stage.charge("search", target="induction", query=need,
                 returned_refs=[case["case_ref"] for case,_,_ in hits])
    if not hits:
        return [], {}
    # Only displayed verifiable feedback spans are citable. Short linked request/answer
    # excerpts are for comparison and cannot be promoted into proof by the model.
    pages, spans = [], {}
    cap = stage.read_left * 3 // 5
    def show(case, refs, current):
        def excerpt(ref, limit):
            record = store.resolve(ref)
            text = m.counter.clip(record["text"],limit)
            return dict(ref=ref, role=record["role"], text=text, complete=text==record["text"])
        quotes = {}
        for ref in refs:
            if store.obsolete_support(ref) or store.withdrawn(ref):
                continue
            value = store.resolve(ref)["text"]
            if not value.strip() or m.counter.count(value)>384:
                continue
            alias = f"E{len(spans)+len(quotes)+1}"
            quotes[alias] = dict(ref=ref,text=value)
        if not quotes:
            return
        inputs = [r for r in case["input_refs"] if store.resolve(r)["role"]=="user"]
        if not inputs:
            return
        card = dict(case_ref=case["case_ref"],current=current,
                    request=excerpt(inputs[0],192), answer=excerpt(case["answer_ref"],224),
                    feedback=quotes)
        if len(inputs)>1:
            card["followup"] = excerpt(inputs[-1],96)
        if m.counter.count(compact([*pages,card])) > cap:
            return
        spans.update({k:(case["case_ref"],v["ref"]) for k,v in quotes.items()})
        pages.append(card)
    show(store.feedback_case(trigger["ref"]),proofs,True)
    if not pages:
        return [], {}
    for case, row, score in hits:
        if row["proofs"]=="[]":
            continue
        show(case,json.loads(row["proofs"]),False)
        if len(pages)>=5:
            break
    if len(pages)<2:
        return [], {}
    stage.read(pages)
    tr.update(induction_read=[p["case_ref"] for p in pages],support_map=spans)
    return pages, spans


def _options(opts):
    return _array({"anyOf":opts} if opts else TEXT, empty_only=not opts)


def schema(changes, records, allowed, spans, used=()):
    local, induction = [], []
    for key, c in changes.items():
        def add(op, **extra):
            local.append(_object(dict(change={"const":key}, op={"const":op}, **extra)))
        candidates, intent = allowed[key], c["intent"]
        if intent == "withdrawal":
            if candidates:
                add("retire",ref=_refs(candidates))
        elif intent == "withdraw_source":
            for ref in candidates:
                add("withdraw",ref={"const":ref},source=_refs(records[ref]["sources"]),
                    remaining_content={"type":"string"})
        else:
            if intent != "repetition" and (not candidates or intent=="exception"):
                add("add")
            if candidates and intent not in ("exception","repetition"):
                add("update",ref=_refs(candidates),mode=_refs(["extend","replace"]),
                    condition=TEXT,content=TEXT)
                eligible = [ref for ref in candidates if ref in used and
                            records[ref]["binding"]["scope"]=="logical"
                            and CHECK in records[ref]["content"]]
                if eligible and c["scope"]=="logical" and intent in ("correction","requirement"):
                    add("update",ref=_refs(eligible),mode={"const":"evidence"},
                        current_evidence=TEXT,skip_if=TEXT)
            if candidates and intent == "repetition":
                add("support",ref=_refs(candidates))
    pending = [r for r,v in records.items() if v.get("review_required")]
    if pending:
        local.append(_object(dict(op={"const":"review"},ref=_refs(pending),remaining_content={"type":"string"})))
    if spans:
        anchors = {**_array(_refs(spans)), "minItems":2}
        induction.append(_object(dict(op={"const":"induce"},support_spans=anchors,
                                      field=TEXT,condition=TEXT,operation=TEXT,current_evidence=TEXT,skip_if=TEXT)))
        methods = [k for k,v in records.items() if v["binding"]["scope"]=="logical"
                   and not v.get("review_required")]
        if methods:
            induction.append(_object(dict(op={"const":"support"},ref=_refs(methods),support_spans=anchors)))
    methods = _options(induction)
    edits = _options(local)
    if induction:
        methods["maxItems"] = min(len(spans)//2 + 1, 3)
    if local:
        edits["maxItems"] = len(changes) + len(pending)
    return _object(dict(induced_rules=methods,local_edits=edits))

def abstract_method(stage, rule, pages):
    """Remove only marked illustrative asides. Abstain on residual case-specific identifiers."""
    parts = {}
    illustrative = r"(?i)\s*[\(（]\s*(?:e\.g\.[, ]*|for example\b|for instance\b|例如|比如)[^()（）]*[)）]"
    for field in ("field","operation","current_evidence","skip_if","condition"):
        text = re.sub(illustrative, "", rule[field]).strip().rstrip(".。")
        if field in ("current_evidence", "operation"):
            text = re.sub(r"""(?i)\s+(?:like|such as)\s+['“‘"][^.;?!]+$""", "", text).strip()
        if not text or norm(text) in ("when","if","always","n/a"):
            return None
        parts[field] = text
    sources = [" ".join(s["text"] for s in (p["request"],p["answer"],*p["feedback"].values()))
               for p in pages]
    # IDs and names that appear in just one source are unsuitable as method constants.
    tokens = {m[0] for value in parts.values() for m in re.finditer(r"\b[\w-]+\b",value)
              if any(c.isdigit() for c in m[0]) or m[0].isupper()
              or (m.start() and value[:m.start()].rstrip()[-1:] not in ".!?。")}
    for w in tokens:
        if len(w)>1 and (any(c.isdigit() for c in w) or w[0].isupper()):
            if sum(bool(re.search(r"(?<!\w)"+re.escape(w)+r"(?!\w)",s)) for s in sources)==1:
                stage.trace.setdefault("literal_rejections",[]).append("case_specific_identifier")
                return None
    return dict(rule, **parts)


# Frozen development settings for the deployed multilingual 0.6B retriever.
# This is a rejection heuristic, not a test of textual entailment.
MIN_PAIR = .50
MIN_ACTION = .30


def consistent_support(stage, sources, action):
    """Reject topic-only joins and copies from old rules unrelated to either citation."""
    m = stage.manager
    texts = [m.store.resolve(s)["text"] for s in sources]
    vectors = m.store._vectors([*texts,action])
    stage.used["validation_vectors"] = stage.used.get("validation_vectors",0)+len(vectors)
    stage.used["validation_tokens"] = stage.used.get("validation_tokens",0)+sum(
        m.counter.count(t) for t in [*texts,action])
    sim = vectors @ vectors.T
    alignment = float(sim[-1,:-1].min())
    agreement = float(sim[:-1,:-1].min())
    accepted = agreement >= MIN_PAIR and alignment >= MIN_ACTION
    stage.trace.setdefault("evidence_checks",[]).append(dict(sources=sources,action=action,
        min_pair=agreement,min_action=alignment,accepted=accepted))
    return accepted


def commit(stage, decision, changes, records, allowed, spans, pages):
    m, tr = stage.manager, stage.trace
    store = m.store
    known, edited, handled = set(records), set(), set()
    upserts, retire, derived = [], [], []
    def old(ref):
        if ref in edited or ref not in records:
            raise InvalidAction("Unseen or repeated target")
        row = store.resolve(ref)
        b = row["binding"]
        if not row["active"] or b != records[ref]["binding"] or b["keys"] != binding_keys(m,b["scope"]):
            raise InvalidAction("Stale or incompatible identity")
        edited.add(ref)
        return records[ref]
    def write(b, condition, content, sources, ref=None):
        validate_binding(b)
        if not condition.strip() or not content.strip():
            raise InvalidAction("Empty rule")
        if not ref and any(r["binding"]==b and norm(r["content"])==norm(content) and
                           norm(r["condition"])==norm(condition) for r in [*records.values(),*upserts]):
            return
        row = dict(target="task",binding=b,condition=condition,content=content,
                   sources=list(dict.fromkeys(sources)))
        if ref:
            row["ref"] = ref
        known.update(row["sources"])
        upserts.append(row)
    def narrow(row, text, left):
        if not left or not text.strip() or norm(text)==norm(row["content"]):
            # Conservative: never retain an unchanged composite after losing a citation.
            retire.append(row["ref"])
            return
        write(row["binding"],row["condition"],text,left,row["ref"])

    unique_edits = {compact(e):e for e in decision["local_edits"]}
    for edit in unique_edits.values():
        op, ref = edit["op"], edit.get("ref")
        if op == "review":
            row = old(ref)
            if not row.get("review_required"):
                raise InvalidAction("No pending review")
            narrow(row, edit["remaining_content"], row["sources"])
            continue
        k = edit["change"]
        if k in handled or (ref and ref not in allowed[k]):
            raise InvalidAction("Invalid per-change edit")
        handled.add(k)
        c = changes[k]
        if not ref:
            write(c["binding"], c["condition"], c["content"], [c["support"]])
            continue
        row = old(ref)
        if row["binding"] != c["binding"] and tr.get("evidence_matches",{}).get(k)!=ref:
            raise InvalidAction("No authority to revise this identity")
        if op == "retire":
            retire.append(ref)
        elif op == "withdraw":
            if edit["source"] not in row["sources"]:
                raise InvalidAction("Unrelated evidence")
            narrow(row,edit["remaining_content"],[s for s in row["sources"] if s!=edit["source"]])
        elif op == "support":
            write(row["binding"],row["condition"],row["content"],[ref,c["support"]],ref)
        elif op == "update" and edit["mode"]=="evidence":
            operation, marker, _ = row["content"].partition(CHECK)
            if (m.base_harness != COEVOLVING or ref not in tr.get("reviewed_methods", [])
                    or not marker or c["scope"]!="logical" or tr.get("signal")!="instruction"
                    or not edit["current_evidence"].strip() or not edit["skip_if"].strip()):
                raise InvalidAction("No explicit evidence revision of an applied method")
            revised = (operation + CHECK + edit["current_evidence"].strip() + ". Skip if "
                       + edit["skip_if"].strip() + " or the current instructions conflict.")
            write(row["binding"],row["condition"],revised,[ref,c["support"]],ref)
            tr.setdefault("evidence_revisions",[]).append(dict(previous=ref,feedback=c["support"]))
        elif op == "update":
            write(row["binding"],edit["condition"],edit["content"],
                  ([ref] if edit["mode"]=="extend" else [])+[c["support"]],ref)
    for rule in decision["induced_rules"]:
        # The candidate page already enforces distinct object and source-material identities.
        anchors = list(dict.fromkeys(rule["support_spans"]))
        cases = {spans[k][0] for k in anchors}
        if len(cases)<2 or tr["case_indexed"] not in cases:
            tr.setdefault("rejected_inductions",[]).append("Need current and independent prior evidence")
            continue
        sources = [spans[k][1] for k in anchors]
        if any(not store.visible_ref(s,public_only=True) or store.obsolete_support(s) for s in sources):
            raise InvalidAction("Stale support")
        # A second channel cannot lend authority by copying the recalled rule.
        action_text = (records[rule["ref"]]["content"] if rule["op"]=="support" else rule["operation"])
        if not consistent_support(stage,sources,action_text):
            tr.setdefault("rejected_inductions",[]).append("Weak raw agreement or action alignment")
            continue
        count = len(upserts)
        if rule["op"]=="support":
            ref = rule["ref"]
            row = old(ref)
            if row["binding"]["scope"]!="logical":
                raise InvalidAction("No cross-object revision")
            write(row["binding"],row["condition"],row["content"],[ref,*sources],ref)
        else:
            rule = abstract_method(stage,rule,[p for p in pages if p["case_ref"] in cases])
            if not rule:
                tr.setdefault("rejected_inductions",[]).append("Incomplete or case-specific method")
                continue
            binding = dict(scope="logical",keys=binding_keys(m,"logical"),object="",
                           field=norm(rule["field"]),local="")
            content = (f'{rule["operation"]}. Check against the current input. {rule["current_evidence"]}. '
                       f'Skip if {rule["skip_if"]} or the current instructions conflict.')
            write(binding,rule["condition"],content,sources)
        if len(upserts)>count:
            derived.append(dict(op=rule["op"],index=count,cases=sorted(cases),sources=sources))
    action = dict(tool="commit",memory=dict(upserts=upserts,retire_ids=retire),adopted_policies=[])
    outcome = stage.cycle.outcome(action,[],[],known)
    changed = stage.cycle.patch(action,known)
    for link in derived:
        link["version"] = changed[link.pop("index")]
    if changed and changes and all(c["intent"] in ("withdrawal","withdraw_source") for c in changes.values()):
        store.db.execute("INSERT OR IGNORE INTO task_control_events VALUES(?)",(int(tr["trigger"][1:]),))
    tr.update(status="accepted",commit=action,changed=changed,induced=derived,**outcome,
              outcome="edited" if changed else "keep")


def _review(stage, observed, records):
    """Re-read actual evidence only within the shared Update allowance."""
    from .storage import EVENT
    receipt = observed.get("delivery_decision") or {}
    uses = [u for u in receipt.get("method_uses", []) if u["ref"] in records]
    stage.trace["reviewed_methods"] = [u["ref"] for u in uses]
    selected = set(receipt.get("selected_refs", []))
    view = dict(uses=uses, excerpts=[])
    if not stage.tools_left or stage.read_left<64:
        return view
    refs = [g for u in uses for g in u["grounds"]] + receipt.get("read_evidence", [])
    for ref in dict.fromkeys(refs):
        if not EVENT.fullmatch(ref):
            continue
        row = stage.manager.store.resolve(ref)
        if row["kind"] != "corpus":
            continue
        text = stage.manager.counter.clip(row["text"], 192)
        snippet = dict(ref=ref,text=text,complete=text==row["text"],selected=ref in selected)
        if stage.manager.counter.count(compact(view["excerpts"]+[snippet]))>stage.read_left:
            break
        view["excerpts"].append(snippet)
        if len(view["excerpts"])>=6:
            break
    if view["excerpts"]:
        stage.charge("open",target="selection_review",returned_refs=[x["ref"] for x in view["excerpts"]])
        stage.read(view["excerpts"])
    return view


def update(stage, observed):
    m, tr = stage.manager, stage.trace
    trigger = m.store.resolve(stage.cycle.feedback)
    tr["trigger"] = trigger["ref"]
    changes = interpret(stage,observed,trigger)
    tr["changes"] = changes
    pages, spans = _cases(stage,observed,changes,trigger)
    if m.base_harness not in WRITERS or not (changes or spans):
        tr.update(status="accepted",outcome="archive_only" if m.base_harness not in WRITERS
                  else "no_supported_change",actual_operations=["keep"])
        return
    records, allowed = _related(stage,changes,observed)
    extra = {}
    prompt = JOINT if spans else COMPARE
    if m.base_harness == COEVOLVING:
        extra["selection_review"] = _review(stage, observed, records)
        prompt += EVIDENCE_EDIT
    spec = schema(changes,records,allowed,spans,tr.get("reviewed_methods", ()))
    if all(v.get("maxItems")==0 for v in spec["properties"].values()):
        tr.update(status="accepted",outcome="keep",actual_operations=["keep"])
        return
    decision = stage.call("reconcile", prompt,dict(**extra,
        current_feedback=observed["feedback"]["text"],changes=changes,allowed_targets=allowed,
        complete_versions=list(records.values()),independent_cases=pages,
        free_memory_tokens=m.limits.memory-m.store.memory_usage()),spec)
    commit(stage,decision,changes,records,allowed,spans,pages)
