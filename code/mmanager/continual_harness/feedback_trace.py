"""Manager-only evidence of what was actually selected, omitted and written."""
import json
from itertools import zip_longest

from .feedback_records import WRITE_POLICIES, binding
from .feedback_policy_edit import EDIT_PROTOCOLS, has_selection
from .storage import compact


def _prepare(store, feedback):
    case = store.feedback_case(feedback)
    if case and case["prepare_ref"] and store.case_visible(case):
        return json.loads(store.resolve(case["prepare_ref"])["text"])


def _writer(store, row):
    """A citation identifies a request. Only an exact version match identifies its writer."""
    # A batch may learn from an earlier subset excluding the triggering request.
    saved = store.db.execute("""SELECT e.body FROM feedback_writers w
        JOIN events e ON e.id=w.decision WHERE w.ref=?""", (row["ref"],)).fetchone()
    if saved:
        return json.loads(saved[0])
    keys = dict.fromkeys(store.resolve(s)["request"] for s in row["sources"])
    for key in keys:
        for body, in store.db.execute("SELECT body FROM events WHERE request=? AND kind='refine'", (key,)):
            tr = json.loads(body)
            if (tr.get("status") == "accepted" and
                    any(e["ref"] == row["ref"] and e["op"] != "delete" for e in tr.get("edits", []))):
                return tr
    return {}


def _refine(store, feedback):
    request = store.resolve(feedback)["request"]
    for body, in store.db.execute("SELECT body FROM events WHERE request=? AND kind='refine'", (request,)):
        trace = json.loads(body)
        if trace.get("feedback_ref") == feedback:
            return trace
    return {}


def _selection_policies(tr):
    # The same action lists guide-only task versions and actual policy uses.
    loaded = set(tr.get("policy_loaded", [])) & set(tr.get("policy_adopted", []))
    return [p for p in tr.get("selection", {}).get("adopted", []) if p in loaded]


def attribution_options(manager, case, later_refs=()):
    """Enumerate actual exposure before the receipt's budget or a first-match choice."""
    from .feedback_context import context_options

    if not case or not case.get("prepare_ref") or not manager.store.case_visible(case):
        return {}
    prep = _prepare(manager.store, case["feedback_ref"])
    cards = {}
    used = set(prep.get("delivered_versions", ())) | set(prep.get("selection_methods", ()))
    for card in context_options(manager, case, prep, later_refs):
        ref = card["ref"]
        if "context_policy" in manager.visible_policy_targets:
            cards["c:" + ref] = card
        if "memory_policy" in manager.visible_policy_targets and ref in used:
            cards["u:" + ref] = dict(card, mode="use")
    return cards


def use_witness(manager, card, purpose):
    """Link one actual use to the operation which produced this exact version."""
    ref, store = card["ref"], manager.store
    writer = _audit(manager, store.resolve(ref))
    field = WRITE_POLICIES[purpose]
    if not writer.get(field) or (field == "op" and writer[field] == "update" and "before" not in writer):
        return
    decision = store.db.execute("SELECT decision FROM feedback_writers WHERE ref=?", (ref,)).fetchone()
    if not decision:
        return
    policies = [p for p in writer["policy_adopted"]
                if store.visible_ref(p, memory_target="memory_policy", public_only=True)
                and store.resolve(p).get("binding", {}).get("purpose") == purpose]
    # Quote from the archived decision or version, never from the new reaction.
    trace = card["trace"]
    action = writer[field]
    if field == "interpretation":
        trace = [action]
        action = "解释旧反馈"
    elif field == "op" and "before" in writer:
        trace = list(writer["before"].values()) + trace
        action = "更新（旧版在前）"
    return dict(mode="use", task=ref, writer=f"e{decision[0]}", use=card["action"], action=action,
                adopted=policies, trace=trace, feedback=writer["feedback"],
                **{k:card[k] for k in ("preview","avoid","original_method") if k in card})


def past_decisions(manager, case):
    """Private diagnostic inventory. Never transfer an original vote to a different version."""
    tr = _refine(manager.store, case["feedback_ref"])
    cards = attribution_options(manager, case, tr.get("read_versions", []))
    out = {}
    for card in cards.values():
        if card["mode"] == "context":
            out.setdefault("context_policy", []).append(card)
        else:
            for name in WRITE_POLICIES:
                if observed := use_witness(manager, card, name):
                    out.setdefault(name, []).append(observed)
    return out


def applied(store, feedback):
    """Recover read policies and earlier write policies for this particular answer."""
    tr = _prepare(store, feedback)
    if not tr:
        return None
    used = set(tr.get("delivered_versions", [])) | set(tr.get("selection_methods", []))
    policies = set(tr.get("policy_adopted", []))
    for ref in used:
        if store.visible_ref(ref, memory_target="task", public_only=True):
            writer = _writer(store, store.resolve(ref))
            edit = next((e for e in writer.get("edits", []) if e["ref"] == ref), {})
            policies.update(_adopted(store, writer, edit))
    return dict(versions=sorted(used | policies), selected=len(tr.get("delivered_items", [])),
                references=len(tr.get("candidate_references", [])))


def adoption_links(store, writer, edit):
    """Yield the exact policy and the feedback turn where it was used."""
    def readers(trace):
        return trace.get("interpret_adopted", [u["ref"] for u in trace.get("policy_use", [])
                                                if u.get("purpose") == "feedback_policy"])

    if writer.get("evolution_protocol") in EDIT_PROTOCOLS:
        # With a decision-level edit, credit only the affected slot. A
        # simultaneous batch induction has its own original evidence.
        group = edit.get("basis")
        if group and writer.get("interpret_review", {}).get("basis") == group:
            for ref in readers(writer):
                yield ref, writer.get("feedback_ref")
        change = writer.get("managed_edits", {}).get("choice")
        if change and change["slot"].partition(".")[0] == group:
            for ref in writer.get("direct_adopted", []):
                yield ref, writer.get("feedback_ref")
        return
    if "support" not in edit:
        # Older runs recorded a single union. It is unambiguous only without batches.
        fallback = [] if writer.get("batch_findings") else writer.get("policy_adopted", [])
        for ref in [*readers(writer), *writer.get("direct_adopted", fallback)]:
            yield ref, writer.get("feedback_ref")
        return
    for ref in writer.get("batch_adopted", {}).get(edit["basis"], []):
        yield ref, writer["feedback_ref"]
    # Only task comparisons use the prior Interpret cues. The private
    # comparisons read decisions and raw reactions, not the public task cues.
    if edit.get("target") != "task":
        return
    for alias in [*edit["support"], *edit.get("limits", [])]:
        _, span = writer["support_map"][alias]
        if span in edit["sources"] + edit.get("avoid_sources", []) and store.visible_ref(span, public_only=True):
            feedback = span.partition(":")[0]
            source = writer if feedback == writer.get("feedback_ref") else _refine(store, feedback)
            for ref in readers(source):
                yield ref, feedback


def _adopted(store, writer, edit):
    return list(dict.fromkeys(ref for ref, _ in adoption_links(store, writer, edit)))


def _cue(store, writer, alias, span):
    if alias in writer.get("batch_cues", {}):
        return writer["batch_cues"][alias]
    # A legacy mixed case may have multiple readings of the same passage.
    # Never infer which one was used from its position or the last request.
    cues = store.db.execute("""
        SELECT DISTINCT coalesce(o.need,z.need) FROM learning_cases z
        LEFT JOIN case_operations o ON o.feedback=z.feedback
        JOIN json_each(z.proofs) p ON o.feedback IS NULL OR o.proof=p.value
        WHERE z.feedback=? AND p.value=?""", (int(span.partition(":")[0][1:]), span)).fetchall()
    return cues[0][0] if len(cues) == 1 else ""


def _audit(manager, row):
    """Recover the operation and evidence of this exact version, even with delayed induction."""
    store, clip = manager.store, manager.counter.clip
    writer = _writer(store, row)
    ref = row["ref"]
    edit = next((e for e in writer.get("edits", []) if e["ref"] == ref), {})
    sources = edit.get("sources", [])

    def visible(s):
        case = store.feedback_case(s)
        return case and store.case_visible(case)

    if not sources or not all(map(visible, sources + edit.get("avoid_sources", []))):
        return {}
    group = edit["basis"]
    audit = dict(op=edit["op"], policy_adopted=_adopted(store, writer, edit), sources=sources)
    if "support" in edit:
        retain = writer.get("batch_findings", {}).get(group)
        pairs = [(a, writer["support_map"][a][1]) for a in edit["support"]]
        findings = [_cue(store, writer, a, s) for a, s in pairs if s in sources]
        for alias in edit.get("limits", []):
            span = writer["support_map"][alias][1]
            if span in edit.get("avoid_sources", []) and (cue := _cue(store, writer, alias, span)):
                findings.append("例外 " + cue)
        interpretation = " | ".join(x for x in findings if x)
        if edit.get("avoid_sources"):
            audit["avoid_sources"] = edit["avoid_sources"]
    else:
        retain = writer.get("retain")
        interpretation = writer.get("changes", {}).get(group, {}).get("finding")
    audit["feedback"] = " | ".join(clip(store.resolve(s)["text"], 32 if len(sources) > 1 else 72)
                                    for s in sources[:2])
    if retain:
        audit["retain"] = clip(retain, 96)
    if interpretation:
        audit["interpretation"] = clip(interpretation, 96)
    if edit["op"] == "update":
        identity, version = ref.split("@")
        old = store.resolve(f"{identity}@{int(version)-1}")
        if (old.get("binding") == row["binding"] and
                all(map(visible, old["sources"] + old.get("avoid_sources", [])))):
            audit["before"] = {k: clip(old[k], 96) for k in ("condition", "content", "avoid") if old.get(k)}
    return audit


def _task(stage, ref, delivered, used):
    m = stage.manager
    row = m.store.resolve(ref)
    if row.get("binding") not in (binding(stage, "logical"), binding(stage, "case")):
        return None
    record = dict(condition=row["condition"], content=row["content"], delivered=delivered, used=used)
    if row.get("avoid"):
        record["avoid"] = row["avoid"]
    if (delivered or used) and "memory_policy" in m.visible_policy_targets:
        audit = _audit(m, row)
        if audit:
            record["writer"] = audit
    return record


def _excerpts(stage, tr, selected, valid):
    """Use only spans shown in Prepare. Raw feedback and private records are never excerpts."""
    m = stage.manager
    inputs = {x["ref"] for x in stage.cycle.observed["request"]}
    blocked = {x.get("ref") for x in tr.get("delivery_review", [])}
    passages = set(tr.get("current_passages", {}).values())
    material = set(tr.get("material_passages", {}).values())
    omitted = set(tr.get("omitted_history", [])) | set(tr.get("omitted_material", []))
    for ref in tr.get("read_refs", []):
        if not m.store.visible_ref(ref, public_only=True):
            continue
        row = m.store.resolve(ref)
        if ref in passages and ref.partition(":")[0] in inputs and row["kind"] == "request":
            kind = "request_material" if ref in material else "dialogue"
        elif row.get("kind") == "corpus" and getattr(m, "static_material", True):
            kind = "reference"
        else:
            continue
        status = "unconfirmed"
        if ref in selected:
            status = "delivered"
        elif ref in blocked:
            status = "budget"
        elif valid and (kind == "reference" or ref in omitted):
            status = "omitted"
        text = row["text"] if getattr(m, "feedback_review", None) == "v10" else m.counter.clip(row["text"], 128)
        yield dict(ref=ref, role=row["role"], kind=kind, status=status,
                   text=text, preview=text != row["text"])


def selection_record(stage):
    """A bounded sample for Interpret. Fixed logs have no reconstructed selection."""
    m = stage.manager
    tr = _prepare(m.store, stage.cycle.feedback)
    if not tr:
        return {}
    limit = stage.read_left // 4
    valid = tr.get("status") == "accepted" and not tr.get("selection_error") and has_selection(tr)
    selected = [item["ref"] for item in tr.get("delivered_items", []) if "ref" in item]
    page = dict(reference_count=len(tr.get("candidate_references", [])), selected=selected,
                selection_valid=valid, task={}, excerpts=[])
    if "context_policy" in m.visible_policy_targets:
        page["context_policy_adopted"] = _selection_policies(tr)
        route = tr.get("memory_route", {})
        if route.get("status") == "decided":
            page["memory_route"] = dict(choice=route["choice"], adopted=route["adopted"])
    if m.counter.count(compact(page)) > limit:
        page.update(selected=[], selected_count=len(selected))
        if m.counter.count(compact(page)) > limit:
            return {}
    sent, used = set(tr.get("delivered_versions", [])), set(tr.get("selection_methods", []))
    blocked = {x.get("ref") for x in tr.get("delivery_review", [])}
    # Alternate tasks with kept and omitted evidence so one source cannot fill the entire page.
    tasks = sorted(tr.get("read_versions", []), key=lambda r: r not in sent | used)
    groups = {}
    for item in _excerpts(stage, tr, set(selected), valid):
        groups.setdefault((item["kind"], item["status"]), []).append(item)
    for ref, *items in zip_longest(tasks, *groups.values()):
        if ref and m.store.visible_ref(ref, memory_target="task", public_only=True):
            record = _task(stage, ref, ref in sent, ref in used)
            outcome = tr.get("utility", {}).get("outcomes", {}).get(ref)
            if record and outcome:
                record["application"] = outcome
                if outcome == "budget":
                    record["budget_blocked"] = True
            if record and ref in sent and ref in tr.get("method_projections", {}):
                record["delivered_text"] = tr["method_projections"][ref]
            if record and ref in blocked:
                record["budget_blocked"] = True
            if record and m.counter.count(compact({**page, "task": {**page["task"], ref: record}})) <= limit:
                page["task"][ref] = record
        for item in items:
            if item and m.counter.count(compact({**page, "excerpts": [*page["excerpts"], item]})) <= limit:
                page["excerpts"].append(item)
    stage.read(page)
    stage.trace["selection_observed"] = page
    return dict(actual_selection=page)
