"""Compare an earlier feedback span with its own interpretation and committed edit.

These private records say nothing about the effect on a later answer.
"""
import json

from .induction import protected
from .feedback_policy_edit import EDIT_PROTOCOLS
from .storage import compact


def _reply(trace, tool):
    steps = [s for s in trace["steps"] if s["tool"] == tool and s["finish"] == "stop"]
    return json.loads(steps[0]["output"]) if len(steps) == 1 else {}


def _explicit_keep(trace, group):
    if "local_keeps" in trace:
        return group in trace["local_keeps"]
    # Before per-slot logging, a failed or rejected edit could also leave an
    # empty patch. Only the unmodified, completed local choice is evidence.
    slot = group + ".local"
    if any(e.get("slot") == slot for e in trace.get("rejected_edits", [])):
        return False
    return _reply(trace, "reconcile").get("edits", {}).get(slot) == {"op": "keep"}


def _version(store, ref, binding):
    """A predecessor can be inactive. Never revive withdrawn evidence."""
    row = store.resolve(ref)
    if row.get("binding") != binding or row.get("target", "task") != "task":
        return
    for source in row["sources"] + row.get("avoid_sources", []):
        case = store.feedback_case(source)
        if not case or not store.case_visible(case):
            return
    return [row[key] for key in ("condition", "content", "avoid") if row.get(key)]


def fidelity(manager, case, proof, *, before=None):
    """One exact, public finding per span. `before` excludes an in-flight decision."""
    from .feedback_update import _passages

    store, scope = manager.store, protected(manager)
    feedback = case["feedback_ref"]
    if ("memory_policy" not in manager.visible_policy_targets or not store.case_visible(case)
            or store.withdrawn(proof) or store.obsolete_support(proof)):
        return {}
    rows = store.db.execute("""
        SELECT r.id,r.body,z.item FROM learning_cases z
        JOIN events f ON f.id=z.feedback JOIN events r ON r.request=f.request
        WHERE z.feedback=? AND z.boundary=? AND ? IN (SELECT value FROM json_each(z.proofs))
          AND r.role='manager' AND r.kind='refine' AND r.id>f.id AND (? IS NULL OR r.id<?)
          AND json_extract(r.body,'$.feedback_ref')=?""",
        (int(feedback[1:]), compact(dict(sorted(scope.items()))), proof, before, before, feedback)
    ).fetchall()
    if len(rows) != 1:
        return {}
    writer, body, item = rows[0]
    tr = json.loads(body)
    if tr.get("status") != "accepted" or tr.get("answer_ref") != case["answer_ref"]:
        return {}
    event = store.resolve(feedback)
    _, spans = _passages(event, json.loads(event["text"])["text"], manager.counter)
    matches = [(g, c) for g, c in tr.get("changes", {}).items() if spans.get(c["passage"]) == proof]
    if len(matches) != 1:
        return {}
    group, change = matches[0]
    if change["directive"] not in ("none", "require method"):
        return {}
    # Multiple standing directives from one passage may have been folded
    # into one edit slot. A merged slot is not an individual interpretation.
    if change["directive"] == "require method":
        raw = _reply(tr, "interpret").get("changes", [])
        if sum(c["passage"] == change["passage"] for c in raw) != 1:
            return {}

    def evidence(purpose, action, texts, **meta):
        # Older archives recorded the union of several calls. Recover only
        # references selected at the relevant step, never a batch's adoption.
        field, tool = (("interpret_adopted", "interpret") if purpose == "feedback_policy"
                       else ("direct_adopted", "reconcile"))
        used = tr[field] if field in tr else _reply(tr, tool).get("adopted", [])
        if tr.get("evolution_protocol") in EDIT_PROTOCOLS:
            choice = tr.get("managed_edits", {}).get("choice") or {}
            affected = (tr.get("interpret_review", {}).get("basis") if tool == "interpret"
                        else choice.get("slot","").partition(".")[0])
            if affected != group:
                used = []
        adopted = [ref for ref in used
                   if ref in tr["policy_adopted"]
                   and store.visible_ref(ref, memory_target="memory_policy", public_only=True)
                   and store.resolve(ref).get("binding") == dict(scope="logical", keys=scope, purpose=purpose)]
        return dict(mode="fidelity", writer=f"e{writer}", action=action, trace=texts,
                    adopted=adopted, **meta)

    finding = change["finding"]
    out = {"feedback_policy": evidence("feedback_policy", "解释反馈 " + change["scope"], [finding])}
    local = change["directive"] == "none"
    target = "local" if local else "method"
    binding = (dict(scope="case", keys={**scope, "task_object": item}) if local
               else dict(scope="logical", keys=scope))
    prior = tr.get("allowed_targets", {}).get(target, [])
    edits = [e for e in tr.get("edits", []) if e["basis"] == group and e["target"] == "task"
             and e["sources"] == [proof]]
    if not edits and local and _explicit_keep(tr, group):
        op, after, meta = "keep", [], {}
    elif len(edits) == 1:
        ref, op = edits[0]["ref"], edits[0]["op"]
        if op not in ("add", "update") or not store.visible_ref(ref, memory_target="task", public_only=True):
            return out
        if not store.db.execute("SELECT 1 FROM feedback_writers WHERE ref=? AND decision=?",
                                (ref, writer)).fetchone():
            return out
        after = _version(store, ref, binding)
        if not after:
            return out
        meta = dict(task=ref)
    else:
        return out
    meta["finding"] = finding
    kind = "局部" if local else "方法"
    label = f"{op} {kind}，可改旧版 {len(prior)} 项"
    old = []
    if op == "update":
        identity, version = ref.split("@")
        previous = f"{identity}@{int(version)-1}"
        old = _version(store, previous, binding) if previous in prior else None
    elif len(prior) == 1 and store.visible_ref(prior[0], memory_target="task", public_only=True):
        # One displayed alternative is unambiguous. Never guess the intended
        # referent of a keep/add from the order of several candidates.
        old = _version(store, prior[0], binding) or []
    if old:
        label += f"，前 {len(old)} 段为旧版"
    if after:
        label += "，末尾为写入条件及内容"
    # An explicit policy veto has no output version. Its rejected draft is
    # observable only as a decision, never as a fact or an unfavourable outcome.
    managed = tr.get("managed_edits", {})
    slot = group + ".local"
    if (op == "keep" and managed.get("status") == "changed"
            and managed["choice"]["slot"] == slot
            and managed["after"][slot]["op"] == "keep"):
        tentative = managed["before"][slot]
        if "ref" in tentative and (tentative["ref"] not in prior or not _version(store, tentative["ref"], binding)):
            return out
        name = "update_policy" if tentative["op"] == "update" else "storage_policy"
        out[name] = evidence(name, "反馈后撤销写入，以下是未入库的草稿，后效未知",
                             [tentative["condition"], tentative["content"]], **meta)
        return out
    if op == "keep" and not old and len(tr["changes"]) == 1:
        # A single explicit refusal may expose a mistaken reason. It cannot
        # establish that the old bank lacked the information or that it mattered later.
        result = _reply(tr, "reconcile")
        changed = tr.get("managed_edits", {}).get("status") == "changed"
        if not changed and len(result.get("edits", {})) == 1 and (why := result.get("retain", "").strip()):
            label += "，只见保持理由，旧内容未知"
            for purpose in ("storage_policy", "update_policy"):
                out[purpose] = evidence(purpose, label, [why], **meta)
            return out
    # An operation label alone is never a quotable account of what was stored.
    out["storage_policy"] = evidence("storage_policy", op + " " + kind, after or old, **meta)
    # An addition without an observed alternative can show what was saved,
    # but cannot establish how the manager chose between competing versions.
    if old or op == "keep":
        out["update_policy"] = evidence("update_policy", label, old + after, **meta)
    return out
