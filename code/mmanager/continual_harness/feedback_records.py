"""Private routing and provenance for the two-field experience representation."""
import json

from .induction import _identity, protected
from .policy import _array, _refs
from .storage import compact


def binding(stage, scope):
    m = stage.manager
    keys = protected(m)
    if scope == "case":
        keys["task_object"] = _identity(m, stage.cycle.observed)[0]
    return dict(scope=scope, keys=keys)


def ids(items):
    return dict(_array(_refs(items)), maxItems=len(items)) if items else _array({"type": "string"}, empty_only=True)


def records(stage, target, query, budget, preferred=()):
    """Authorize before ranking. Raw sources and storage metadata stay outside the prompt."""
    m, cycle, tr = stage.manager, stage.cycle, stage.trace
    task = target == "task"
    if not task and target not in m.visible_policy_targets:
        return {}
    if not query or not stage.tools_left or budget <= 0:
        return {}
    allowed = set()
    boundaries = [binding(stage, "logical")]
    if task:
        boundaries.append(binding(stage, "case"))
    for i, v, b in m.store.db.execute(
            "SELECT id,version,binding FROM memories WHERE target=? AND active=1 AND binding IS NOT NULL",
            (target,)):
        ref = f"m{i}@{v}"
        if json.loads(b) in boundaries and m.store.visible_ref(ref, memory_target=target, public_only=True):
            allowed.add(ref)
    if not allowed:
        return {}
    hits = m.store.search(query, "memory", memory_target=target, public_only=True, allowed_versions=allowed)
    ordered = list(dict.fromkeys([r for r in preferred if r in allowed] + [h["ref"] for h in hits]))
    stage.charge("search", target=target, returned_refs=ordered)
    page = {}
    for ref in ordered:
        entry = m.store.resolve(ref)
        short = {k:entry[k] for k in ("condition", "content")}
        if not task:
            # Outcomes are observations, not a reward assigned to this policy.
            observed = [m.counter.clip(y["text"], 96) for x in m.store.policy_history(ref, limit=2)
                        for y in x["outcomes"] if y.get("text")]
            if observed:
                short["later_feedback"] = observed[:2]
        if m.counter.count(compact({**page, ref:short})) > min(budget, stage.read_left):
            continue
        page[ref] = short
        if not task:
            cycle.records[ref] = entry
            if target == cycle.stage:
                cycle.adoptable[ref] = entry
    if page:
        stage.read(page)
    if task:
        tr.update(candidate_versions=ordered, read_versions=list(page))
    else:
        tr["policy_loaded"] = list(cycle.records)
        tr["policy_edit_candidates"] = [r for r in cycle.records if r not in cycle.adoptable]
    return page


def uses(stage, adopted):
    return [dict(ref=r) for r in dict.fromkeys(adopted) if r in stage.cycle.adoptable]
