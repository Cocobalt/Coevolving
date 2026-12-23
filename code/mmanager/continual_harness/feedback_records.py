"""Private routing and provenance for scoped experience and its exclusions."""
import json

from .induction import _identity, protected
from .policy import _array, _refs
from .storage import WRITE_POLICIES, compact


def user_text(event):
    """In a recorded dialogue the previous feedback can also be the next request."""
    text = event["text"]
    return json.loads(text)["text"] if event.get("kind") == "feedback" else text


def binding(stage, scope, purpose=None):
    m = stage.manager
    keys = protected(m)
    if scope == "case":
        keys["task_object"] = _identity(m, stage.cycle.observed)[0]
    bound = dict(scope=scope, keys=keys)
    if purpose in WRITE_POLICIES:
        bound["purpose"] = purpose
    return bound


def ids(items):
    return dict(_array(_refs(items)), maxItems=len(items)) if items else _array({"type": "string"}, empty_only=True)


def authorized(stage, target):
    """Check visibility and identity without scoring or opening any candidate text."""
    m = stage.manager
    task = target == "task"
    if not task and target not in m.visible_policy_targets:
        return
    boundaries = [binding(stage, "logical")]
    if task:
        boundaries.append(binding(stage, "case"))
    elif target == "memory_policy":
        # Keep the original unlabelled binding valid for legacy rules.
        boundaries.extend(binding(stage, "logical", p) for p in WRITE_POLICIES)
    for i, v, b in m.store.db.execute(
            "SELECT id,version,binding FROM memories WHERE target=? AND active=1 AND binding IS NOT NULL",
            (target,)):
        ref = f"m{i}@{v}"
        bound = json.loads(b)
        if bound in boundaries and m.store.visible_ref(ref, memory_target=target, public_only=True):
            yield ref, bound


def records(stage, target, query, budget, preferred=(), *, catalog=False, scope=None):
    """Authorize before ranking. Show both sides of applicability even in the catalog."""
    m, cycle, tr = stage.manager, stage.cycle, stage.trace
    task = target == "task"
    if not query or not stage.tools_left or budget <= 0:
        return {}
    allowed = {ref: bound.get("purpose") for ref, bound in authorized(stage, target)
               if scope is None or bound["scope"] == scope}
    if not allowed:
        return {}
    groups = allowed if target == "memory_policy" and len(set(allowed.values())) > 1 else None
    hits = m.store.search(query, "memory", memory_target=target, public_only=True,
                          allowed_versions=allowed, groups=groups)
    ordered = list(dict.fromkeys([r for r in preferred if r in allowed] + [h["ref"] for h in hits]))
    stage.charge("search", target=target, returned_refs=ordered)
    page = {}
    for ref in ordered:
        entry = m.store.resolve(ref)
        short = {k: entry[k] for k in (("condition",) if task and catalog else ("condition", "content"))}
        if "avoid" in entry:
            short["avoid"] = entry["avoid"]
        if not task and not cycle.prepare:
            # Keep past reactions for Update. They are not instructions for the next request.
            observed = [m.counter.clip(y["text"], 96) for x in m.store.policy_history(ref, limit=2, adopted_only=True)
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
    if page and not (task and catalog):
        stage.read(page)
    if task:
        # Prepare charges the directory when it is shown, then charges opened bodies separately.
        tr.update(candidate_versions=ordered, read_versions=[] if catalog else list(page))
    else:
        tr["policy_loaded"] = list(cycle.records)
        tr["policy_edit_candidates"] = [r for r in cycle.records if r not in cycle.adoptable]
    return page


def uses(stage, adopted):
    records = stage.cycle.adoptable
    return [dict(ref=r, purpose=records[r]["binding"].get("purpose", records[r]["target"]))
            for r in dict.fromkeys(adopted) if r in records]
