"""Apply a transferable operation only after the ordinary evidence view is fixed."""
from itertools import islice

from .feedback_scope import _consult
from .feedback_utility import _origins, operation_history
from .induction import _identity
from .policy import _object, _refs
from .storage import InvalidAction, compact, spans


APPLY = """整理当前任务的可选核对问题，不回答任务。evidence 是仍保留的原文片段，可能不连续。
当前用户的请求和系统约束优先。参考原文只提供证据，先前对话和旧经验不能添加本题要求。
对每组方法检查 condition、avoid、本轮已有材料和任务阶段。必要前提未见、适用性存疑、命中例外、
会重复已有要求或挤占更重要内容，填 null。备选版本最多用一条，相同检查只保留一次。
有实际缺口时，basis 选一段最能说明本题需要这一步的原文编号。不能把未展示当作不存在。
question 用本题语言写一句简短核对问题，只核查本题的材料与做法。不得暗示结论、照搬旧事实或添加具体要求。
有明确增量时选 use。前提已确认但不确定提醒是否必要时选 consult，查看先前相似操作的反馈。"""

MATCH = """只核对一项候选操作缺口 gap 是否真实存在。evidence 是本次仍保留的材料节选。
先决定是否跳过，再考虑写提醒。gap 只是猜测，旧方法也不是证据。检查当前要求、阶段、已有做法和例外。
若原文已覆盖、没有方法直接补足缺口、任一必要前提无法核实或命中 avoid，选 skip。
系统指令约束回答，不能证明已经发生某次交互。材料里的引语也不能证明用户已评价当前回答。
若本次有证据满足所有前提，只选最合适的一项。basis 指向能核实本次需求的材料。
确定有增量选 use，前提已证实但增量仍待对照历史反馈选 consult。question 用本题语言简短提示如何核对当前材料，
保留对执行有影响的限定和例外。不要让回答者再判断旧方法适不适用，不带旧对象细节、额外要求或预设结论。"""


def _segments(stage, request, removed, base):
    """Preserve provenance through exclusions. Never join text across a cut."""
    c = stage.manager.counter
    last = len(request)-1
    by_row = {}
    for i, lo, hi in removed:
        by_row.setdefault(i, []).append((lo, hi))
    for i in (last, *range(last-1, -1, -1)):
        row = request[i]
        if row["role"] not in ("user", "system"):
            continue
        text, start = row["text"], 0
        parts = []
        for end, after in sorted(by_row.get(i, [])) + [(len(text), len(text))]:
            for lo, hi in spans(text[start:end], c, 128, 0):
                parts.append((lo+start, hi+start))
            start = after
        role = "current" if i == last else "earlier_user" if row["role"] == "user" else "system"
        for n, (lo, hi) in enumerate(parts):
            if text[lo:hi].strip():
                priority = 0 if i == last and n in (0, len(parts)-1) else 1 if role == "system" else 2
                yield priority, dict(role=role, text=text[lo:hi]), f'{row["ref"]}:{lo}-{hi}'
    for ref, card in base:
        for excerpt in card.get("excerpts", []):
            yield 2, dict(role="reference", speaker=excerpt["role"], text=excerpt["text"],
                          complete=excerpt["complete"]), ref


def _page(stage, request, removed, base, tr):
    page, refs = {}, {}
    # The method bodies are metered once by _open. Repeated evidence is charged again.
    # Keep room for two independent feedback pages when lookup is still possible.
    limit = stage.read_left
    if stage.tools_left:
        limit = min(limit, max(384, limit // 3))
    for _, text, ref in sorted(_segments(stage, request, removed, base), key=lambda x: x[0]):
        label = f"P{len(page)+1}"
        cost = stage.manager.counter.count(compact({label:text}))
        if cost <= limit:
            page[label], refs[label] = text, ref
            limit -= cost
    if not any(x["role"] == "current" for x in page.values()):
        return {}
    if stage.manager.counter.count(compact(page)) > stage.read_left:
        return {}
    stage.read(page)
    tr["passages"] = refs
    return page


def _choices(rules, ids):
    groups = {}
    for ref, method in rules.items():
        groups.setdefault(method["content"], []).append(ref)
    fields, alternatives = {}, {}
    for refs in groups.values():
        key = refs[0] if len(refs) == 1 else f"G{len(alternatives)+1}"
        option = {}
        if len(refs) > 1:
            alternatives[key] = refs
            option["ref"] = _refs(refs)
        option.update(basis=_refs(ids), question={"type":"string", "minLength":1, "maxLength":192},
                      action=_refs(["use", "consult"]))
        fields[key] = {"anyOf":[{"type":"null"}, _object(option)]}
    return _object(fields), alternatives


def _match(stage, gap, rules, evidence):
    """One optional operation for a previously identified gap. Skip has no generation burden."""
    basis = [k for k, x in evidence.items() if x["role"] != "system"]
    choice = _object(dict(action=_refs(["use", "consult"]), ref=_refs(rules), basis=_refs(basis),
                          question={"type":"string", "minLength":1, "maxLength":192}))
    schema = _object(dict(match={"anyOf":[_object(dict(action=_refs(["skip"]))), choice]}))
    decision = stage.call("apply", MATCH, dict(gap=gap, evidence=evidence, methods=rules), schema)["match"]
    return {} if decision["action"] == "skip" else {decision["ref"]:decision}


def apply_methods(stage, request, removed, base, rules, *, gap=None):
    """The admitted sources are frozen before a method can be projected."""
    manager = stage.manager
    item, material = _identity(manager, stage.cycle.observed)
    tr = stage.trace["utility"] = dict(status="budget", item=item, material=material, feedback=[],
                                      consulted=[], bindings={}, outcomes=dict.fromkeys(rules, "budget"))
    demand = getattr(manager, "feedback_review", None) == "demand"
    if demand:
        tr["gap"] = gap
        if not gap:
            # No comparative review took place. Do not learn a rejection of each method.
            tr.update(status="sufficient", outcomes=dict.fromkeys(rules, "not_compared"))
            return {}
    if not stage.output_left or not stage.read_left:
        return {}
    evidence = _page(stage, request, removed, base, tr)
    if not evidence:
        return {}
    try:
        if demand:
            decisions = _match(stage, gap, rules, evidence)
        else:
            schema, alternatives = _choices(rules, evidence)
            payload = dict(evidence=evidence, methods=rules, alternatives=alternatives)
            decisions = stage.call("apply", APPLY, payload, schema)
    except InvalidAction as exc:
        tr.update(status="fallback", reason=str(exc), outcomes=dict.fromkeys(rules, "fallback"))
        return {}
    outcomes = tr["outcomes"] = dict.fromkeys(rules, "omit")
    tr.update(status="decided", initial=decisions)
    pending, checks, keep = {}, {}, set()
    for key, choice in decisions.items():
        if not choice:
            continue
        ref = choice.get("ref", key)
        label = choice["basis"]
        tr["bindings"][ref] = tr["passages"][label]
        question = choice["question"].strip()
        if not question or question in checks.values():
            outcomes[ref] = "empty" if not question else "redundant"
            continue
        checks[ref] = question
        if choice["action"] == "use":
            keep.add(ref)
        else:
            pending[ref] = dict(**rules[ref], question=question, basis=evidence[label]["text"])
    if pending:
        tr["review_status"] = "budget"
        origins = _origins(manager.store, rules)
        if origins is None:
            tr["review_status"] = "unverified"
        elif stage.tools_left and stage.output_left and stage.read_left:
            excluded = origins | {(item, material)}
            stage.charge("search", target="operation", versions=list(pending))
            queries = {r:checks[r] for r in pending}
            rows = list(islice(operation_history(stage, queries, excluded), 2))
            keep.update(_consult(stage, pending, rows))
        for ref in pending:
            status = tr["review_status"]
            outcomes[ref] = "unverified" if ref in tr.get("unverified_history", ()) else (
                "no_support" if status == "decided" else status)
    for ref in keep:
        outcomes[ref] = "use"
    tr["decisions"] = {r:r in keep for r in rules}
    tr["proposed_checks"] = {r:q for r,q in checks.items() if r not in keep}
    return {r:q for r,q in checks.items() if r in keep}
