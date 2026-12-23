"""Give a procedure permission to edit a decision, never to supply its evidence."""
from .policy import _object, _refs
from .storage import InvalidAction, compact

CONTENT_LIMIT = 384
EDIT_MODES = {"edit": "feedback_edit_v9_4", "trigger": "feedback_trigger_v9_5",
              "amend": "feedback_amend_v9_5_1", "task_goal": "feedback_task_goal_v9_6",
              "task_evidence": "feedback_task_evidence_v9_7", "v10": "feedback_credit_v10_main"}
EDIT_PROTOCOLS = tuple(EDIT_MODES.values())
AMEND_PROTOCOLS = (EDIT_MODES["amend"], EDIT_MODES["task_goal"], EDIT_MODES["task_evidence"], EDIT_MODES["v10"])
TRIGGERED = ("trigger", "amend", "task_goal", "task_evidence", "v10")
TRIGGER_PROTOCOLS = tuple(EDIT_MODES[key] for key in TRIGGERED)


def has_selection(trace):
    """A supplementary choice can be the only selection on an initially empty route."""
    return any(s.get("tool") in ("select", "apply", "check_addition") for s in trace.get("steps", ()))

TRIGGER = """判断每条管理策略在本次原文中是否适用。先看用户实际要求的产物、操作和所处阶段，再对照策略的条件和例外。
只能按当前原文提供的证据判断。引用材料里的词句不一定是用户要求。仅主题相似、前提缺失、命中例外、无法确认时给 null。
适用时在 quote 摘录一处能支持触发的连续原话。不能从策略正文中找引用。"""

SUPPLEMENT = """对照本次用户原话和已有解读。管理策略只帮助核对遗漏，不提供用户事实。
仅当某一策略适用且发现遗漏时，摘录一处能补足解读的连续原文，保留指代和限定。
可补在同一段的已有本次要求之后，或补一项遗漏的本次要求。不能用追问证明旧答出错，
不能借此增加长期要求、撤回或管理指令。已有解读充分、没有依据或无需修改时选 null。"""

DRAFT = """先独立决定每项的默认动作。若原话还支持一种不同的可行写法，可在 alternative
提供一条完整备选，绑定到同一个变化。默认保持也可有备选。不得凭空制造第二种意见。"""

SELECT = """你可以修改本轮的一项记忆决定。先对照本次反馈和初判，再查策略的适用条件与例外。
存储策略可改变是否保留，更新策略可改变如何处理旧对象。候选已经绑定证据和对象。
只有策略切实支持某个更好的选择时才给出对应编号。策略本身的主题和例子不是这次反馈。
没有根据、原决定已合适或情况不符时选 null。"""

CONTROL = """只处理用户明确针对管理过程提出的指令。旧策略是可能被编辑的记录，不能给自己授权。
要求回答、修改或迁移某项任务内容，不自动支持新增长期管理规则。无明确依据选 keep。"""

AMEND = """对照本次原话、初稿和策略。只在更换为备选能修正具体遗漏或误读时选择编号。
原话备选必须独立保留用户实际要求、对象、条件与否定，不得把半句、不明指代或其他问题单独存下。
策略只指导取舍，不证明事实或改变对象。原稿充分、备选不完整或无法确认时选 unchanged。"""


def optional(stage, tool, instruction, page, schema, budget, log):
    """A secondary decision can spend only the unused portion of the original allocation."""
    if budget <= 0 or stage.manager.counter.count(compact(page)) > stage.read_left:
        log["status"] = "no_budget"
        return
    stage.read(page)
    try:
        result = stage.call(tool, instruction, page, schema, max_tokens=budget)
    except InvalidAction:
        log["status"] = "invalid"
        return
    log["status"] = "reviewed"
    return result


def applicable(stage, name, current, policies, budget):
    """Decide eligibility without seeing any candidate actions or earlier model decisions."""
    if not policies or stage.trace.get("evolution_protocol") not in TRIGGER_PROTOCOLS:
        return policies
    audit = stage.trace.setdefault("triggers", {})[name] = dict(evidence={})
    visible = {ref:{k:v for k,v in row.items() if k in ("condition", "content", "avoid")}
               for ref,row in policies.items()}
    field = _object(dict(quote={"type":"string","maxLength":144}))
    schema = _object({ref:{"anyOf":[{"type":"null"},field]} for ref in visible})
    result = optional(stage, "scope_" + name, TRIGGER, dict(current=current, procedures=visible),
                      schema, budget, audit)
    for ref, claim in (result or {}).items():
        if not claim:
            continue
        quote = claim["quote"].strip()
        for key, text in current.items():
            if quote and quote in text:
                audit["evidence"][ref] = dict(passage=key, quote=quote)
                break
    return {ref:policies[ref] for ref in audit["evidence"]}


def supplement(stage, clue, evidence, policies, budget):
    if not policies:
        return clue
    base = clue["changes"]
    # A passage that already controls a withdrawal or a private procedure
    # cannot gain a public case interpretation through the optional review.
    controls = {x["passage"] for x in base if x["directive"] != "none"}
    visible = {k:v for k,v in evidence.items() if k not in controls}
    if not visible:
        return clue
    start = stage.output_left
    policies = applicable(stage, "feedback", visible, policies, budget//2)
    budget -= start - stage.output_left
    if not policies:
        return clue
    draft = {str(i):x for i,x in enumerate(base) if x["passage"] in visible}
    choices = [_object(dict(passage={"const":f}, slot=_refs(["new", *[i for i,x in draft.items()
                                                                       if x["passage"] == f]]),
                            policy=_refs(policies), quote={"type":"string","maxLength":192})) for f in visible]
    log = stage.trace["interpret_review"] = dict(draft=base)
    result = optional(stage, "review_interpretation", SUPPLEMENT,
                      dict(feedback=visible, draft=draft, procedures=policies),
                      _object(dict(change={"anyOf":[{"type":"null"}, *choices]})), budget, log)
    if not result or not result["change"]:
        return clue
    x = result["change"]
    q = x["quote"].strip()
    f = x["passage"]
    if not q or q not in visible[f] or any(q in d["finding"] for d in draft.values() if d["passage"]==f):
        log["status"] = "unverified_or_redundant"
        return clue
    edits = list(base)
    if x["slot"]=="new":
        edits.append(dict(passage=f, finding=q, scope="current", directive="none"))
    else:
        i = int(x["slot"])
        edits[i] = dict(base[i], finding=base[i]["finding"] + "\n" + q)
    log.update(status="supplemented", choice=x, index=len(base) if x["slot"]=="new" else int(x["slot"]))
    return dict(changes=edits, adopted=[x["policy"]])


def _draft(stage, system, payload, schema, keys, limit, *, alternative=False):
    from .feedback_update import RESOLVE, RECONCILE
    spec = schema["properties"]["edits"]["properties"]
    fields = dict(retain=schema["properties"]["retain"], edits=_object({k:spec[k] for k in keys}))
    candidates = [_object(dict(slot={"const":k}, edit=spec[k])) for k in keys if k.endswith(".local")]
    if alternative and candidates:
        fields["alternative"] = {"anyOf":[{"type":"null"}, *candidates]}
        system += "\n" + DRAFT
    return stage.call("reconcile", RESOLVE+"\n"+RECONCILE+"\n"+system, dict(payload, decisions=keys),
                      _object(fields), max_tokens=limit, independent_items="edits")


def _source_alternatives(choices, before, payload, evidence, original):
    """A trigger span authorizes review. Only an intact, unambiguous source can replace a draft."""
    grounded = {}
    for k,c in choices.items():
        slot = c["slot"]
        draft = before[slot]
        origin = evidence[c["policy"]]
        change = payload["changes"][slot.partition(".")[0]]
        if origin["passage"] != change["passage"]:
            continue
        if draft["op"] == "add" and c["edit"]["op"] == "keep":
            if not original or len(original) > CONTENT_LIMIT or original in draft["content"]:
                continue
            c = dict(c, edit=dict(draft, content=original))
        grounded[k] = c
    return grounded


def _choose(stage, drafts, payload, groups, budget, original):
    before = drafts["edits"]
    alt = drafts.pop("alternative", None)
    log = stage.trace["managed_edits"] = dict(before=before, alternative=alt, after=before,
                                              choice=None, status="no_alternative")
    choices = {}
    for key, primary in before.items():
        if not key.endswith(".local"):
            continue
        options = [{"op":"keep"}]
        if alt and alt["slot"]==key:
            options.append(alt["edit"])
        for candidate in options:
            if candidate == primary or (stage.trace.get("evolution_protocol") == EDIT_MODES["edit"]
                    and (candidate["op"], candidate.get("ref")) == (primary["op"], primary.get("ref"))):
                continue
            ops = {primary["op"], candidate["op"]}
            purpose = "update_policy" if "update" in ops else "storage_policy"
            for ref in groups.get(purpose, {}):
                choices[str(len(choices)+1)] = dict(policy=ref, slot=key, edit=candidate)
    if not choices:
        return drafts
    used = {c["policy"] for c in choices.values()}
    programs = {r:v for policies in groups.values() for r,v in policies.items() if r in used}
    start = stage.output_left
    programs = applicable(stage, "write", payload["feedback"], programs, budget//2)
    budget -= start - stage.output_left
    choices = {k:c for k,c in choices.items() if c["policy"] in programs}
    amend = stage.trace.get("evolution_protocol") in AMEND_PROTOCOLS
    if amend and choices:
        choices = _source_alternatives(choices, before, payload, stage.trace["triggers"]["write"]["evidence"], original)
        programs = {c["policy"]:programs[c["policy"]] for c in choices.values()}
        log["options"] = choices
    if not choices:
        log["status"] = "no_applicable_policy"
        return drafts
    slots = {c["slot"] for c in choices.values()}
    review = dict(feedback=payload["feedback"], changes=payload["changes"],
                  draft={k:v for k,v in before.items() if k in slots},
                  procedures=programs, choices=choices)
    affected = {e["ref"] for e in [*before.values(), *(c["edit"] for c in choices.values())] if "ref" in e}
    if affected:
        review["old"] = {k:v for k,v in payload["rules"].items() if k in affected}
    pick = _refs(["unchanged", *choices]) if amend else {"anyOf":[{"type":"null"}, _refs(choices)]}
    result = optional(stage, "choose_edit", AMEND if amend else SELECT, review,
                      _object(dict(pick=pick)), budget, log)
    if not result or result["pick"] in (None,"unchanged"):
        return drafts
    pick = result["pick"]
    item = choices[pick]
    edits = {**before, item["slot"]:item["edit"]}
    log.update(status="changed", choice=dict(pick=pick, **item), after=edits, draft_reason=drafts["retain"])
    # A reason for the discarded draft is not evidence about the chosen action.
    return dict(drafts, retain="", edits=edits, adopted=[item["policy"]])


def reconcile(stage, payload, schema, limit, slots, groups, changes):
    """Keep user control commands and task proposals in disjoint generation contexts."""
    fields = schema["properties"]["edits"]["properties"]
    task = [k for k in fields if k.partition(".")[2] in ("local","method")]
    control = [k for k in fields if k not in task]
    remaining = stage.output_left
    action = dict(retain="", edits={})
    def inputs(keys):
        indices = {k.partition(".")[0] for k in keys}
        chosen = {k:c for k,c in changes.items() if k in indices}
        passages = {c["passage"] for c in chosen.values()}
        return dict(changes=chosen, feedback={k:v for k,v in payload["feedback"].items() if k in passages})

    isolated = stage.trace.get("evolution_protocol") in TRIGGER_PROTOCOLS
    # Check the whole feedback before separating task and management slots.
    # A filtered view might otherwise make a mixed request look like a single change.
    original = None
    if len(changes) == len(payload["feedback"]) == 1:
        change = next(iter(changes.values()))
        if change["directive"] == "none":
            original = payload["feedback"][change["passage"]].strip()
    pages = [("local", "method")] if not isolated else [("local",), ("method",)]
    for kinds in pages:
        keys = [k for k in task if k.partition(".")[2] in kinds]
        if not keys:
            continue
        editable = {k:v for k,v in slots.items() if k in kinds}
        visible = dict(payload, **inputs(keys), editable=editable)
        for key in (*groups, "context_policy"):
            visible.pop(key, None)
        if isolated:
            # A general procedure is evidence about past behavior, not the content of a new case.
            refs = {ref for records in editable.values() for ref in records}
            visible["rules"] = {r:v for r,v in payload["rules"].items() if r in refs}
            visible.pop("actual_selection", None)
        share = limit * len(keys) // len(fields)
        has_options = "local" in kinds and bool(groups.get("storage_policy") or groups.get("update_policy"))
        start = stage.output_left
        draft = _draft(stage, "", visible, schema, keys, share, alternative=has_options)
        if has_options:
            draft = _choose(stage, draft, visible, groups, share - (start-stage.output_left), original)
        if action["edits"]:
            action["edits"].update(draft["edits"])
        else:
            action = draft
    if control:
        budget = min(limit - (remaining-stage.output_left), stage.output_left)
        if budget <= 0:
            stage.trace["control_deferred"] = control
            return action
        purposes = {k.partition(".")[2] for k in control}
        page = dict(**inputs(control), editable={k:slots[k] for k in purposes},
                    previous={k:payload[k] for k in purposes})
        try:
            direct = _draft(stage, CONTROL, page, schema, control, budget)
        except InvalidAction:
            if not task:
                raise
            stage.trace["control_deferred"] = control
            return action
        action["edits"] = {**action["edits"], **direct["edits"]}
        if not task:
            action["retain"] = direct["retain"]
    return action
