"""Recover individual context decisions, including evidence missed by a bounded receipt."""
import json

from .induction import protected
from .feedback_policy_edit import AMEND_PROTOCOLS, EDIT_MODES, has_selection


def _card(manager, ref, action, adopted, *texts, **details):
    # Keep exact substrings even when a token boundary splits a Unicode character.
    trace = []
    for text in texts:
        offsets = manager.counter.tokenizer.encode(text, add_special_tokens=False).offsets
        if len(offsets) > 128:
            text = text[:offsets[127][1]]
            details["preview"] = True
        trace.append(text)
    return dict(mode="context", ref=ref, action=action, adopted=adopted, trace=trace, **details)


def selection_witness(options, pointers, *, symmetric=False):
    """Recover an actual passage decision before considering catalogue guesses.

    Pointers already follow this feedback's similarity ranking. A contrast
    supplies context for review, never an additional citation or a vote.
    """
    ordered = [options[r] for r in pointers if r in options]
    if symmetric:
        passages = [c for c in ordered if c.get("disposition")]
        if not passages:
            return next(iter(ordered), None)
        primary = passages[0]
        other = next((c for c in passages if c["disposition"] != primary["disposition"]), None)
        if not other:
            return primary
        return dict(primary, contrast=dict(ref=other["ref"], disposition=other["disposition"],
                                           text=other["trace"][0]))
    primary = next((c for c in ordered if c.get("disposition") == "omitted"), None)
    if primary is None:
        return next(iter(ordered), None)
    other = next((c for c in ordered if c.get("disposition") == "kept"), None)
    if other is None:
        return primary
    return dict(primary, kept_preview=dict(ref=other["ref"], text=other["trace"][0]))


def method_witness(manager, case, prepare):
    """An actual use can reopen its version. It carries no vote about the outcome."""
    if not prepare or not prepare.get("method_uses") or prepare.get("selection_error"):
        return
    cards = {c["ref"]: c for c in context_options(manager, case, prepare, task_review=True)}
    delivered = {x.get("ref") for x in prepare.get("delivered_items", ())}
    for use in prepare["method_uses"]:
        ref = use["ref"]
        if (ref not in cards or ref not in prepare.get("selection_methods", ())
                or ref not in prepare.get("read_versions", ())
                or manager.store.resolve(ref)["binding"]["scope"] != "logical"):
            continue
        if use["delivered"]:
            if ref in delivered and ref in prepare.get("delivered_versions", ()):
                return dict(ref=ref, delivered=True)
        elif prepare.get("evolution_protocol") in AMEND_PROTOCOLS and use["grounds"]:
            spans = [dict(ref=r, disposition=cards[r]["disposition"], text=cards[r]["trace"][0])
                     for r in use["grounds"] if cards.get(r, {}).get("guided_by") == ref]
            if len(spans) == len(use["grounds"]):
                return dict(ref=ref, delivered=False, changes=spans)


def context_options(manager, case, prepare, later_refs=(), *, task_review=False):
    """Yield one observed action at a time. Only the caller's metered page reaches the model."""
    store = manager.store
    editing = getattr(manager, "feedback_review", None) in EDIT_MODES
    if not task_review and not manager.visible_policy_targets.intersection({"context_policy", "memory_policy"}):
        return
    if (not case.get("prepare_ref")
            or not store.case_visible(case) or prepare.get("status") != "accepted"):
        return
    before = int(case["prepare_ref"][1:])
    origin = store.db.execute("""
        SELECT s.keys, l.item FROM events p JOIN request_scope s ON s.request=p.request
        LEFT JOIN learning_cases l ON l.feedback=?
        WHERE p.id=? AND p.kind='prepare' AND p.role='manager'
    """, (int(case["feedback_ref"][1:]), before)).fetchone()
    if not origin:
        return
    scope = json.loads(origin[0])
    item = scope.pop("task_object", None) or origin[1]
    if scope != protected(manager):
        return
    bindings = [dict(scope="logical", keys=scope)]
    if item:
        bindings.append(dict(scope="case", keys=dict(scope, task_object=item)))

    def adopted(refs):
        loaded = set(prepare.get("policy_loaded", ())) & set(prepare.get("policy_adopted", ()))
        return [p for p in refs if p in loaded
                and store.visible_ref(p, memory_target="context_policy", public_only=True)
                and store.resolve(p).get("binding") == bindings[0]]

    def task(ref):
        if not store.visible_ref(ref, memory_target="task", public_only=True):
            return
        if not store.db.execute("SELECT 1 FROM feedback_writers WHERE ref=? AND decision<?",
                                (ref, before)).fetchone():
            return
        record = store.resolve(ref)
        if record.get("binding") not in bindings or not record["sources"]:
            return
        for source in record["sources"] + record.get("avoid_sources", []):
            linked = store.feedback_case(source)
            if (not linked or not store.case_visible(linked) or store.obsolete_support(source)
                    or not store.visible_ref(source, public_only=True)):
                return
        return record

    route = prepare.get("memory_route", {})
    targeted = prepare.get("evolution_protocol") in AMEND_PROTOCOLS
    edits = prepare.get("context_edits", {})

    def participants(ref, fallback):
        if not targeted:
            return fallback
        # A change to a single decision is not evidence about the rest of the page.
        choice = edits.get("select", {})
        routing = edits.get("route", {})
        linked = []
        if choice.get("status") == "applied" and (choice.get("target") == ref or ref in choice.get("targets", ())):
            linked.append(choice["policy"])
        if routing.get("status") == "delivered" and routing.get("reselected") == ref:
            linked.append(routing["policy"])
        if (routing.get("status") == "applied" and routing["before"].get(ref) == "skip"
                and routing["after"].get(ref) == "open"):
            linked.append(routing["policy"])
        return adopted(linked)
    shown = set(prepare.get("route_catalog", ()))
    # A directory decision concerns conditions and exclusions alone. It is
    # observable even when another entry was opened. Never quote an unseen body.
    choices = prepare.get("orientation", {}).get("verdict", {})
    for ref, vote in choices.items():
        if ref not in shown or vote not in ("skip", "hit"):
            continue
        if record := task(ref):
            condition = [record["condition"]]
            if record.get("avoid"):
                condition.append(record["avoid"])
            action = "目录命中例外，未展开正文" if vote == "hit" else "目录跳过，未展开正文"
            if editing:
                action = ("答前判断旧记忆命中例外，未读记忆内容" if vote == "hit"
                          else "答前跳过该记忆，仅看过其适用条件和已有例外")
            yield _card(manager, ref, action, participants(ref, adopted(route.get("adopted", ()))),
                        *condition, preview=True)
    if route.get("status") == "decided" and route["choice"] == "skip":
        # The later Update search can suggest an alternative. Never treat it as a Prepare read.
        for ref in dict.fromkeys(later_refs):
            if ref in shown:
                continue
            if record := task(ref):
                yield _card(manager, ref, "答前跳过查库，事后才检到旧经验（条件、内容），未使用",
                            adopted(route.get("adopted", ())), record["condition"], record["content"],
                            retrospective=True, **({"avoid": record["avoid"]} if record.get("avoid") else {}))

    if prepare.get("selection_error") or not has_selection(prepare):
        return
    policies = adopted(prepare["selection"].get("adopted", ()))
    blocked = {r["ref"] for r in prepare.get("delivery_review", ()) if "ref" in r}
    delivered = {r["ref"] for r in prepare.get("delivered_items", ()) if "ref" in r}
    omitted = set(prepare.get("omitted_history", ())) | set(prepare.get("omitted_material", ()))
    passages = set(prepare.get("current_passages", {}).values())
    material = set(prepare.get("material_passages", {}).values())
    task_goal = getattr(manager, "feedback_review", None) in ("task_goal", "task_evidence", "v10")
    methods = {span:u["ref"] for u in prepare.get("method_uses", ())
               if not u["delivered"] for span in u["grounds"]}
    for ref in dict.fromkeys(prepare.get("read_refs", ())):
        if ref in blocked or not store.visible_ref(ref, public_only=True):
            continue
        row = store.resolve(ref)
        if row["kind"] == "corpus" and getattr(manager, "static_material", True):
            source = "参考原文"
        elif (row["kind"] == "request" and ref in passages
              and ref.partition(":")[0] in case["input_refs"] and ref in delivered | omitted):
            source = "本轮原文" if ref in material else "前序对话"
        else:
            continue
        selection = "保留" if ref in delivered else "省略"
        if editing:
            selection = "答前放入作答输入的" if ref in delivered else "答前从作答输入中省略的"
        extras = {}
        if task_goal:
            extras["disposition"] = "kept" if ref in delivered else "omitted"
            if ref in methods and task(methods[ref]):
                extras["guided_by"] = methods[ref]
        yield _card(manager, ref, f"{selection}{source}（{row['role']}）", participants(ref, policies),
                    row["text"], **extras)

    guides = set(prepare.get("selection", {}).get("adopted", ()))
    guides.update(prepare.get("selection_methods", ()))
    application = prepare.get("utility", {})
    for ref in prepare.get("read_versions", ()):
        outcome = application.get("outcomes", {}).get(ref)
        if outcome and outcome not in ("use", "omit", "redundant", "no_support"):
            # An unexecuted review cannot teach a future selection policy.
            continue
        if ref in blocked or not (record := task(ref)):
            continue
        if ref in delivered and ref in prepare.get("method_projections", {}):
            # Retain both sides for comparison, but only the actual question can
            # supply a quotation about what the actor received.
            full_card = outcome and "gap" not in application
            label = "保留适用条件与例外，trace 为实际交付的核对问题" if full_card else "压缩旧经验，trace 为实际交付的核对问题"
            card = _card(manager, ref, label, policies,
                         record["condition"], record["content"], prepare["method_projections"][ref],
                         **({"avoid": record["avoid"]} if record.get("avoid") else {}))
            condition, content, question = card["trace"]
            card["original_method"] = dict(condition=condition, content=content)
            card["trace"] = [question]
            yield card
            continue
        use = "交付" if ref in delivered else "声明用于选材" if ref in guides else "读后未选"
        if editing:
            use = ("答前已交付" if ref in delivered else "答前用于选材的" if ref in guides
                   else "答前已读但未交给作答模型的")
        if outcome == "no_support":
            use = "复核依据不足，未交付"
        elif outcome == "redundant":
            use = "核对问题重复，未交付"
        elif ref in application.get("proposed_checks", {}):
            use = "复核后省略核对问题，未交付"
        yield _card(manager, ref, use + "旧经验（条件、内容）", participants(ref, policies),
                    record["condition"], record["content"],
                    **({"avoid": record["avoid"]} if record.get("avoid") else {}))
