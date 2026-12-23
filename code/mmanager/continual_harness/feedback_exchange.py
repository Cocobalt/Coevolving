"""Trade a visible passage for an omitted one without growing the actor prompt."""


def exchange(stage, action, current, ranges, sources, extras, initial):
    from .feedback_prepare import _deliver
    from .runtime import render_actor_messages

    edit = action["exchange"]
    drop, restore = edit["drop"], edit["restore"]
    kept = action["refs"]
    labels = {**current, **{k: row["ref"] for k, row in sources.items()}}
    plan, delivered = initial

    def reject(reason):
        edit.update(status=reason, applied=False)
        return initial

    if drop not in labels or restore not in labels or drop not in kept or restore in kept:
        return reject("invalid_pair")
    if drop in sources and labels[drop] not in delivered:
        return reject("not_delivered")
    if restore in sources and labels[restore] in delivered:
        return reject("already_delivered")

    # Keep the original packet order and never retry previously rejected cards.
    revised = [restore if k == drop else k for k in kept]
    omitted = [span for k, span in ranges.items() if k not in revised]
    packet = [(r, card) for r, card in extras if r in delivered]
    pos = delivered.index(labels[drop]) if drop in sources else len(packet)
    if drop in sources:
        packet.pop(pos)
    if restore in sources:
        packet.insert(pos, (labels[restore], dict(kind="source", excerpts=[sources[restore]])))

    reviews = stage.trace["delivery_review"]
    n = len(reviews)
    try:
        candidate, refs = _deliver(stage, omitted, packet, [])
    except ValueError:
        return reject("actor_window")
    finally:
        del reviews[n:]
    if refs != [ref for ref, _ in packet]:
        return reject("packet_changed")

    # Count the full rendered chat. Moving between history and a source card
    # can change role delimiters, the evidence wrapper, and omission markers.
    manager = stage.manager
    count = getattr(manager, "actor_prompt_tokens", None)
    if count is None:
        return reject("unmetered")
    request = [dict(role=m["role"], content=m["text"]) for m in stage.cycle.observed["request"]]
    before, after = (count(render_actor_messages(request, p, mode=manager.actor_rendering))
                     for p in (plan, candidate))
    edit.update(before_tokens=before, after_tokens=after)
    if before is None or after is None:
        return reject("unmetered")
    if after > before:
        return reject("token_increase")

    action["refs"] = revised
    edit.update(status="applied", applied=True, grounds=[labels[drop], labels[restore]])
    return candidate, refs
