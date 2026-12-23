"""Value of one assigned context edit relative to its independently rendered base.

All live writes belong to the runtime's existing service transactions. Historical
logs, test scores, generated interpretations and responses without a rating never
supply a numerical reward.
"""
from dataclasses import asdict
import json
import math
import random

from .induction import protected
from .storage import compact


def _state(db, group):
    rows = db.execute("""
        SELECT p.a,p.p,o.y,o.mismatch, tf.archived_at-ta.archived_at,o.feedback
        FROM probe p LEFT JOIN outcome o USING(decision)
        LEFT JOIN event_times ta ON ta.event=CAST(substr(o.answer,2) AS INTEGER)
        LEFT JOIN event_times tf ON tf.event=CAST(substr(o.feedback,2) AS INTEGER)
        WHERE p.grp=? ORDER BY p.seq""", (group,))
    arms = [dict(assigned=0, observed=0, likes=0, mismatches=0, undelivered=0,
                 delay=0., prefix=0) for _ in range(2)]
    missing = unrated = 0
    total = noise2 = 0.
    for a, p, y, mismatch, delay, feedback in rows:
        arm = arms[a]
        arm["assigned"] += 1
        arm["undelivered"] += mismatch is None
        arm["mismatches"] += mismatch or 0
        if y is None:
            missing += 1
            unrated += feedback is not None
        else:
            arm["observed"] += 1
            arm["likes"] += y
            arm["delay"] += delay
        # Pending outcomes block only this operation's chronological prefix.
        if not missing:
            arm["prefix"] += 1
            total += (a - p) * (y - 0.5) / (p * (1 - p))
            noise2 += 1 / (4 * p * (1 - p))
    for arm in arms:
        n, obs = arm["assigned"], arm["observed"]
        elapsed = arm.pop("delay")
        arm["missing"] = n - obs
        arm["response_rate"] = obs / n if n else None
        arm["mean_delay_seconds"] = elapsed / obs if obs else None
    n = sum(arm["prefix"] for arm in arms)
    # This noise scale is a simulation heuristic, not a confidence interval.
    direction = 0
    if not unrated and all(arm["prefix"] for arm in arms):
        direction = int(total > math.sqrt(noise2)) - int(total < -math.sqrt(noise2))
    return dict(assigned=sum(x["assigned"] for x in arms), missing=missing,
                pending=missing-unrated, unrated=unrated,
                mismatches=sum(x["mismatches"] for x in arms), base=arms[0], edit=arms[1],
                prefix=n, total=total, noise2=noise2, direction=direction,
                effect=total/n if n else None, scale=math.sqrt(noise2)/n if n else None)


def receipt(store, feedback):
    """Expose a linked outcome privately to the writer, without relabelling feedback."""
    row = store.db.execute("""SELECT p.decision,p.grp,p.version,p.a,p.p,o.y,o.mismatch,o.delivered
        FROM probe p JOIN outcome o USING(decision) WHERE o.feedback=?""", (feedback,)).fetchone()
    if row is None:
        return
    decision, group, version, a, p, y, mismatch, delivered = row
    state = _state(store.db, group)
    return dict(decision=decision, family=json.loads(group)["family"], version=version,
                a=a, p=p, rating=y, delivered=delivered, mismatch=bool(mismatch),
                complete_prefix=state["prefix"], estimate=state["effect"],
                scale=state["scale"], direction=state["direction"],
                review=bool(a and y == 0 and not mismatch and state["direction"] < 0))


def review_candidates(store):
    """Version-specific review leads, never a command to change a fact or its sources.

    A negative class estimate nominates only delivered edits for further review.
    The outcome does not determine the explanation or become a semantic counterexample.
    """
    db = store.db
    for group, in db.execute("SELECT DISTINCT grp FROM probe"):
        state = _state(db,group)
        if state["direction"] >= 0:
            continue
        for r in db.execute("""SELECT p.decision,p.version,o.answer,o.feedback
              FROM probe p JOIN outcome o USING(decision)
              WHERE p.grp=? AND p.a=1 AND o.mismatch=0 AND o.y=0 ORDER BY p.seq""",(group,)):
            yield dict(group=json.loads(group),decision=r[0],version=r[1],answer=r[2],feedback=r[3])


def summary(store):
    allocation = store.db.execute("SELECT value FROM meta WHERE key='credit_allocation'").fetchone()
    if allocation is None:
        return []
    mode, seed = json.loads(allocation[0])
    groups = []
    for g, in store.db.execute("SELECT DISTINCT grp FROM probe ORDER BY grp"):
        state = _state(store.db, g)
        base, edit = state["base"], state["edit"]
        if mode == "fixed" and base["assigned"] and edit["assigned"]:
            # Worst-case missing ratings only, not a sampling interval.
            low = edit["likes"] / edit["assigned"] - (base["likes"] + base["missing"]) / base["assigned"]
            high = (edit["likes"] + edit["missing"]) / edit["assigned"] - base["likes"] / base["assigned"]
            state["missing_bounds"] = [low, high]
        groups.append(dict(group=json.loads(g), mode=mode, seed=seed, **state))
    return groups


def assign(stage, family, version, base, edit):
    """Choose only between two final messages after the caller's evidence checks."""
    m, tr = stage.manager, stage.trace
    db = m.store.db
    mode = m.credit_mode
    audit = tr["credit"] = dict(family=family, version=version, mode=mode)
    if mode == "off" or base == edit or not family:
        audit["status"] = "disabled" if mode == "off" else "no_contrast"
        return False
    target = ("task" if version in tr.get("read_versions", ()) else
              "context_policy" if version in tr.get("policy_loaded", ()) else None)
    if (not target or (target == "context_policy" and target not in m.visible_policy_targets)
            or not m.store.visible_ref(version, memory_target=target, public_only=True)):
        audit["status"] = "not_read_or_inactive"
        return False
    bound = m.store.resolve(version).get("binding", {})
    if bound.get("scope") != "logical" or bound.get("keys") != protected(m):
        audit["status"] = "out_of_scope"
        return False
    # Each store already pins its model and stream identity. Include the
    # reserved answer budget and ACL, excluding the replaceable task object.
    ident = json.loads(db.execute("SELECT value FROM meta WHERE key='identity'").fetchone()[0])
    group = compact(dict(epoch=m.credit_epoch, family=family, protocol=tr["evolution_protocol"],
                         scope=dict(sorted(protected(m).items())), trusted=m.trusted_user_scope,
                         models={k:ident[k] for k in ("manager","actor","embedding","revision",
                                                      "manager_decode","actor_decode","model_revision") if k in ident},
                         limits=asdict(m.limits), answer_budget=m.credit_budget))
    if mode == "induction":
        # Nonrandomized control. Never enter a deterministic edit in the causal ledger.
        audit.update(status="uncontrolled", chosen_edit=True)
        return True
    prior = _state(db, group)
    audit.update({k:prior[k] for k in ("prefix", "effect", "scale", "direction")})
    direction = prior["direction"]
    if mode == "success":
        # Matched exploration range, using only the adoption arm's empirical like rate.
        treatment = prior["edit"]
        delta = 2*treatment["likes"]-treatment["observed"]
        direction = int(delta>0)-int(delta<0)
        audit.update(control="adoption_success",direction=direction)
    elif mode == "frozen" and m.credit_snapshot is not None:
        direction = m.credit_snapshot.get(group,0)
        audit.update(control="frozen_value",direction=direction)
    if mode == "frozen" or m.credit_request is None:
        audit.update(status="frozen", chosen_edit=direction > 0)
        return audit["chosen_edit"]
    if not db.in_transaction or not stage.cycle.prepare:
        raise ValueError("Only a live Prepare may randomize")
    protocol = compact([mode, m.credit_seed])
    db.execute("INSERT OR IGNORE INTO meta VALUES ('credit_allocation',?)", (protocol,))
    if db.execute("SELECT value FROM meta WHERE key='credit_allocation'").fetchone()[0] != protocol:
        raise ValueError("Use separate banks for different allocation modes and seeds")
    p = 0.5 + (0.25 * direction if mode in ("adaptive","success") else 0)
    # Freeze the offer and propensity before the independent draw. Prepare,
    # assignment and the inflight cursor commit together before Actor runs.
    key = m.credit_request
    seq = db.execute("""INSERT INTO probe(request,grp,version,base,edit,p)
                        VALUES(?,?,?,?,?,?)""", (key,group,version,compact(base),compact(edit),p)).lastrowid
    draw = random.Random(compact([m.credit_seed, group, key])).random()
    a = int(draw < p)
    db.execute("UPDATE probe SET a=? WHERE seq=?", (a,seq))
    audit.update(status="assigned", seq=seq, p=p, a=a)
    return bool(a)


def deliver(store, decision, context, answer):
    """Match the exact Actor envelope. Keep the original assignment on mismatch."""
    db = store.db
    row = db.execute("SELECT request,CASE a WHEN 1 THEN edit ELSE base END FROM probe WHERE decision=?",
                     (decision,)).fetchone()
    if row is None:
        return
    actual, reply = store.resolve(context), store.resolve(answer)
    if (actual["reply_to"] != decision or reply["reply_to"] != context
            or actual["request"] != row[0] or reply["request"] != row[0]
            or actual["kind"] != "delivered_context" or reply["kind"] != "answer"):
        raise ValueError("Unlinked Actor delivery")
    db.execute("INSERT INTO outcome(decision,answer,delivered,mismatch) VALUES(?,?,?,?)",
               (decision, answer, context, int(actual["text"] != row[1])))


def settle(store, feedback_ref):
    """Observe the first linked terminal outcome. Missing/ambiguous stays unknown."""
    fb = store.resolve(feedback_ref)
    if fb["role"] != "user" or fb["kind"] != "feedback":
        raise ValueError("Expected a real feedback event")
    row = store.db.execute("""SELECT p.request,o.feedback FROM outcome o JOIN probe p USING(decision)
                              WHERE o.answer=?""", (fb["reply_to"],)).fetchone()
    if row is None or row[1] == feedback_ref:
        return
    if row[0] != fb["request"] or row[1] is not None:
        raise ValueError("Conflicting feedback for a registered answer")
    ratings = {"like","dislike"}.intersection(json.loads(fb["text"])["actions"])
    y = int("like" in ratings) if len(ratings) == 1 else None
    store.db.execute("UPDATE outcome SET feedback=?, y=? WHERE answer=?",
                     (feedback_ref,y,fb["reply_to"]))
