"""Accumulate sparse feedback by scope and compare independent cases in batches."""
import json
from functools import cache
from itertools import zip_longest

import numpy as np

from .feedback_records import WRITE_POLICIES, records, user_text
from .feedback_trace import attribution_options, use_witness, _prepare, _refine
from .feedback_fidelity import fidelity
from .feedback_context import method_witness, selection_witness
from .induction import _identity, protected
from .storage import compact


def _vector(row):
    return np.frombuffer(row["vector"], dtype=np.float32)


def _rankings(rows, fresh, keys):
    """A new observation opens a topic. Search all visible history, including this batch.

    Compare a task by its original request AND the operation elicited by feedback.
    A key is only used for ranking. In particular it cannot supply a missing proof.
    """
    vectors = np.stack([_vector(row) for row in rows])
    similarity = vectors[fresh] @ vectors.T
    if keys:
        other = np.stack([keys.get(r["proof"], v) for r, v in zip(rows, vectors)])
        similarity = np.minimum(similarity, other[fresh] @ other.T)
    for i, scores in zip(fresh, similarity):
        yield i, scores, np.argsort(-scores, kind="stable")


def _card(stage, row, case, route, purpose, actions, writers):
    m = stage.manager
    store, clip = m.store, m.counter.clip
    observed = None
    if purpose != "method" and "pointers" not in row.keys():
        observed = actions(case, row["proof"], None).get(purpose)
        if not observed or not observed["trace"] or observed["writer"] in writers:
            return
    inputs = [store.resolve(r) for r in case["input_refs"]]
    questions = [user_text(x) for x in inputs if x["role"] == "user"]
    if not questions:
        return
    task = purpose == "method"
    card = dict(case_ref=case["case_ref"], route=route,
                request_preview=clip(questions[0], 112 if task else 48),
                answer_preview=clip(store.resolve(case["answer_ref"])["text"], 128 if task else 48),
                feedback=store.resolve(row["proof"])["text"])
    if len(questions) > 1:
        card["followup_preview"] = clip(questions[-1], 64)
    if purpose == "method":
        system = [x["text"] for x in inputs if x["role"] == "system"]
        if system:
            card["system_preview"] = clip("\n".join(system), 64)
        card["cue"] = row["need"]
        return card
    if observed:
        card["observed"] = observed
        return card
    options = actions(case, row["proof"], row["pointers"])
    pointers = json.loads(row["pointers"])
    review = getattr(m, "feedback_review", None)
    if purpose == "context_policy" and review in ("task_goal", "task_evidence", "v10"):
        witness = selection_witness(options, pointers, symmetric=review in ("task_evidence", "v10"))
        if witness:
            return dict(card, observed=witness)
        return
    for ref in pointers:
        if ref not in options:
            continue
        observed = options[ref]
        if purpose in WRITE_POLICIES:
            observed = use_witness(m, observed, purpose)
            if not observed or observed["writer"] in writers:
                continue
        card["observed"] = observed
        return card


def _comparisons(stage, rows, batch, purpose="method", actions=None, keys=None):
    """Choose neighbours across batches; the model decides which cases support a shared action."""
    store = stage.manager.store

    @cache
    def visible(proof):
        if store.obsolete_support(proof) or store.withdrawn(proof):
            return
        case = store.feedback_case(proof)
        if case and store.case_visible(case):
            return case

    @cache
    def application(feedback):
        case = store.feedback_case(feedback)
        return method_witness(stage.manager, case, _prepare(store, feedback))

    review = purpose == "method" and getattr(stage.manager, "feedback_review", None) in ("task_evidence", "v10")
    fresh = [i for i, r in enumerate(rows) if r["feedback"] in batch and visible(r["proof"])]
    if not fresh:
        return
    fresh.sort(key=lambda i: (rows[i]["need"], rows[i]["item"]))
    candidates = []
    for anchor, scores, ranked in _rankings(rows, fresh, keys):
        items, materials, writers, hits = set(), set(), set(), []
        use = application(f"e{rows[anchor]['feedback']}") if review else None
        if use:
            # Compare this outcome to the *actual* rule's own support, even
            # when ordinary neighbours would exclude it. Reopen checks the rest.
            method = store.resolve(use["ref"])
            sources = set(method["sources"])
            limits = set(method.get("avoid_sources", ()))
            ranked = [i for group in (sources, limits) for i in ranked if rows[i]["proof"] in group]
        for i in (anchor, *ranked):
            row = rows[i]
            if row["item"] in items or row["material"] in materials:
                continue
            case = visible(row["proof"])
            if not case:
                continue
            route = "batch" if row["feedback"] in batch else "archive"
            card = _card(stage, row, case, route, purpose, actions, writers)
            if not card:
                if i == anchor:
                    break
                continue
            if use and i == anchor:
                card["application"] = use
            if purpose in WRITE_POLICIES:
                writers.add(card["observed"]["writer"])
            hits.append((card, row["proof"]))
            items.add(row["item"])
            materials.add(row["material"])
            if len(hits) == 2:
                affinity = scores[i]
            if len(hits) == 8:
                break
        if len(hits) >= 2:
            actual = any(not c.get("observed", {}).get("retrospective") for c, _ in hits[:2])
            candidates.append(((bool(use), actual), affinity, hits))
    # Concentrate the budget on one new topic per decision and time relation.
    # Unselected cases can be retrieved again by a later observation.
    if candidates:
        yield max(candidates, key=lambda c: c[:2])[2]


def grouped_cases(stage, observed, groups, trigger, need, preferred):
    """Record task operations, then share one old-state lookup with the attribution audit."""
    m, tr = stage.manager, stage.trace
    scope = protected(m)
    feedback = trigger["ref"]
    end = int(feedback[1:]) + 1
    size = m.limits.feedback_batch
    writable = stage.cycle.writable & ({"task"} | set(m.visible_policy_targets))
    purposes = [p for p in ("method", "context_policy", *WRITE_POLICIES)
                if ("task" if p == "method" else "memory_policy" if p in WRITE_POLICIES else p) in writable]
    if getattr(m, "feedback_review", None) == "v10":
        # Preserve text-supported task methods and writing procedures. Only
        # cross-object selection hypotheses use the anonymous comparison page.
        purposes = [p for p in purposes if p != "context_policy"]
    batch, linked = [], {}
    identity = _identity(m, observed)
    queries = list(m.store.index_operations(feedback, groups, scope, *identity)) if groups else []
    if queries:
        tr["case_indexed"] = "case:" + feedback
        scope_key = compact(dict(sorted(scope.items())))
        q = " FROM learning_cases WHERE boundary=? AND feedback<?"
        args = (scope_key, end)
        count = m.store.db.execute("SELECT count(*)" + q, args).fetchone()[0]
        tr["batch_pending"] = count % size
        if not tr["batch_pending"]:
            tr["batch_number"] = count // size - 1
            batch = [f for f, in m.store.db.execute("SELECT feedback" + q +
                     " ORDER BY feedback DESC LIMIT ?", (*args, size))]
            tr["batch_new"] = [f"e{f}" for f in reversed(batch)]
            if getattr(m, "feedback_review", None) in ("task_evidence", "v10"):
                for f in batch:
                    prep = _prepare(m.store, f"e{f}") or {}
                    linked.update(dict.fromkeys(prep.get("selection_methods", ())))
            for f in batch:
                for ref in m.store.tasks_for_feedback(f"e{f}"):
                    linked[ref] = None
    tasks = records(stage, "task", need, stage.read_left//4 if batch else stage.read_left,
                    [*preferred, *linked])
    if queries:
        options = attribution_options(m, m.store.feedback_case(feedback), tasks)
        proofs = list(dict.fromkeys(g["proof"] for g in groups.values()))
        queries.extend(m.store.index_skill_cases(feedback, proofs, scope, *identity, options))
        stage.used["index_tokens"] = sum(m.counter.count(need) for need in queries)
        stage.used["index_vectors"] = len(queries)
    if not batch or not stage.tools_left:
        return {}, {}, tasks
    pages, prior = comparison_pages(stage, scope, end, batch, purposes)
    return pages, prior, tasks


def comparison_pages(stage, scope, end, batch, purposes):
    m, tr = stage.manager, stage.trace
    operations = list(m.store.operation_rows(scope, end, "", ""))
    # The current answer has received feedback. Its own Refine has not happened yet.
    # Shift ONLY the fidelity window by one indexed event, including the last trigger.
    before = end - 1
    completed = [f for f, in m.store.db.execute("""
        SELECT feedback FROM learning_cases WHERE boundary=? AND feedback<?
        ORDER BY feedback DESC LIMIT ?""", (compact(dict(sorted(scope.items()))), before, len(batch)))]
    tr["fidelity_new"] = [f"e{f}" for f in reversed(completed)]
    historical = [r for r in operations if r["feedback"] < before]
    cache = {}

    def actions(case, proof, pointers):
        feedback = case["feedback_ref"]
        key = (feedback, proof if pointers is None else None)
        if key not in cache:
            if pointers is None:
                cache[key] = fidelity(m, case, proof, before=before)
            else:
                update = tr if feedback == stage.cycle.feedback else _refine(m.store, feedback)
                cache[key] = attribution_options(m, case, update.get("read_versions", []))
        return cache[key]

    def keys(name):
        return {r["proof"]: _vector(r) for r in m.store.skill_rows(scope, end, name)}

    def ranked_groups(purpose):
        if purpose == "method":
            yield from ((purpose, g) for g in _comparisons(stage, operations, set(batch), keys=keys("request")))
            return
        kind = "use" if purpose in WRITE_POLICIES else purpose
        rows = list(m.store.skill_rows(scope, end, kind))
        later = _comparisons(stage, rows, set(batch), purpose, actions)
        # Interpretation compares the actual reactions as well as their readings.
        # Storage uses the interpreted requirement; revision must have a visible
        # alternative or an explicit KEEP witness (checked by fidelity).
        reactions = keys("reaction") if purpose == "feedback_policy" else None
        same = (_comparisons(stage, historical, set(completed), purpose, actions, reactions)
                if purpose in WRITE_POLICIES else ())
        # Do not mistake checking a writer against its own source for user evaluation.
        for pair in zip_longest(later, same):
            for group in pair:
                if group:
                    yield purpose, group

    # Share the stage budget. Give each eligible operation a pair before
    # considering a second cluster from any one operation.
    # Rotate the first seat under a tight read budget. No purpose should always be last.
    hits, order = [], []
    for row in zip_longest(*(ranked_groups(p) for p in purposes)):
        choices = [h for h in row if h]
        offset = tr.get("batch_number", 0) % len(choices)
        indexes = list(range(len(hits),len(hits)+len(choices)))
        order.extend(indexes[offset:] + indexes[:offset])
        hits.extend(choices)
    stage.charge("search", target="induction", batch=tr["batch_new"],
                 returned_refs=list(dict.fromkeys(card["case_ref"] for _, group in hits for card, _ in group)))

    # Learn the task first. A comparison of only post-hoc alternatives can
    # generate hypotheses but should not displace a witnessed operation.
    order.sort(key=lambda j: (hits[j][0] != "method",
                              all(c.get("observed", {}).get("retrospective") for c, _ in hits[j][1][:2])))
    pages, prior, spans = {}, {}, {}
    budget = stage.read_left // 2
    # Reserve a task pair and let a third independent example clarify its
    # boundary before allocating the remaining budget to private diagnostics.
    depth = max((len(g) for _, g in hits), default=0)
    task = [j for j in order if hits[j][0] == "method"]
    rest = [j for j in order if j not in task]
    rounds = [(0, task), (2, task), (0, rest), (2, rest)]
    for start, indexes in [*rounds, *((i, order) for i in range(3, depth))]:
        for j in indexes:
            purpose, group = hits[j]
            name = f"B{j+1}"
            if start >= len(group) or start and name not in pages:
                continue
            entries = group[:2] if not start else [group[start]]
            cards = {f"E{len(spans)+i}": entry for i, entry in enumerate(entries, 1)}
            candidates = {**pages.get(name, {}).get("candidates", {}),
                          **{k: card for k, (card, _) in cards.items()}}
            proposal = {**pages, name: dict(purpose=purpose, candidates=candidates)}
            if m.counter.count(compact(proposal)) > budget:
                continue
            pages = proposal
            for alias, (card, proof) in cards.items():
                spans[alias] = card["case_ref"], proof
                prior.setdefault(name, {})[alias] = proof
    pages = {k:pages[k] for k in sorted(pages, key=lambda k:int(k[1:]))}
    if pages:
        stage.read(pages)
        tr["induction_read"] = list(dict.fromkeys(c for c, _ in spans.values()))
        tr["support_map"] = spans
        tr["batch_purposes"] = {g:page["purpose"] for g,page in pages.items()}
        tr["batch_modes"] = {g:next(iter(page["candidates"].values()))["observed"]["mode"]
                             for g,page in pages.items() if page["purpose"] != "method"}
        tr["evidence_actions"] = {
            e:{key:c["observed"][key] for key in ("mode","ref","writer","task","retrospective","disposition","guided_by")
               if key in c["observed"]}
            for page in pages.values() if page["purpose"] != "method" for e,c in page["candidates"].items()}
        tr["batch_cues"] = {e:c["cue"] for page in pages.values() if page["purpose"] == "method"
                            for e,c in page["candidates"].items()}
    tr["unpacked_purposes"] = [p for j,(p,_) in enumerate(hits,1) if f"B{j}" not in pages]
    return pages, prior
