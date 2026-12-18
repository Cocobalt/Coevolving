"""Protect reference access. One fixed selection operation, including when no method exists."""
import json

from .base_prepare import _pack
from .feedback_records import binding, ids, records, uses
from .policy import _object
from .storage import InvalidAction, compact, spans

SELECT = """You are a context editor. Read the current task and the optional memories.
Select only memories whose conditions apply and which materially help with this specific task.
The user is asking for the CURRENT TASK. Memories are background, never new tasks.
Return empty lists if no memory is useful. Never select a memory just because it is available.
Put selected IDs in refs. In adopted list private policies actually followed."""


def references(stage, request, query):
    """Mirror the Vanilla packed page and rendering exactly before adding anything optional."""
    m, tr = stage.manager, stage.trace
    tr["candidate_references"] = []
    if not getattr(m, "static_material", True) or not stage.tools_left or not stage.read_left:
        return [], []
    if not m.store.db.execute("SELECT 1 FROM reference_fts LIMIT 1").fetchone():
        return [], []
    hits = m.store.search_references(query, exclude_events=[x["ref"] for x in request])
    tr["candidate_references"] = [x["ref"] for x in hits]
    stage.charge("search", target="reference", returned_refs=tr["candidate_references"])
    cards, seen, _ = _pack(stage, hits, stage.read_left)
    tr["read_refs"] = sorted(seen)
    chosen = []
    for card in cards:
        if m.actor_counter.count(compact(chosen+[card])) <= m.limits.view:
            chosen.append(card)
    while chosen and m.validate_delivery:
        try:
            m.validate_delivery(compact(chosen))
            break
        except InvalidAction:
            chosen.pop()
    return chosen, [dict(ref=x["ref"]) for card in chosen for x in card["excerpts"]]


def history(stage):
    m, tr = stage.manager, stage.trace
    page = {}
    if not stage.tools_left or stage.read_left < 32:
        return page
    # Only local observations tied to this object can be sent verbatim. Other cases
    # stay available to Update as evidence for induction, never as global instructions.
    item = binding(stage,"case")["keys"]["task_object"]
    keys = binding(stage,"logical")["keys"]
    rows = m.store.db.execute("""SELECT feedback FROM learning_cases
        WHERE boundary=? AND item=? AND proofs<>'[]'
        AND feedback NOT IN (SELECT feedback FROM task_control_events)
        AND NOT EXISTS (SELECT 1 FROM memories m, json_each(m.sources) s
                        WHERE m.target!='task' AND (s.value='e'||feedback OR s.value LIKE 'e'||feedback||':%'))
        ORDER BY feedback DESC LIMIT 10""", (compact(dict(sorted(keys.items()))),item))
    cases = [case for fid, in rows if (case:=m.store.feedback_case(f"e{fid}")) and m.store.case_visible(case)]
    tr["candidate_cases"] = [h["case_ref"] for h in cases]
    stage.charge("search", target="interaction", returned_refs=tr["candidate_cases"])
    for h in cases:
        ref = h["feedback_ref"]
        if m.store.obsolete_support(ref) or m.store.withdrawn(ref):
            continue
        text = json.loads(m.store.resolve(ref)["text"])["text"]
        if not text.strip():
            continue
        questions = [m.store.resolve(r)["text"] for r in h["input_refs"] if m.store.resolve(r)["role"]=="user"]
        if not questions:
            continue
        # Only the original feedback is deliverable. Its linked turns disambiguate the critique.
        card = dict(request_preview=m.counter.clip(questions[-1], 128),
                    answer_preview=m.counter.clip(m.store.resolve(h["answer_ref"])["text"], 128),
                    feedback=text)
        if m.counter.count(compact({**page,ref:card})) > stage.read_left:
            continue
        page[ref] = card
        tr["read_cases"].append(h["case_ref"])
        tr["read_refs"].append(ref)
    if page:
        stage.read(page)
    return page


def numbered(stage, request):
    """Stable aliases point into protected input. No absolute event numbers enter the request."""
    current, messages = {}, []
    for x in request:
        text = x["text"]
        if x["role"] in ("user", "tool") and len(text)>384:
            passages = {}
            for start,end in spans(text,stage.manager.counter,384,0):
                key = "Q"+str(len(current)+1)
                current[key] = f'{x["ref"]}:{start}-{end}'
                passages[key] = text[start:end]
            messages.append(dict(role=x["role"],passages=passages))
        else:
            messages.append(dict(role=x["role"],content=text))
    if len(current)>1 and stage.manager.counter.count(compact(current))<=stage.read_left:
        stage.read(current)
        return messages,current
    return [dict(role=x["role"],content=x["text"]) for x in request],{}


def select(stage, request):
    m, tr = stage.manager, stage.trace
    query = m.counter.clip(next(x["text"] for x in reversed(request) if x["role"]=="user"), 384)
    cards, view = references(stage, request, query)
    rendered = compact(cards) if cards else ""
    tr.update(method_uses=[], selection_methods=[], applied_methods=[], selection_ids={})
    policies = records(stage, "context_policy", query, stage.read_left//6)
    tasks = records(stage, "task", query, stage.read_left//2)
    protected, current = numbered(stage, request)
    cases = history(stage)
    choices = {r:r for r in (*tasks, *cases)}
    methods = {r for r in tasks if m.store.resolve(r)["binding"]["scope"]=="logical"}
    tr.update(selection_ids=choices,current_passages=current)
    action = dict(refs=[], adopted=[])
    if choices and stage.output_left:
        # The request carries no global event ID. The action never changes when a method arrives.
        # References have already been committed verbatim. The only decision here
        # concerns optional memory, so do not present a second copy of the archive.
        payload = compact(dict(policies=policies,rules=tasks,cases=cases))+"\nCURRENT TASK\n"+compact(protected)
        try:
            action = stage.call("select", SELECT, payload, _object(dict(
                refs=ids(choices | current), adopted=ids(methods | policies.keys()))))
        except InvalidAction as exc:
            tr["selection_error"] = str(exc)
    selected, focus = [], []
    guides = methods.intersection(action["adopted"])
    for label in dict.fromkeys(action["refs"]):
        ref = current.get(label,label)
        if label in current:
            card = dict(kind="current_input", text=m.store.resolve(ref)["text"])
        elif ref in tasks:
            card = dict(kind="conditional", **tasks[ref])
        else:
            card = dict(kind="past_user_feedback", text=cases[ref]["feedback"])
        if card in selected:
            continue
        candidate = compact(cards+selected+[card])
        try:
            if m.actor_counter.count(candidate)>m.limits.view:
                raise InvalidAction("Supplement exceeds remaining space")
            if m.validate_delivery:
                m.validate_delivery(candidate)
        except InvalidAction as exc:
            tr["delivery_review"].append(dict(ref=ref, omitted_for=[str(exc)]))
            continue
        rendered = candidate
        selected.append(card)
        if label in current:
            focus.append(ref)
            view.append(dict(ref=ref,current_input=True))
        else:
            view.append(dict(ref=ref))
    versions = [x["ref"] for x in view if x["ref"] in tasks]
    sent = methods.intersection(versions)
    tr["selection_methods"] = sorted(sent | (guides if focus else set()))
    tr["method_uses"] = [dict(ref=ref,delivered=ref in sent,grounds=focus if ref in guides else [])
                         for ref in tr["selection_methods"]]
    indirect = {r for x in view if x["ref"] in cases for r in m.store.tasks_for_feedback(x["ref"]) if r in tasks}
    readable = set(tr["read_refs"]) | set(tasks) | set(focus)
    adopted = uses(stage, action["adopted"])
    tr.update(status="accepted", selection=action, selected=view, delivered_items=view,
              delivered_versions=versions, applied_methods=sorted(sent),
              indirect_versions=sorted(indirect.difference(versions)),
              **stage.cycle.outcome(action, adopted, view, readable))
    return view, rendered
