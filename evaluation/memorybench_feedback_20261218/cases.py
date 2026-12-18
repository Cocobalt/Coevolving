"""Replay the original candidate IDs. Never query the final active bank for old decisions."""
from contextlib import closing
import json
from pathlib import Path
import sqlite3


def _excerpt(text, limit):
    # The traces save case IDs and exact support offsets, but not the old tokenized previews.
    return text if len(text) <= limit else text[:limit] + " [truncated]"


def _topic(db, topic):
    events = {f"e{r['id']}": r for r in db.execute("SELECT * FROM events ORDER BY id")}
    inputs = {}
    for answer, src in db.execute("SELECT answer,input FROM answer_inputs ORDER BY answer,position"):
        inputs.setdefault(f"e{answer}", []).append(events[f"e{src}"])
    records = {f"m{i}@{v}": dict(condition=c, content=t) for i,v,c,t in db.execute(
        "SELECT id,version,condition,content FROM memories WHERE target='task'")}

    active, history = {}, {}
    for event in events.values():
        if event["kind"] != "refine":
            continue
        trace = json.loads(event["body"])
        key = event["request"]
        fid, aid = trace["feedback_ref"], trace["answer_ref"]
        fb, answer = events[fid], events[aid]
        assert fb["kind"] == "feedback" and fb["reply_to"] == aid and answer["role"] == "assistant"
        assert answer["id"] < fb["id"] < event["id"] and key == fb["request"] == answer["request"]
        assert all(r["request"] == key and r["id"] < answer["id"] for r in inputs[aid])
        request = [r["body"] for r in inputs[aid] if r["role"] == "user"]
        assert len(request) == 1
        feedback = json.loads(fb["body"])["text"]

        cases, origins = {}, {}
        for case, source in trace.get("support_map", {}).values():
            old, offset = source.split(":")
            assert case == "case:" + old and case in trace["induction_read"]
            if old == fid:
                continue
            q, a = history[old]  # available only after an earlier decision in this topic
            lo, hi = map(int, offset.split("-"))
            body = events[old]["body"]
            quote = json.loads('"' + body[lo:hi] + '"')
            assert quote and quote in json.loads(body)["text"]
            tag = f"K{len(cases)+1}"
            cases[tag] = dict(request=_excerpt(q, 576), answer=_excerpt(a, 672), feedback=quote)
            origins[tag] = source
        assert len(cases) == max(0, len(trace.get("induction_read", [])) - 1)

        allowed = trace.get("allowed_targets", {"local": [], "method": []})
        rules = {r: records[r] for r in trace.get("read_versions", [])}
        assert set(rules) == set(allowed["local"] + allowed["method"])
        assert all(active[r.split("@")[0]] == r for r in rules)
        yield dict(id=key, topic=topic, request=request, answer=answer["body"], feedback=feedback,
                   cases=cases, rules=rules, allowed=allowed, old_kind=trace.get("kind"),
                   origins=origins, feedback_ref=fid)

        history[fid] = request[0], answer["body"]
        for edit in trace.get("edits", []):
            ref = edit["ref"]
            mid = ref.split("@")[0]
            if edit["op"] == "delete":
                del active[mid]
            else:
                active[mid] = ref


def rows(directory):
    """Yield full current user/answer/feedback, prior excerpts and contemporaneous rules.

    Keep id, topic, old_kind, origins and feedback_ref out of Manager prompts.
    """
    for topic in ("Legal", "Academic&Knowledge", "Open-Domain"):
        uri = (Path(directory).resolve() / f"{topic}.sqlite").as_uri() + "?mode=ro&immutable=1"
        with closing(sqlite3.connect(uri, uri=True)) as db:
            db.row_factory = sqlite3.Row
            yield from _topic(db, topic)
