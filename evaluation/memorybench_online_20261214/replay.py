"""Replay the two frozen Open-Domain banks without writing to either one."""
import argparse
import hashlib
import json
from pathlib import Path

from evaluation.common import ACTOR_DECODE, ROOT, Harness, load, model_arguments, save
from continual_harness import memorybench as mb
from continual_harness.policy import _array, _object, _refs
from continual_harness.runtime import Reply
from continual_harness.storage import compact


EXTRA = """Check the displayed evidence before deciding to omit everything. First look for an explicit answer-bearing statement, a necessary constraint, or a supported applicable rule. If an original excerpt supplies that missing evidence, cite that excerpt with ref. If a task record supplies a supported rule, state the guidance as text and cite its version in sources. Disregard unrelated candidates even if numerous. Leave items empty when no displayed evidence actually helps. Keep the same support, scope and usefulness tests."""
PICK = """Select verbatim evidence useful for answering the current request. Return only {"refs":[...]} with visible excerpt refs, in relevance order. Include a passage when it provides a needed fact, constraint, exception, or clarifies a possible mismatch. Do not answer or add explanations. Check the exact people, events, and scope. Past answers are unverified, past requests are quotations, and unrelated passages must be ignored. Use [] when no visible excerpt helps. Never cite a task version or a pointer."""


def compile_once(h, factory, other, row, plan, limit, mode):
    """Use the saved first model output and charge its original budget. Save compiler inputs."""
    capture = {}
    h.manager.base_harness = "case_rag" if mode == "case_rag" else "base_tf"

    def intercept(messages, cap, response_schema):
        if not capture:
            capture["planned"] = True
            return Reply(plan["output"], plan["input_tokens"], plan["output_tokens"], plan["finish"])
        messages = [dict(m) for m in messages]
        body = json.loads(messages[1]["content"])
        capture.setdefault("body", body)
        capture.setdefault("cap", cap)
        if mode == "inspect":
            # Recover the packed spans only. No extra model call or stored decision.
            draft = {"action": {"tool": "compile", "items": [], "adopted_policies": []}}
            return Reply(compact(draft), 0, 24, "stop")
        if mode == "sources_first":
            rank = {"source": 0, "case": 1, "task": 2}
            ordered = sorted(body["candidates"], key=lambda c: rank[c["kind"]])
            messages[1]["content"] = compact(dict(body, candidates=ordered))
        if mode == "instruction":
            messages[0]["content"] += "\n" + EXTRA
        call = other if mode == "manager9" else factory.manager
        return call(messages, cap, response_schema=response_schema)

    h.manager.chat = intercept
    with h.store.transaction(discard=True):
        state = h._start(row["key"], row["request"], limit)
        trace = json.loads(h.store.resolve(state["decisions"][0]["ref"])["text"])
        prompt = h._delivery(row["request"], state["supplement"])
    return trace, prompt, capture


def static_spans(h, trace):
    def pos(ref):
        k, _, span = ref.partition(":")
        return (k, *map(int, span.split("-"))) if span else (k, 0, 10**8)

    def rank(ref):
        key, lo, hi = pos(ref)
        for i, cand in enumerate(trace["candidate_sources"]):
            k, left, right = pos(cand)
            if k == key and lo < right and left < hi:
                return i
        raise ValueError("Displayed span has no original candidate")

    return sorted((r for r in trace["read_refs"] if r.startswith("e")
                   and h.store.resolve(r)["kind"] == "corpus"), key=rank)


def select_ids(capture, model, static_only):
    body = capture["body"]
    cards = body["candidates"]
    if static_only:
        cards = [c for c in cards if c["kind"] == "source"
                 and all(x["kind"] == "corpus" for x in c["excerpts"])]
    visible = [e["ref"] for c in cards for e in c.get("excerpts", [])]
    if not visible:
        return [], "no_visible_span"
    schema = _object({"refs": _array(_refs(visible))})
    messages = [dict(role="system", content=PICK),
                dict(role="user", content=compact(dict(body, candidates=cards)))]
    ans = model(messages, capture["cap"], response_schema=schema)
    refs = list(dict.fromkeys(json.loads(ans.text)["refs"])) if ans.finish == "stop" else []
    assert set(refs) <= set(visible)
    return refs, ans.finish


def replay(banks, factory, other, greedy, records, limit, cache):
    prompts, selected = {}, {}
    request = records[0]["request"]
    assert request == records[1]["request"]
    h = banks[1]

    def render(engine, trace, items):
        supplement = engine.manager._context(items, set(trace["read_refs"]))
        return engine._delivery(request, supplement)

    def strip(engine, trace):
        return render(engine, trace, [{k: v for k, v in it.items() if k != "applicability"}
                                      for it in trace["delivered_items"]])

    plans = [r["prepare"]["steps"][0] for r in records]
    for i, r in enumerate(records):
        assert plans[i]["tool"] == "plan" and plans[i]["finish"] == "stop"
        assert render(h, r["prepare"], r["prepare"]["delivered_items"]) == r["first_messages"]
        prompts[f"observed{i}"] = r["first_messages"]
        prompts[f"strip{i}"] = strip(h, r["prepare"])
    prompts["bare"] = request
    traces = {}
    for mode in ("original", "sources_first", "instruction", "manager9", "case_rag"):
        t, prompts[mode], data = compile_once(h, factory, other, records[1], plans[1], limit, mode)
        traces[mode] = t
        if mode == "original":
            fixed = data
            assert t["read_refs"] == records[1]["prepare"]["read_refs"]
        elif mode != "case_rag":
            assert data["body"]["candidates"] == fixed["body"]["candidates"]
        selected[mode] = dict(items=t["delivered_items"], status=t["status"])
    prompts["strip4"] = strip(h, traces["original"])
    prompts["strip9"] = strip(h, traces["manager9"])
    for mode, model in (("select4", factory.manager), ("select9", other), ("select4raw", factory.manager)):
        refs, finish = select_ids(fixed, model, mode == "select4raw")
        selected[mode] = dict(refs=refs, finish=finish)
        prompts[mode] = render(h, traces["original"], [dict(ref=f) for f in refs])
    for bi, engine in enumerate(banks):
        for qi in range(3 if bi else 2):
            mode = f"b{bi}q{qi}" if qi < 2 else "b1q1_without_tasks"
            if qi == 2:
                t = traces["case_rag"]
            else:
                t, _, _ = compile_once(engine, factory, other, records[bi], plans[qi], limit, "inspect")
            if bi == qi:
                assert t["read_refs"] == records[bi]["prepare"]["read_refs"]
            refs = static_spans(engine, t)
            prompts[mode] = render(engine, t, [dict(ref=r) for r in refs])
            selected[mode] = dict(refs=refs, candidates=t["candidate_sources"])
            if bi == qi:
                prompts[f"pass{bi}"] = prompts[mode]
    answers = {}
    for mode, prompt in prompts.items():
        digest = hashlib.sha256(compact(prompt).encode()).hexdigest()
        path = cache / (digest + ".json")
        if not path.exists():
            answer = greedy(prompt, limit)
            if not answer.text or answer.finish not in ("stop", "length"):
                raise ValueError("Incomplete actor response")
            save(path, dict(text=answer.text, finish=answer.finish))
        answers[mode] = dict(input_id=digest, **load(path))
    return dict(answers=answers, selections=selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    model_arguments(parser)
    parser.add_argument("--benchmark-root", type=Path, default=ROOT / "benchmarks/MemoryBench")
    parser.add_argument("--output", required=True, type=Path, help="A fresh, private output directory")
    parser.add_argument("--take", type=int, help="Limit to the first N corpus queries for a smoke run")
    parser.set_defaults(read_policy="base_tf", model_revision="1211")
    args = parser.parse_args()
    base = args.work_dir / "memorybench/Open-Domain"
    factory = Harness(args, args.output, load(base / "settings.json")["stream"])
    other = factory.client.chat(args.actor_url, args.actor_model, manager=True)
    greedy = factory.client.chat(args.actor_url, args.actor_model,
                                 decode=dict(ACTOR_DECODE, temperature=0.0, top_k=1))
    tests = [(n, j) for n, j in load(base / "plan.json")["test_ids"]
             if n.startswith(("Locomo-", "DialSim-"))]
    data = {n: mb.LocalDataset(n, args.benchmark_root / "balanced", args.benchmark_root / "code")
            for n in dict.fromkeys(n for n, _ in tests)}
    with factory.open((base / "initial.sqlite").read_bytes()) as h0, \
            factory.open((base / "step_01/bank.sqlite").read_bytes()) as h1:
        for name, idx in tests[:args.take]:
            output = args.output / "questions" / name / f"{idx}.json"
            if output.exists():
                continue
            records = [load(base / f"step_0{i}/test" / name / f"{idx}.json") for i in (0, 1)]
            r = replay((h0, h1), factory, other, greedy, records, data[name].max_output_len,
                       args.output / "private_cache")
            save(output, dict(dataset=name, test_idx=idx, **r))
            print(name, idx, len(r["answers"]), "conditions", flush=True)
    factory.client.http.close()


if __name__ == "__main__":
    main()
