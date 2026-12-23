"""One shared manager, separate learned decisions. No models or benchmark rows."""
import json
import unittest

from jsonschema import Draft202012Validator
from test_feedback_strategy_foundations import Counter, ScriptedChat, embeddings
from continual_harness import Feedback, MManager, Reply, Store
from continual_harness.base_harness import FEEDBACK
from continual_harness.feedback_trace import past_decisions


def lookup(messages, schema):
    fields = schema["properties"]
    response = dict(need="Check applicable guidance.")
    if "verdict" in fields:
        response["verdict"] = {r:"open" for r in fields["verdict"]["properties"]}
    if "history" in fields:
        response["history"] = "open"
    if "adopted" in fields:
        response["adopted"] = []
    return response


def decisions(schema, result):
    slots = dict.fromkeys(schema["properties"]["edits"]["properties"], {"op":"keep"})
    for row in result["edits"]:
        entry = dict(row)
        key = entry.pop("basis") + "." + entry.pop("target")
        assert key not in slots or slots[key]["op"] == "keep"
        if row["target"] != "local" and entry["op"] != "delete":
            entry.setdefault("avoid", None)
        slots[key] = entry
    return dict(result, edits=slots)


class FeedbackPolicies(unittest.TestCase):
    def setUp(self):
        self.store = Store(":memory:", Counter(), embeddings)
        self.addCleanup(self.store.db.close)
        self.refs = {}

    def test_recorded_followup_is_input_only_after_its_own_answer(self):
        def interpret(messages, schema):
            header, feedback = messages[-1]["content"].split("\nUSER FEEDBACK\n")
            page = json.loads(header.removeprefix("Request and answer: "))
            seen.append((page["request"], page["answer"], feedback))
            self.assertNotIn("actual_selection", page)
            return dict(changes=[dict(finding="Local correction", passage="F1", scope="current", directive="none")])

        def keep(messages, schema):
            return decisions(schema, dict(retain="", edits=[]))

        seen = []
        chat = ScriptedChat([interpret, keep] * 2)
        h = MManager(self.store, chat, None, Counter(), base_harness=FEEDBACK)
        messages = [dict(role=role, content=text) for role, text in zip(
            ["user", "assistant", "user", "assistant", "user"],
            ["Draft", "First", "Add units", "Second", "Correct the scale"])]
        h.ingest_dialog("archive", messages, initial_count=1, feedback_protocol="explicit")
        self.assertEqual(seen, [(["Draft"], "First", "F1: Add units"),
                                (["Draft", "Add units"], "Second", "F1: Correct the scale")])
        self.assertFalse(chat.callbacks)

    def serve(self, key, feedback, edit, *, directives=(), directive_passage="F1", fixed=False, joint=False):
        refs = self.refs

        def select(messages, schema):
            page = json.loads(messages[-1]["content"].split("\nCURRENT TASK\n")[0])
            self.assertEqual(set(page["policies"]), {refs["context_policy"]})
            self.assertEqual(set(page["rules"]), {refs["task"]})
            return dict(check="Relevant report.", choose={refs["task"]:"keep", refs["context_policy"]:"use"})

        def interpret(messages, schema):
            text = messages[-1]["content"].split("\nUSER FEEDBACK\n")[0]
            page = json.loads(text.removeprefix("Request and answer: "))
            changes = [dict(finding="Reports", passage=directive_passage,
                            scope="standing" if t == "method" else "management", directive=f"{op} {t}")
                       for t, op in directives]
            if not changes or directive_passage != "F1":
                changes.insert(0, dict(finding="Report units and audience", passage="F1", scope="current", directive="none"))
            result = dict(changes=changes)
            if refs:
                self.assertEqual(set(page["feedback_policy"]), {refs["feedback_policy"]})
                result["adopted"] = [refs["feedback_policy"]]
                self.assertFalse(Draft202012Validator(schema).is_valid(
                    dict(result, adopted=[refs["storage_policy"]])))
            return result

        def reconcile(messages, schema):
            page = json.loads(messages[-1]["content"])
            result = dict(retain="", edits=[])
            if refs:
                for name in ("storage_policy", "update_policy"):
                    self.assertEqual(set(page[name]), {refs[name]})
                result["adopted"] = [refs["storage_policy"], refs["update_policy"]]
                self.assertFalse(Draft202012Validator(schema).is_valid(
                    dict(result, adopted=[refs["feedback_policy"]])))
            edit(result, page, schema)
            return decisions(schema, result)

        chat = ScriptedChat(([lookup, select] if refs else []) + [interpret, reconcile])
        mode = "fixed" if fixed else "dynamic"
        def actor(messages, limit):
            self.assertNotIn("PRIVATE", json.dumps(messages))
            return Reply("Report delivered.", 10, 3, "stop")
        h = MManager(self.store, chat, actor, Counter(), base_harness=FEEDBACK,
                     joint_feedback=joint, memory_policy=mode, context_policy=mode)
        h.bind_task(key)
        r = h.serve(key, [dict(role="user", content="Prepare the report.")],
                    lambda _: Feedback(feedback, terminated=True), max_tokens=32)
        self.assertEqual(len(r["answers"]), 1)
        self.assertFalse(chat.callbacks)
        prep, update = [json.loads(self.store.resolve(d["ref"])["text"]) for d in r["decisions"]]
        self.assertEqual(update["status"], "accepted", update.get("reason"))
        self.assertEqual(update["usage"]["manager_calls"], 2)
        self.assertLessEqual(update["usage"]["tool_calls"], 4)
        self.assertLessEqual(update["usage"]["read_tokens"], h.limits.read)
        self.assertLessEqual(update["usage"]["output_tokens"], h.limits.output)
        return prep, update

    def seed(self):
        rules = dict(feedback_policy="Distinguish a correction from a follow-up.",
                     context_policy="Keep source units when selecting excerpts.",
                     storage_policy="Save the intended audience.",
                     update_policy="Revise only within one audience.",
                     method="Give quantities in cm in all reports.")
        def create(result, page, schema):
            result["retain"] = rules["method"]
            for index, (slot, quote) in enumerate(rules.items(), 1):
                content = quote if slot == "method" else "PRIVATE " + quote
                result["edits"].append(dict(target=slot, op="add", basis=f"G{index}",
                                            condition="Reports", content=content))
        _, update = self.serve("first", " ".join(rules.values()), create,
                               directives=[(slot, "require") for slot in rules])
        for ref in update["changed"]:
            row = self.store.resolve(ref)
            self.refs[row["binding"].get("purpose", row.get("target", "task"))] = ref
        self.assertEqual(set(self.refs), (set(rules) - {"method"}) | {"task"})

    def test_use_revise_and_retire(self):
        self.seed()
        old = self.refs
        unit = "Use mm in reports."
        storage = "Save audience and purpose."
        withdraw = "Withdraw the rule about interpreting follow-ups."
        def revise(result, page, schema):
            result["retain"] = unit
            result["edits"] = [
                dict(target="method", op="update", ref=old["task"], basis="G1",
                     condition="Reports", content=unit),
                dict(target="storage_policy", op="update", ref=old["storage_policy"], basis="G2",
                     condition="Reports", content="PRIVATE " + storage),
                dict(target="feedback_policy", op="delete", ref=old["feedback_policy"], basis="G3")]
            wrong = dict(result["edits"][1], ref=old["update_policy"])
            self.assertFalse(Draft202012Validator(schema).is_valid(decisions(schema, dict(result, edits=[wrong]))))
        prep, update = self.serve("second", " ".join([unit, storage, withdraw]), revise, joint=True,
                                  directives=[("method", "require"), ("storage_policy", "require"),
                                              ("feedback_policy", "withdraw")])
        self.assertEqual(prep["policy_adopted"], [old["context_policy"]])
        self.assertEqual(set(update["policy_adopted"]), {old[k] for k in
                         ("feedback_policy", "storage_policy", "update_policy")})
        self.assertFalse(self.store.resolve(old["feedback_policy"])["active"])
        # This task correction and withdrawal share one inseparable passage.
        self.assertTrue(self.store.obsolete_support(update["edits"][0]["sources"][0]))
        for key, expected in (("task", unit), ("storage_policy", "PRIVATE " + storage)):
            self.assertFalse(self.store.resolve(old[key])["active"])
            self.assertEqual(self.store.resolve(old[key].split("@")[0] + "@2")["content"], expected)

    def test_separate_task_evidence_survives_a_policy_withdrawal(self):
        self.seed()
        def revise(out, page, schema):
            self.assertIn("Withdraw", page["feedback"]["F2"])
            out["edits"] = [
                dict(target="local", op="add", basis="G1", condition="This report", content="Use mm."),
                dict(target="feedback_policy", op="delete", ref=self.refs["feedback_policy"], basis="G2")]
        text = "Use mm" + " " * 313 + ".Withdraw the previous interpretation procedure."
        _, update = self.serve("units", text, revise, directives=[("feedback_policy", "withdraw")],
                               directive_passage="F2")
        source, control = [edit["sources"][0] for edit in update["edits"]]
        event = source.partition(":")[0]
        self.assertTrue(self.store.obsolete_support(event))
        self.assertTrue(self.store.obsolete_support(control))
        self.assertFalse(self.store.obsolete_support(source))
        self.assertFalse(any(c["feedback_ref"] == event for c, _, _ in self.store.learning_hits("units", {})))
        rows = [row for case, row, _ in self.store.learning_hits("units", {}, before=1000)
                if case["feedback_ref"] == event]
        self.assertEqual([json.loads(row["proofs"]) for row in rows], [[source]])

    def test_fixed_policies_guide_without_being_editable(self):
        self.seed()
        def keep(result, page, schema):
            self.assertEqual(set(page["editable"]), {"local", "method"})
        _, update = self.serve("fixed", "Keep the units.", keep, fixed=True)
        self.assertFalse(update["changed"])

    def test_focus_passage_does_not_authorize_policy_writes(self):
        def local_only(result, page, schema):
            self.assertEqual(page["changes"]["G1"]["passage"], "F1")
            self.assertIn("storage_policy", page["editable"])
            proposed = dict(target="storage_policy", op="add", basis="G1",
                            condition="Reports", content="Always save units.")
            self.assertFalse(Draft202012Validator(schema).is_valid(decisions(schema, dict(result, edits=[proposed]))))
            result["retain"] = "Use cm for this report."
            result["edits"] = [dict(target="local", op="add", basis="G1", condition="This report",
                                    content=result["retain"])]
        _, update = self.serve("local", "Use cm for this report.", local_only)
        ref, = update["changed"]
        self.assertEqual(self.store.resolve(ref)["binding"]["scope"], "case")

    def test_partial_rejection_keeps_independent_corrections(self):
        # Unlike ScriptedChat, this endpoint may violate the response schema.
        replies = iter([dict(changes=[dict(finding="Two corrections", passage="F1", scope="current", directive="none"),
                                      dict(finding="Correct height", passage="F1", scope="current", directive="none")]),
                        dict(retain="Dimensions", edits={
                            "G1.local": dict(op="add", condition="drawing", content="width 9"),
                            "G1.storage_policy": dict(op="add", condition="all", content="unlicensed change"),
                            "G2.local": dict(op="add", condition="drawing", content="height 7")})])
        def chat(*args, **kwargs):
            return Reply(json.dumps(next(replies)), 2, 2, "stop")
        h = MManager(self.store, chat, lambda *_: Reply("Draft.", 1, 1, "stop"),
                     Counter(), base_harness=FEEDBACK)
        h.bind_task("drawing")
        r = h.serve("drawing", [dict(role="user", content="Draw a plan.")],
                    lambda _: Feedback("Set width 9, height 7.", terminated=True), max_tokens=32)
        tr = json.loads(self.store.resolve(r["decisions"][-1]["ref"])["text"])
        self.assertEqual([self.store.resolve(ref)["content"] for ref in tr["changed"]], ["width 9", "height 7"])
        self.assertEqual([row["slot"] for row in tr["rejected_edits"]], ["G1.storage_policy"])

    def test_repeated_passages_bind_to_distinct_escaped_offsets(self):
        from continual_harness.feedback_update import _passages
        from continual_harness.storage import compact
        text = ('"' + 'x' * 318 + '\n') * 2
        body = compact(dict(text=text, actions=[]))
        chunks, refs = _passages(dict(ref="e4", text=body), text, Counter())
        self.assertEqual(chunks["F1"], chunks["F2"])
        self.assertNotEqual(refs["F1"], refs["F2"])
        a, b = map(int, refs["F2"].split(":")[1].split("-"))
        self.assertEqual(body[a:b], compact(chunks["F2"])[1:-1])

    def test_follow_the_write_that_created_the_used_version(self):
        self.seed()
        refs = self.refs
        def replace(out, page, schema):
            out["retain"] = "All reports in mm"
            out["edits"] = [dict(target="method", op="update", ref=refs["task"], basis="G1",
                                 condition="Reports", content=out["retain"])]
        _, edit = self.serve("shop", "Use mm for shop reports.", replace,
                             directives=[("method", "require")])
        refs["task"], = edit["changed"]
        def review(out, page, schema):
            writer = page["actual_selection"]["task"][refs["task"]]["writer"]
            self.assertIn("shop reports", writer["feedback"])
            self.assertIn("cm", writer["before"]["content"])
            self.assertEqual(writer["retain"], "All reports in mm")
            self.assertIn(refs["storage_policy"], writer["policy_adopted"])
            self.assertEqual(page["decisions"], ["G1.local"])
            change = dict(target="storage_policy", op="update", basis="G1", observation=refs["task"],
                          ref=refs["storage_policy"], condition="Reports",
                          content="PRIVATE keep audience and report type.")
            self.assertFalse(Draft202012Validator(schema).is_valid(decisions(schema, dict(out, edits=[change]))))
        prep, update = self.serve("office", "This is an office report. The change was only for the shop.", review)
        self.assertEqual(prep["delivered_versions"], [refs["task"]])
        self.assertFalse(update["changed"])
        self.assertTrue(self.store.resolve(refs["storage_policy"])["active"])
        outcomes = [o for p in self.store.policy_history(refs["storage_policy"], adopted_only=True)
                    if p["trigger_feedback"] == edit["feedback_ref"] for o in p["outcomes"]]
        self.assertEqual([(o["feedback_ref"], o["via"]) for o in outcomes],
                         [(update["feedback_ref"], [refs["task"]])])

    def test_skip_route_is_diagnosed_without_crediting_a_later_lookup_as_use(self):
        self.seed()
        policy = self.refs["context_policy"]
        # The original mixed directive is private. Supply a separately grounded task version.
        units = "Give quantities in mm for project reports."
        def agree(out, page, schema):
            out["edits"] = [dict(target="method", op="update", ref=self.refs["task"], basis="G1",
                                 condition="Project reports", content=units)]
        _, prior = self.serve("agreement", units, agree, directives=[("method", "require")])
        task, = prior["changed"]
        def route(messages, schema):
            return dict(need="Use this report alone.", verdict={task:"skip"}, adopted=[policy])
        def interpret(messages, schema):
            return dict(changes=[dict(finding="Reports require agreed units", passage="F1",
                                      scope="current", directive="none")], adopted=[])
        def correct(messages, schema):
            data = json.loads(messages[-1]["content"])
            receipt = data["actual_selection"]
            self.assertFalse(receipt["selection_valid"])
            self.assertEqual(receipt["memory_route"], dict(choice="skip", adopted=[policy]))
            self.assertFalse(receipt["task"])
            self.assertIn(task, data["rules"])
            self.assertEqual(data["decisions"], ["G1.local"])
            correction = dict(op="update", target="context_policy", ref=policy, basis="G1",
                              observation="memory_route", condition="Prepare project reports",
                              content="Check for agreed units before treating a report as self-contained.")
            keep = dict(edits=[], retain="Check agreed units.", adopted=[])
            attempted = decisions(schema, dict(keep, edits=[correction]))
            self.assertFalse(Draft202012Validator(schema).is_valid(attempted))
            return decisions(schema, keep)
        h = MManager(self.store, ScriptedChat([route, interpret, correct]),
                     lambda *_: Reply("Report.", 1, 1, "stop"), Counter(), base_harness=FEEDBACK)
        h.bind_task("new")
        result = h.serve("new", [dict(role="user", content="Write this report.")],
                         lambda _: Feedback("This report omitted the agreed units.", terminated=True),
                         max_tokens=32)
        trace = json.loads(self.store.resolve(result["decisions"][-1]["ref"])["text"])
        self.assertEqual(trace["status"], "accepted", trace.get("reason"))
        self.assertFalse(trace["changed"])
        self.assertTrue(self.store.resolve(policy)["active"])
        case = self.store.feedback_case(trace["feedback_ref"])
        observed = past_decisions(h.manager, case)
        self.assertEqual(set(observed), {"context_policy"})
        card, = observed["context_policy"]
        self.assertTrue(card["preview"])
        self.assertNotIn("retrospective", card)
        self.assertEqual(card["ref"], task)
        self.assertEqual(card["trace"], ["Project reports"])
        self.assertNotIn(units, json.dumps(card))
        self.assertEqual(card["adopted"], [policy])
        self.store.invalidate_source(self.store.resolve(task)["sources"][0], "retracted agreement")
        self.assertFalse(past_decisions(h.manager, case))

    def test_omission_identifies_only_adopted_selector_and_cannot_bypass_review(self):
        self.seed()
        used = self.refs["context_policy"]
        def selector(messages, schema):
            return dict(check="omit", choose={k: "use" if k==used else "skip"
                                              for k in schema["properties"]["choose"]["properties"]})
        def interpret(messages, schema):
            return dict(changes=[dict(finding="Preserve exceptions", passage="F1", scope="current", directive="none")], adopted=[])
        def revise(messages, schema):
            data = json.loads(messages[-1]["content"])
            receipt = data["actual_selection"]
            omitted, = [r for r in receipt["excerpts"] if r["role"] == "assistant"]
            self.assertEqual(omitted["status"], "omitted")
            self.assertIn("exception", omitted["text"])
            self.assertEqual(receipt["context_policy_adopted"], [used])
            self.assertEqual(data["decisions"], ["G1.local"])
            self.assertIn(other, data["editable"]["context_policy"])
            edit = dict(target="context_policy", op="update", ref=used, basis="G1", observation=omitted["ref"],
                        condition="Reports", content="PRIVATE preserve exceptions with units.")
            result = dict(edits=[edit], retain="", adopted=[])
            wrong = dict(result, edits=[dict(edit, ref=other)])
            self.assertFalse(Draft202012Validator(schema).is_valid(decisions(schema, wrong)))
            self.assertFalse(Draft202012Validator(schema).is_valid(decisions(schema, result)))
            return decisions(schema, dict(result, edits=[]))
        chat = ScriptedChat([lookup, selector, interpret, revise])
        h = MManager(self.store, chat, lambda *_: Reply("Done", 1, 1, "stop"), Counter(), base_harness=FEEDBACK)
        other, = self.store.patch([dict(target="context_policy", sources=self.store.resolve(used)["sources"],
            condition="Reports", content="PRIVATE check dates.", binding=dict(scope="logical", keys={}))],
            [], lambda _:None, 4096, scoped="compact")
        messages = [dict(role="user", content="Summarize units"), dict(role="assistant", content="One exception."),
                    dict(role="user", content="Finish report")]
        h.bind_task(used)
        report = h.serve(used, messages, lambda _: Feedback("An exception is missing."), max_tokens=32)
        decision = json.loads(self.store.resolve(report["decisions"][-1]["ref"])["text"])
        self.assertEqual(decision["status"], "accepted", decision.get("reason"))
        self.assertFalse(decision["changed"])
        self.assertTrue(self.store.resolve(other)["active"])
        self.assertTrue(self.store.resolve(used)["active"])
        case = self.store.feedback_case(decision["feedback_ref"])
        cards = past_decisions(h.manager, case)["context_policy"]
        exception, = [c for c in cards if c["trace"] == ["One exception."]]
        self.assertEqual(exception["adopted"], [used])
        self.assertIn("省略", exception["action"])
        self.assertEqual(self.store.resolve(exception["ref"])["role"], "assistant")
