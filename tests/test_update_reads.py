"""A failed or repeated Update read must not discard an otherwise valid edit."""
import json
import unittest
from pathlib import Path
import sys

from jsonschema import Draft202012Validator

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_feedback_strategy_foundations import Counter, embeddings
from continual_harness import Limits, MManager, Store
from continual_harness.coevolution import PolicyCycle
from continual_harness.runtime import Reply
from continual_harness.storage import RecoverableAction, compact


class UpdateReads(unittest.TestCase):
    def test_claimed_feedback_must_survive_in_at_least_one_task_record(self):
        counter = Counter()
        store = Store(":memory:", counter, embeddings)
        self.addCleanup(store.db.close)
        h = MManager(store, None, None, counter, policy_evolution=True)
        old = store.event("old", "user", "request", "Use the central pickup point.")
        ans = store.event("new", "assistant", "recorded_message", "Use the old tray.")
        fb = store.event("new", "user", "feedback", "For this workshop use the new tray.", reply_to=ans)
        observed = dict(answer={"ref":ans}, feedback={"ref":fb, "text":"Use the new tray.", "reply_to":ans})
        cycle = PolicyCycle(h.manager, False, observed, {}, {})
        readable = {old, ans, fb}
        rows = [{"condition":"all deliveries", "content":"Use the central pickup point.", "sources":[old]},
                {"condition":"workshop", "content":"Use the new tray.", "sources":[old]}]
        views = {"task":{"mode":"EDIT", "evidence":[fb], "upserts":rows, "retire_ids":[]},
                 "memory_policy":{"mode":"KEEP","evidence":[]}, "context_policy":{"mode":"KEEP","evidence":[]}}
        def apply():
            return cycle.patch(cycle.effective_action({"memory":views}, readable), readable)
        with self.assertRaisesRegex(RecoverableAction, "none of the resulting task records"):
            apply()
        self.assertEqual(store.db.execute("SELECT count(*) FROM memories").fetchone()[0], 0)
        rows[1]["sources"] = [fb + ":0-8"]
        self.assertEqual(apply(), ["m1@1", "m2@1"])
        self.assertEqual(store.resolve("m1@1")["sources"], [old])
        self.assertEqual(store.resolve("m2@1")["sources"], [fb + ":0-8"])
        readable.update(["m1@1", "m2@1"])
        rows[:] = [{"ref":"m2@1","condition":"workshop","content":"Use the new tray.","sources":[old]}]
        self.assertEqual(apply(), ["m2@2"])  # unchanged claim retains its feedback
        readable.add("m2@2")
        rows[:] = [{"condition":"new scope","content":"Updated handover.","sources":["m2@2"]}]
        self.assertEqual(apply(), ["m3@1"])  # read version expands to feedback
        rows[:] = [{"ref":"m2@2","withdraw":{"refs":[fb + ":0-8"],"reason":"incorrect scope"},"sources":[old]}]
        self.assertEqual(apply(), ["m2@3"])
        self.assertEqual(store.resolve("m2@3")["sources"], [old])
        views["task"]["evidence"] = [old]  # independent claim discovered while reviewing feedback
        rows[:] = [{"condition":"all deliveries","content":"Use central pickup.","sources":[old]}]
        self.assertEqual(apply(), ["m4@1"])

    def test_bad_span_then_repeated_open_then_supported_commit(self):
        counter = Counter()
        store = Store(":memory:", counter, embeddings)
        self.addCleanup(store.db.close)
        h = MManager(store, lambda *a, **kw: chat(*a, **kw), None, counter,
                     policy_evolution=True, limits=Limits(tools=3))
        old = store.event("old", "user", "recorded_message", "Old ticket")
        request = store.event("today", "user", "recorded_message", "Ticket")
        answer = store.event("today", "assistant", "recorded_message", "Send A", reply_to=request)
        fb = store.event("today", "user", "feedback", "For this ticket send B", reply_to=answer)
        observed = dict(request=[{"ref":request, "role":"user", "text":"Ticket"}],
                        answer={"ref":answer, "role":"assistant", "text":"Send A"},
                        feedback={"ref":fb, "text":"For this ticket send B", "reply_to":answer},
                        related={"ref":old}, can_continue=False)
        bad = request + ":100-200"
        actions = [
            dict(tool="open", refs=[bad]),
            dict(tool="open", refs=[old]),
            dict(tool="open", refs=[old]),
            dict(tool="commit", context={"mode":"KEEP"}, memory={
                "task":{"mode":"EDIT", "evidence":[fb], "retire_ids":[],
                        "upserts":[{"condition":"this ticket", "content":"Send B", "sources":[fb]}]},
                "memory_policy":{"mode":"KEEP", "evidence":[]},
                "context_policy":{"mode":"KEEP", "evidence":[]}}, adopted_policies=[]),
        ]
        def chat(messages, limit, *, response_schema):
            alternatives = response_schema["properties"]["action"]["anyOf"]
            kinds = {s["properties"]["tool"]["const"]: s["properties"] for s in alternatives}
            if len(actions) == 4:
                self.assertEqual(kinds["open_case"]["ref"]["enum"], [old])
            elif len(actions) == 3:
                self.assertIn("Unknown reference", messages[-1]["content"])
            elif len(actions) == 1:
                self.assertIn("already returned", messages[-1]["content"])
                self.assertEqual(set(kinds), {"commit"})
            obj = {"action":actions.pop(0)}
            Draft202012Validator(response_schema).validate(obj)
            return Reply(compact(obj), 1, 1, "stop")
        _, _, trace = h.manager.decide("refine", observed, [], "")
        self.assertFalse(actions)
        self.assertEqual((trace["status"], trace["changed"]), ("accepted", ["m1@1"]))
        self.assertEqual(trace["usage"]["tool_calls"], 3)
        self.assertEqual(trace["steps"][0]["returned_refs"], [])
        self.assertTrue(trace["steps"][1]["returned_refs"])
        self.assertEqual(trace["steps"][2]["returned_refs"], [])
        self.assertEqual(store.resolve("m1@1")["sources"], [fb])
