"""Stage-local budgets, edit provenance and transaction rollback for the base path."""
import json
import unittest

from test_feedback_strategy_foundations import Counter, embeddings
from continual_harness import MManager, Limits, Store
from continual_harness.runtime import Reply
from continual_harness.storage import compact


class BaseUpdate(unittest.TestCase):
    def setUp(self):
        self.store = Store(":memory:", Counter(), embeddings)
        self.addCleanup(self.store.db.close)
        self.outputs = []
        def chat(messages, limit, *, response_schema):
            payload = json.loads(messages[-1]["content"])
            text = compact(self.outputs.pop(0)(payload))
            self.assertLessEqual(len(text), limit)
            return Reply(text, 101, len(text), "stop")
        self.chat = chat

    def ingest(self, key, scope="logical", capacity=32768, correction=False):
        harness = MManager(self.store, self.chat, None, Counter(), base_harness="base_tf",
                           limits=Limits(memory=capacity))
        def interpret(payload):
            feedback = payload["interaction"]["feedback"]["ref"]
            return {"changes":[dict(target="task", intent="correction", scope=scope,
                                    condition="Workshop", content="Use tray B", sources=[feedback])]}
        self.outputs = [interpret]
        def edit(payload):
            item = dict(change="c1", condition="Workshop", content="Use tray B")
            if correction:
                row, = payload["complete_task_versions"]
                item.update(op="update", ref=row["ref"], prior_sources=[])
            else:
                item.update(op="add")
            return {"edits":[item]}
        if scope != "personal":
            self.outputs += [edit] * (2 if capacity == 1 else 1)
        result = harness.ingest_dialog(key, [{"role":"user","content":"Workshop tray?"},
            {"role":"assistant","content":"A"}, {"role":"user","content":"Please use B."}],
            initial_count=1, feedback_protocol="explicit")
        self.assertFalse(self.outputs)
        return json.loads(self.store.resolve(result["decisions"][0]["ref"])["text"])

    def test_grounded_edit_and_rollback(self):
        first = self.ingest("first")
        self.assertEqual(first["changed"], ["m1@1"])
        self.assertEqual(first["usage"]["input_tokens"], 202)
        self.assertEqual(self.store.resolve("m1@1")["sources"], [first["feedback_ref"]])
        retry = self.ingest("correction", capacity=1, correction=True)
        self.assertEqual(retry["status"], "noop")
        self.assertEqual(retry["usage"]["manager_calls"], 3)
        self.assertLessEqual(retry["usage"]["output_tokens"], 2048)
        self.assertTrue(self.store.resolve("m1@1")["active"])
        self.assertIsNotNone(self.store.feedback_case(retry["feedback_ref"]))
        self.assertEqual(self.store.tasks_for_feedback(retry["feedback_ref"]), [])

    def test_untrusted_personal_scope(self):
        trace = self.ingest("unknown", scope="personal")
        self.assertEqual(trace["changed"], [])
        self.assertEqual(trace["usage"]["manager_calls"], 1)
