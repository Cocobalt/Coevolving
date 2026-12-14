"""Regression checks for explicit feedback cases, input binding and active source edges."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_feedback_strategy_foundations import Counter, embeddings
from continual_harness import Feedback, MManager, Store
from continual_harness.memorybench import shared_log
from continual_harness.runtime import Reply
from continual_harness.storage import RecoverableAction, compact


class FeedbackCases(unittest.TestCase):
    def setUp(self):
        self.store = Store(":memory:", Counter(), embeddings)
        self.addCleanup(self.store.db.close)
        self.harness = MManager(self.store, None, lambda *args: Reply("A", 1, 1, "stop"),
                                Counter(), base_harness="base_tf")
        # Isolate chronology and the archive from model decisions.
        self.harness.manager.decide = lambda *args: ([], "", {"usage": {}, "status": "accepted"})
        self.dialog = [{"role": "user", "content": "ticket name"},
                       {"role": "assistant", "content": "A"},
                       {"role": "user", "content": "Use amber."},
                       {"role": "assistant", "content": "B"}]

    def test_explicit_protocol_distinguishes_turns_and_preserves_unknown_sources(self):
        shared_log(self.harness, "example", dict(input_prompt="ticket name", dialog=self.dialog,
                   implicit_feedback=[dict(round=1, implicit_action="none"),
                                      dict(round=2, implicit_action="dislike")]), key="log")
        first = self.store.feedback_case("e3")
        self.assertEqual((first["input_refs"], first["answer_ref"]), (["e1"], "e2"))
        second = self.store.feedback_case("e6")
        self.assertEqual((second["input_refs"], second["answer_ref"]), (["e1", "e2", "e3"], "e5"))
        self.assertEqual(second["input_link_status"], "memorybench")
        self.harness.ingest_dialog("unknown", self.dialog, initial_count=1)
        self.assertFalse(self.store.db.execute(
            "SELECT 1 FROM events WHERE request='unknown' AND kind='feedback'").fetchone())
        hits = self.store.search_archive("ticket amber")
        self.assertEqual(sorted(r["feedback_ref"] for r in hits if r["kind"] == "case"), ["e3", "e6"])
        self.assertTrue(any(r["kind"] == "source" and self.store.resolve(r["ref"])["request"] == "unknown"
                            for r in hits))

    def test_delayed_feedback_is_invisible_in_earlier_snapshots(self):
        result = self.harness.serve("live", self.dialog[:1], max_tokens=10)
        answer = result["answers"][0]["ref"]
        earlier = self.store.fork()
        self.addCleanup(earlier.db.close)
        self.harness.serve("other", self.dialog[:1], max_tokens=10)
        delayed = self.harness.receive_delayed_feedback("live", answer, Feedback("Use amber."))
        feedback = delayed["answers"][0]["feedback"]["ref"]
        case = self.store.feedback_case(feedback)
        self.assertIsNone(earlier.feedback_case(feedback))
        self.assertEqual(case["answer_ref"], answer)
        self.assertEqual(case["input_refs"], ["e1"])
        self.assertEqual(case["prepare_ref"], result["decisions"][0]["ref"])
        mismatched = self.store.event("other", "user", "feedback", compact({"text": "No"}), reply_to=answer)
        self.assertIsNone(self.store.feedback_case(mismatched))

    def test_active_edges_follow_actual_sources_and_rollback(self):
        self.harness.ingest_dialog("log", self.dialog[:3], feedback_protocol="explicit")
        def edit(*sources, capacity=4096, **params):
            item = dict(sources=list(sources), **params)
            if "withdraw" not in item:
                item.update(condition="ticket", content="use amber")
            self.store.patch([item], [], lambda _: None, capacity, preserve_unchanged_sources=True)

        edit("e3:0-2", "e1")
        self.assertEqual(self.store.tasks_for_feedback("e3"), ["m1@1"])
        with self.assertRaises(RecoverableAction):
            edit("e1", ref="m1@1", capacity=1, withdraw=dict(refs=["e3:0-2"], reason="retracted"))
        self.assertEqual(self.store.tasks_for_feedback("e3"), ["m1@1"])
        edit("e1", ref="m1@1", withdraw=dict(refs=["e3:0-2"], reason="retracted"))
        self.assertEqual(self.store.tasks_for_feedback("e3"), [])
        edit("e3", ref="m1@2")
        self.assertEqual(self.store.tasks_for_feedback("e3"), ["m1@3"])
        self.store.patch([], ["m1@3"], lambda _: None, 4096)
        self.assertEqual(self.store.tasks_for_feedback("e3"), [])
