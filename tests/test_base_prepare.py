"""Exercise the shared feedback-case compiler against real in-memory banks."""
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_feedback_strategy_foundations import Counter, ScriptedChat, embeddings
from continual_harness import MManager, Store
from continual_harness.runtime import Reply
from continual_harness.storage import compact


def note(text, source, scope="task", use="useful"):
    return dict(text=text, sources=[source],
                source_support=dict(verdict="supported", reason="the linked correction"),
                current_use=dict(verdict=use, reason="format this ticket", scope=scope))


def compile_notes(*items):
    return dict(action=dict(tool="compile", items=list(items), adopted_policies=[]))


class PrepareTests(unittest.TestCase):
    def setUp(self):
        self.store = Store(":memory:", Counter(), embeddings)
        self.addCleanup(self.store.db.close)
        MManager(self.store, None, None, Counter(), base_harness="base_tf")
        with self.store.transaction():
            request = self.store.event("old", "user", "request", "Format ticket A.")
            answer = self.store.event("old", "assistant", "answer", "RED A")
            self.store.bind_answer_inputs(answer, [request], "explicit")
            outcome = self.store.event("old", "user", "feedback", compact({"text":"Use AMBER."}),
                                       reply_to=answer)
            self.store.event("manual", "source", "corpus", "Unlinked manual.")
            self.store.patch([dict(condition="tickets", content="Use AMBER.", sources=[outcome])],
                             [], lambda _: None, 4096)

    def serve(self, mode, *callbacks):
        def plan(messages, schema):
            return dict(needs=["ticket format"], case_query="ticket A", rule_query="label")
        chat = ScriptedChat([plan, *callbacks])
        calls = []
        def actor(messages, limit):
            calls.append(messages)
            return Reply("answer", 10, 1, "stop")
        h = MManager(self.store, chat, actor, Counter(), base_harness=mode)
        prompt = [dict(role="user", content="Format ticket B.")]
        result = h.serve("new", prompt, max_tokens=20, frozen=True)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][-1], prompt[0])
        trace, = result["manager_trace"]
        self.assertEqual(trace["status"], "accepted", trace.get("reason"))
        self.assertEqual(trace["usage"]["manager_calls"], 1 + len(callbacks))
        self.assertLessEqual(trace["usage"]["output_tokens"], 2048)
        return trace, calls[0]

    def test_version_and_case_dedup_and_identity_boundary(self):
        def compile_page(messages, schema):
            cards = json.loads(messages[1]["content"])["candidates"]
            self.assertEqual(sorted(c["kind"] for c in cards), ["case", "source", "task"])
            case, = [c for c in cards if c["kind"] == "case"]
            self.assertEqual(case["linked_tasks"], ["m1@1"])
            self.assertEqual(case["historical_answer_ref"], "e2")
            return compile_notes(note("Apply AMBER on B", "m1@1"), note("Private preference", "e3", "personal"),
                                 note("Superseded", "e3", "conflict"), note("Old topic", "e1", use="unnecessary"))
        trace, messages = self.serve("base_tf", compile_page)
        self.assertEqual(trace["delivered_versions"], ["m1@1"])
        self.assertEqual(trace["delivery_lineage"][0]["source_refs"], ["e3"])
        self.assertIn("Apply AMBER on B", compact(messages))
        for text in ("Private preference", "Superseded", "Old topic"):
            self.assertNotIn(text, compact(messages))

    def test_archive_only_compiler_never_loads_a_task(self):
        def compile_page(messages, schema):
            self.assertNotIn("m1@1", compact(messages))
            return compile_notes(note("Use AMBER on B.", "e3"))
        trace, _ = self.serve("case_rag", compile_page)
        self.assertEqual(trace["candidate_versions"], [])
        self.assertEqual(trace["usage"]["tool_calls"], 1)
        self.assertEqual(trace["delivery_lineage"][0]["source_refs"], ["e3"])

    def test_partial_memory_needs_bounded_open_before_delivery(self):
        self.store.patch([dict(ref="m1@1", condition="tickets", content="Apply AMBER. "*72, sources=["e3"])],
                         [], lambda _:None, 4096)
        costs = []
        def expand(messages, schema):
            cards = json.loads(messages[1]["content"])["candidates"]
            costs.append(len(compact(cards)))
            task, = [c for c in cards if c["kind"] == "task"]
            self.assertFalse(task["complete"])
            self.assertNotIn("ref", task)
            self.assertNotIn("m1@2", compact(schema["properties"]["action"]["anyOf"][0]))
            return dict(action=dict(tool="open", refs=["m1@2"]))
        def finalize(messages, schema):
            expanded = json.loads(messages[1]["content"])["expanded"]
            costs.append(len(compact(expanded)))
            self.assertTrue(expanded[0]["complete"])
            self.assertEqual(len(schema["properties"]["action"]["anyOf"]), 1)
            return compile_notes(note("Use AMBER on B.", "m1@2"))
        trace, _ = self.serve("base_tf", expand, finalize)
        self.assertEqual(trace["read_versions"], ["m1@2"])
        self.assertEqual(trace["usage"]["read_tokens"], sum(costs))
        self.assertLessEqual(trace["usage"]["tool_calls"], 4)
