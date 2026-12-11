"""Offline protocol checks; no model server, tokenizer download or benchmark data."""
from contextlib import redirect_stderr
from dataclasses import replace
import io
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "code/mmanager"), str(ROOT / "code")]

import run_continual_tf as cli
from continual_harness import Feedback, Limits, MManager, Store
from continual_harness.policy import CURRENT_POLICY
from continual_harness.policy_1208 import ContinualManager
from continual_harness.runtime import Reply
from continual_harness.storage import compact


class Counter:
    @property
    def tokenizer(self):
        return self

    def encode(self, text, **kwargs):
        return SimpleNamespace(offsets=[(i, i + 1) for i in range(len(text))])

    def count(self, text):
        return len(text)

    def clip(self, text, limit):
        return text[:max(0, limit)]


def embeddings(texts):
    return [[1.0, 1.0] for _ in texts]


def commit(*, prepare=False, upserts=None, retire=None):
    return {"action": {"tool": "commit",
                       "context": {"mode": "REPLACE", "items": []} if prepare else {"mode": "KEEP"},
                       "memory": {"upserts": upserts or [], "retire_ids": retire or []}}}


class ScriptedChat:
    def __init__(self, callbacks):
        self.callbacks = list(callbacks)
        self.calls = []

    def __call__(self, messages, limit, *, response_schema=None):
        if not self.callbacks:
            raise AssertionError("Unexpected extra manager call")
        self.calls.append((messages, response_schema))
        result = self.callbacks.pop(0)(messages, response_schema)
        Draft202012Validator(response_schema).validate(result)
        text = compact(result)
        if len(text) > limit:
            raise AssertionError("Test action exceeds the actual output budget")
        return Reply(text, sum(len(m["content"]) for m in messages), len(text), "stop")


class FakeEndpoints:
    def __init__(self, path):
        self.http = type("HTTP", (), {"close": lambda self: None})()

    def embeddings(self, *args):
        return embeddings

    def chat(self, *args, **kwargs):
        def unexpected(*args, **kwargs):
            raise AssertionError("An empty CLI stream must not call a model")
        return unexpected


class FeedbackStrategyTests(unittest.TestCase):
    def setUp(self):
        self.counter = Counter()
        self.store = Store(":memory:", self.counter, embeddings)
        self.addCleanup(self.store.db.close)

    def seed_memory(self):
        with self.store.transaction():
            source = self.store.event("old", "user", "feedback", compact({"text": "Use format A."}))
            refs = self.store.patch([{"condition": "ticket replies", "content": "Use format A.",
                                      "sources": [source]}], [], lambda ref: None, 32768)
        return refs[0]

    def observation(self):
        source = self.store.event("new", "user", "feedback", compact({"text": "Use format B now."}))
        return {"request": [], "events": [{"ref": source, "role": "user", "text": "Use format B now."}],
                "can_continue": False}, source

    def manager(self, chat, *, limits=Limits(), mode="memory-first"):
        manager = ContinualManager(self.store, chat, self.counter, limits)
        manager.refine_retrieval = mode
        return manager

    def test_single_answer_receives_feedback_and_persists_terminal_refine(self):
        seen = {}
        def prepare(messages, schema):
            return commit(prepare=True)
        def refine(messages, schema):
            observed = json.loads(messages[1]["content"].splitlines()[0])
            seen.update(observed)
            return commit(upserts=[{"condition": "future ticket replies", "content": "Use format B.",
                                    "sources": [observed["feedback"]["ref"]]}])
        chat = ScriptedChat([prepare, refine])
        actor_calls, feedback_calls = [], []
        def actor(messages, max_tokens):
            actor_calls.append(messages)
            return Reply("Format A answer", 20, 10, "stop")
        def feedback(dialog):
            feedback_calls.append(dialog)
            # Even when a user permits another answer, the single-pass cap wins.
            return Feedback("Use format B in future replies.", can_continue=True)
        harness = MManager(self.store, chat, actor, self.counter,
                           limits=Limits(answers=1), feedback_gate=False)
        result = harness.serve("request-1", [{"role": "user", "content": "Answer this ticket."}],
                               feedback, max_tokens=128)
        self.assertEqual(len(actor_calls), 1)
        self.assertEqual(len(feedback_calls), 1)
        self.assertEqual(len(result["answers"]), 1)
        self.assertFalse(seen["can_continue"])
        self.assertEqual(seen["feedback"]["reply_to"], seen["answer"]["ref"])
        self.assertEqual(self.store.db.execute("SELECT count(*) FROM memories WHERE active=1").fetchone()[0], 1)
        self.assertEqual([d["role"] for d in result["decisions"]], ["prepare", "refine"])

    def test_frozen_read_returns_collected_calls_without_persisting_the_query(self):
        chat = ScriptedChat([lambda messages, schema: commit(prepare=True)])
        harness = MManager(self.store, chat, lambda messages, limit: Reply("ok", 1, 1, "stop"),
                           self.counter, feedback_gate=False, collect_decisions=True)
        result = harness.serve("held-out", [{"role": "user", "content": "Review this ticket."}],
                               frozen=True, max_tokens=128)
        sample, = result["decision_samples"]
        self.assertEqual(sample["decision"], result["decisions"][0]["ref"])
        self.assertEqual(sample["trace"], result["manager_trace"][0])
        raw, = sample["manager_calls"]
        self.assertTrue(raw["messages"] and raw["response_schema"])
        self.assertEqual(json.loads(raw["output"])["action"]["tool"], "commit")
        self.assertEqual(self.store.db.execute("SELECT count(*) FROM decision_samples").fetchone()[0], 0)
        self.assertEqual(self.store.db.execute("SELECT count(*) FROM events").fetchone()[0], 0)

    def test_memory_first_read_exposes_revision_and_retirement(self):
        old = self.seed_memory()
        observed, feedback_ref = self.observation()
        def search(messages, schema):
            self.assertFalse(Draft202012Validator(schema).is_valid(commit()))
            return {"action": {"tool": "search", "query": "ticket replies", "target": "memory"}}
        def revise(messages, schema):
            self.assertIn(old, messages[-1]["content"])
            self.assertTrue(Draft202012Validator(schema).is_valid(commit(retire=[old])))
            return commit(upserts=[{"ref": old, "condition": "ticket replies", "content": "Use format B.",
                                    "sources": [feedback_ref]}])
        manager = self.manager(ScriptedChat([search, revise]))
        _, _, trace = manager.decide("refine", observed, [], "")
        self.assertEqual(trace["status"], "accepted")
        self.assertEqual(trace["refine_retrieval"], "memory-first")
        self.assertTrue(trace["memory_search_required"])
        self.assertEqual(trace["usage"]["tool_calls"], 1)
        self.assertLessEqual(trace["usage"]["read_tokens"], manager.limits.read)
        self.assertEqual(trace["steps"][0]["returned_refs"], [old])
        self.assertFalse(self.store.resolve(old)["active"])
        self.assertEqual(self.store.resolve("m1@2")["content"], "Use format B.")

    def test_empty_memory_does_not_force_search(self):
        observed, source = self.observation()
        chat = ScriptedChat([lambda m, s: commit(upserts=[{
            "condition": "ticket replies", "content": "Use format B.", "sources": [source]}])])
        _, _, trace = self.manager(chat).decide("refine", observed, [], "")
        self.assertEqual(trace["status"], "accepted")
        self.assertEqual(trace["usage"]["tool_calls"], 0)
        self.assertNotIn("memory_search_required", trace)

    def test_optional_default_still_allows_direct_keep(self):
        self.seed_memory()
        observed, _ = self.observation()
        manager = ContinualManager(self.store, ScriptedChat([lambda m, s: commit()]), self.counter)
        _, _, trace = manager.decide("refine", observed, [], "")
        self.assertNotIn("refine_retrieval", trace)
        self.assertEqual(trace["usage"]["tool_calls"], 0)

    def test_exhausted_tool_or_read_budget_does_not_force_search(self):
        self.seed_memory()
        observed, _ = self.observation()
        for limits in (replace(Limits(), tools=0), replace(Limits(), read=0)):
            with self.subTest(limits=limits):
                manager = self.manager(ScriptedChat([lambda m, s: commit()]), limits=limits)
                _, _, trace = manager.decide("refine", observed, [], "")
                self.assertEqual(trace["status"], "accepted")
                self.assertEqual(trace["usage"]["tool_calls"], 0)
                self.assertEqual(trace["usage"]["read_tokens"], 0)

    def test_tiny_read_budget_does_not_expose_unread_versions(self):
        old = self.seed_memory()
        observed, _ = self.observation()
        def after_empty_search(messages, schema):
            self.assertFalse(Draft202012Validator(schema).is_valid(commit(retire=[old])))
            return commit()
        chat = ScriptedChat([lambda m, s: {"action": {"tool": "search", "query": "ticket", "target": "memory"}},
                             after_empty_search])
        _, _, trace = self.manager(chat, limits=replace(Limits(), read=1)).decide("refine", observed, [], "")
        self.assertEqual(trace["status"], "accepted")
        self.assertEqual(trace["usage"]["tool_calls"], 1)
        self.assertLessEqual(trace["usage"]["read_tokens"], 1)
        self.assertEqual(trace["steps"][0]["returned_refs"], [])
        self.assertTrue(self.store.resolve(old)["active"])

    def test_already_visible_active_version_does_not_require_another_search(self):
        old = self.seed_memory()
        observed, _ = self.observation()
        _, _, trace = self.manager(ScriptedChat([lambda m, s: commit()])).decide(
            "refine", observed, [{"ref": old}], "existing supplement")
        self.assertEqual(trace["usage"]["tool_calls"], 0)
        self.assertNotIn("memory_search_required", trace)


class CLIConfigurationTests(unittest.TestCase):
    def args(self, directory, *extra):
        return ["stream", "--work-dir", str(directory), "--manager-url", "http://unused/manager",
                "--actor-url", "http://unused/actor", "--embedding-url", "http://unused/embed", *extra]

    def test_evolution_arms_and_exclusive_protocols(self):
        p = cli.parser(CURRENT_POLICY)
        for memory in ("fixed", "dynamic"):
            for context in ("fixed", "dynamic"):
                options = p.parse_args(self.args(".", "--policy-evolution", "--memory-policy", memory,
                                                 "--context-policy", context))
                self.assertEqual((options.memory_policy, options.context_policy), (memory, context))
                self.assertEqual((options.feedback_gate, options.max_answers, options.refine_retrieval),
                                 (False, 1, "memory-first"))
        for flags in (["--context-policy", "fixed"], ["--policy-evolution", "--feedback-gate"],
                      ["--policy-evolution", "--max-answers", "2"], ["--policy-evolution", "--actor-rendering", "legacy"],
                      ["--policy-evolution", "--refine-retrieval", "optional"]):
            with self.subTest(flags=flags), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                p.parse_args(self.args(".", *flags))

    def test_evolution_readout_identity_and_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            arguments = self.args(directory, "--policy-evolution", "--memory-policy", "dynamic",
                                  "--context-policy", "fixed", "--mode", "shared-log", "--dataset", "test-fixture")
            arguments[0] = "memorybench"
            dataset = SimpleNamespace(ids={"train": [], "test": [42]}, background=lambda: (),
                                      row=lambda *args: {"test_idx": 42})
            with patch.object(cli, "TokenCounter", return_value=Counter()), patch.object(cli, "Endpoints", FakeEndpoints), \
                 patch.object(cli.mb, "LocalDataset", return_value=dataset), patch.object(cli.mb, "readout", return_value={}):
                with patch.object(sys, "argv", ["run_mmanager.py", *arguments]):
                    cli.main(CURRENT_POLICY)
                arm = Path(directory) / "readout/memory-dynamic_context-fixed"
                record = json.loads((arm / "predictions-after-0.jsonl").read_text())
                self.assertEqual(record["read_protocol"]["context_policy"], "fixed")
                self.assertEqual(record["read_protocol"]["revision"], cli.EVOLUTION_PROTOCOL)
                with sqlite3.connect(Path(directory) / "state.sqlite") as db:
                    identity = json.loads(db.execute("SELECT value FROM meta WHERE key='identity'").fetchone()[0])
                self.assertEqual((identity["limits"]["answers"], identity["refine_retrieval"],
                                  identity["policy_evolution"], identity["memory_policy"], identity["context_policy"]),
                                 (1, "memory-first", True, "dynamic", "fixed"))
                self.assertEqual(identity["evolution_protocol"], cli.EVOLUTION_PROTOCOL)
                arguments[arguments.index("--context-policy") + 1] = "dynamic"
                with patch.object(sys, "argv", ["run_mmanager.py", *arguments]), self.assertRaisesRegex(
                        ValueError, "different stream or model configuration"):
                    cli.main(CURRENT_POLICY)

    def test_defaults_and_explicit_single_pass(self):
        with tempfile.TemporaryDirectory() as directory:
            defaults = cli.parser(CURRENT_POLICY).parse_args(self.args(directory))
            self.assertEqual(defaults.max_answers, 3)
            self.assertEqual(defaults.refine_retrieval, "optional")
            chosen = cli.parser(CURRENT_POLICY).parse_args(self.args(
                directory, "--max-answers", "1", "--refine-retrieval", "memory-first"))
            self.assertEqual(chosen.max_answers, 1)
            self.assertEqual(chosen.refine_retrieval, "memory-first")
            for invalid in ("0", "-1"):
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    cli.parser(CURRENT_POLICY).parse_args(self.args(directory, "--max-answers", invalid))

    def test_cli_persists_new_configuration_and_rejects_mismatched_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "empty.jsonl"
            source.write_text("")
            arguments = self.args(directory, "--input", str(source), "--max-answers", "1",
                                  "--refine-retrieval", "memory-first")
            with patch.object(cli, "TokenCounter", return_value=Counter()), patch.object(cli, "Endpoints", FakeEndpoints):
                with patch.object(sys, "argv", ["run_mmanager.py", *arguments]):
                    cli.main(CURRENT_POLICY)
                with sqlite3.connect(Path(directory) / "state.sqlite") as db:
                    identity = json.loads(db.execute("SELECT value FROM meta WHERE key='identity'").fetchone()[0])
                self.assertEqual(identity["limits"]["answers"], 1)
                self.assertEqual(identity["refine_retrieval"], "memory-first")
                resumed = self.args(directory, "--input", str(source), "--max-answers", "1")
                with patch.object(sys, "argv", ["run_mmanager.py", *resumed]), self.assertRaisesRegex(
                        ValueError, "different stream or model configuration"):
                    cli.main(CURRENT_POLICY)


if __name__ == "__main__":
    unittest.main()
