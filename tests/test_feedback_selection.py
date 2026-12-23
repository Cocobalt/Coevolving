"""Check method identity and attribution across one real Prepare and Update."""
import json
import unittest

from test_feedback_strategy_foundations import Counter, ScriptedChat, embeddings
from continual_harness import Feedback, MManager, Reply, Store
from continual_harness.base_harness import FEEDBACK
from continual_harness.storage import compact


class FeedbackSelection(unittest.TestCase):
    def test_feedback_sees_exact_projection_and_original_version(self):
        store = Store(":memory:", Counter(), embeddings)
        self.addCleanup(store.db.close)
        note = "Are the units comparable?"
        old = "Use the specified units, preserving the precision of each instrument."

        def route(messages, schema):
            return dict(need="Compare two measurements", verdict={ref: "open"})

        def select(messages, schema):
            return dict(check="Different units", choose={ref: dict(action="apply", question=note)})

        def actor(messages, limit):
            self.assertIn(note, compact(messages))
            self.assertNotIn(old, compact(messages))
            return Reply("Equal.", 1, 1, "stop")

        def interpret(messages, schema):
            header = messages[-1]["content"].split("\nUSER FEEDBACK\n")[0]
            actual = json.loads(header.removeprefix("Request and answer: "))["actual_selection"]
            self.assertEqual(actual["task"][ref]["delivered_text"], note)
            self.assertEqual(actual["task"][ref]["content"], old)
            return dict(changes=[])

        chat = ScriptedChat([route, select, interpret])
        harness = MManager(store, chat, actor, Counter(), base_harness=FEEDBACK, actor_rendering="project")
        source = store.event("prior", "user", "feedback", compact(dict(text="Check units.")))
        ref, = store.patch([dict(condition="Compare measurements", content=old, sources=[source],
                                 binding=dict(scope="logical", keys={}))],
                           [], lambda _: None, 4096, scoped="compact")
        harness.bind_task("comparison")
        result = harness.serve("comparison", [dict(role="user", content="Compare 1 m and 100 cm.")],
                               lambda _: Feedback("Thanks.", terminated=True), max_tokens=32)
        self.assertFalse(chat.callbacks)
        prep = json.loads(store.resolve(result["decisions"][0]["ref"])["text"])
        self.assertEqual(prep["method_projections"], {ref: note})
        self.assertEqual(prep["evolution_protocol"], "feedback_project_v8")
        self.assertEqual(prep["usage"]["manager_calls"], 2)

    def test_one_method_variant_and_separate_lookup_and_selection(self):
        store = Store(":memory:", Counter(), embeddings)
        self.addCleanup(store.db.close)
        operation = "Give measurements in cm."

        def route(messages, schema):
            page = json.loads(messages[-1]["content"])
            self.assertEqual(page["catalog"], {
                broad: dict(condition="Reports", avoid="Exports"),
                narrow: dict(condition="Lab reports", avoid="Raw logs")})
            self.assertNotIn(operation, compact(page))
            self.assertCountEqual(page["policies"], [lookup, selection])
            return dict(need="Find units.", verdict={broad: "open", narrow: "open"}, adopted=[lookup])

        def select(messages, schema):
            page = json.loads(messages[-1]["content"].split("\nCURRENT TASK\n")[0])
            (key, refs), = page["alternatives"].items()
            self.assertCountEqual(refs, [broad, narrow])
            self.assertEqual(page["rules"][narrow]["avoid"], "Raw logs")
            choices = schema["properties"]["choose"]["properties"]
            self.assertEqual(set(choices), {key, lookup, selection})
            return dict(check="Use lab units.", choose={
                key: f"keep {narrow}", lookup: "skip", selection: "use"})

        def actor(messages, limit):
            body = compact(messages)
            self.assertEqual(body.count(operation), 1)
            self.assertIn("optional check", body)
            self.assertIn("Lab reports", body)
            self.assertIn("Raw logs", body)
            self.assertNotIn("Exports", body)
            self.assertNotIn("PRIVATE", body)
            return Reply("2 cm.", 1, 1, "stop")

        def interpret(messages, schema):
            header = messages[-1]["content"].split("\nUSER FEEDBACK\n")[0]
            receipt = json.loads(header.removeprefix("Request and answer: "))["actual_selection"]
            self.assertEqual(receipt["memory_route"], dict(choice="lookup", adopted=[lookup]))
            self.assertEqual(receipt["context_policy_adopted"], [selection])
            self.assertTrue(receipt["task"][narrow]["delivered"])
            return dict(changes=[])

        chat = ScriptedChat([route, select, interpret])
        harness = MManager(store, chat, actor, Counter(), base_harness=FEEDBACK, actor_rendering="method-checks")
        source = store.event("prior", "user", "feedback", compact(dict(text="Check units.")))
        base = dict(sources=[source], binding=dict(scope="logical", keys={}))
        broad, narrow, lookup, selection = store.patch([
            dict(**base, condition="Reports", content=operation, avoid="Exports"),
            dict(**base, condition="Lab reports", content=operation, avoid="Raw logs"),
            dict(**base, condition="Reports", target="context_policy", content="PRIVATE check conventions."),
            dict(**base, condition="Reports", target="context_policy", content="PRIVATE preserve units."),
        ], [], lambda _: None, 4096, scoped="compact")
        harness.bind_task("lab")
        result = harness.serve("lab", [dict(role="user", content="Lab reports for a 20 mm specimen.")],
                               lambda _: Feedback("Thanks.", terminated=True), max_tokens=32)
        self.assertFalse(chat.callbacks)
        prep = json.loads(store.resolve(result["decisions"][0]["ref"])["text"])
        self.assertEqual(prep["selection_methods"], [narrow])
        self.assertCountEqual(prep["policy_adopted"], [lookup, selection])
