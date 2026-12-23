"""One method, an independent service case and a later value decision through real SQLite."""
import json
import unittest

from test_feedback_strategy_foundations import Counter, ScriptedChat, embeddings
from test_feedback_policies import decisions, lookup
from continual_harness import Feedback, Limits, MManager, Reply, Store
from continual_harness.base_harness import FEEDBACK
from continual_harness.storage import compact


class FeedbackUtility(unittest.TestCase):
    def test_feedback_on_a_delivered_check_informs_the_next_decision(self):
        self.exercise()

    def test_revision_can_change_an_initial_include_with_a_feedback_quote(self):
        self.exercise(quote="unit reminder was distracting")

    def test_revision_cannot_cite_the_shown_question_as_user_feedback(self):
        self.exercise(quote="Are the depth units clear?", expect_include=True)

    def test_operation_uses_an_independent_case_even_when_the_method_was_not_delivered(self):
        self.exercise(operation=True, expect_include=True)

    def exercise(self, *, quote=None, expect_include=False, operation=False):
        revision = quote is not None
        initial = dict(difference="The unit could be missing.", decision="include")
        store = Store(":memory:", Counter(), embeddings)
        self.addCleanup(store.db.close)
        feedback = ["Name the units for the height.", "Show the units for the width.",
                    "For estimates the unit reminder was distracting.", "Thanks for the concise result."]
        if operation:
            feedback[2] = 'What unit does "depth" use?'
        checks = ["Are the depth units clear?", "Are the length units clear?"]

        def interpret(messages, schema):
            self.assertIn(feedback[i], messages[-1]["content"])
            return dict(changes=[] if i == 3 else [
                dict(finding=feedback[i], passage="F1", scope="current", directive="none")])

        def keep(messages, schema):
            return decisions(schema, dict(retain="", edits=[]))

        def induce(messages, schema):
            page = json.loads(messages[-1]["content"])
            self.assertCountEqual([c["feedback"] for c in page["cases"].values()], feedback[:2])
            method = dict(basis=page["group"], target="method", op="add",
                          condition="Reports of measurements", content="Check the displayed units.",
                          support={e: "supports" for e in page["cases"]})
            return decisions(schema, dict(retain="Both ask for units.", edits=[method]))

        def select(messages, schema):
            return dict(check="Measurement report", choose={ref: dict(action="apply", question=checks[i-2])})

        def assessment(messages):
            page = messages[-1]["content"]
            data = json.loads(page)
            self.assertEqual(data["checks"], {ref: checks[i-2]})
            self.assertNotIn(f"Answer-{i}", page)
            for unseen in feedback[i:]:
                self.assertNotIn(unseen, page)
            return data

        def check_history(data):
            past, = data["history"]
            self.assertEqual(past["prompt"], "Report the estimated depth.")
            if operation:
                self.assertNotIn("shown", past)
            else:
                self.assertEqual(past["shown"], {ref: checks[0]})
            self.assertEqual(past["reply"], "Answer-2")
            self.assertEqual(past["feedback"], feedback[2])

        def utility(messages, schema):
            data = assessment(messages)
            if i == 2 or revision:
                self.assertEqual(data["history"], [])
                self.assertNotIn(feedback[2], compact(data))
                if operation:
                    return dict(difference="No additional help expected.", decision="omit")
                return initial
            check_history(data)
            if operation:
                return dict(difference="A similar estimate needed units.", decision="include")
            return dict(difference="The last estimate needed no reminder.", decision="omit")

        def revise(messages, schema):
            data = assessment(messages)
            self.assertEqual(data["initial"], initial)
            self.assertIn(task[0]["content"], compact(data["task"]))
            check_history(data)
            return dict(decision="change", evidence="H1", quote=quote,
                        reason="The previous estimate did not benefit from the reminder.")

        actors = []

        def actor(messages, limit):
            actors.append(messages)
            return Reply(f"Answer-{i}", 1, 1, "stop")

        chat = ScriptedChat([interpret, keep, interpret, keep, induce,
                             lookup, select, utility, interpret, keep,
                             lookup, select, utility, *([revise] if revision else []), interpret])
        review = dict(feedback_review="operation") if operation else dict(context_value=True, feedback_revision=revision)
        h = MManager(store, chat, actor, Counter(), base_harness=FEEDBACK, limits=Limits(feedback_batch=2),
                     actor_rendering="project", **review)
        for i, dimension in enumerate(("height", "width", "depth", "length")):
            h.bind_task(dimension)
            task = [dict(role="user", content=f"Report the estimated {dimension}.")]
            result = h.serve(dimension, task, lambda _: Feedback(feedback[i], terminated=True), max_tokens=32)
            prep, update = [json.loads(store.resolve(d["ref"])["text"]) for d in result["decisions"]]
            protocol = "feedback_revision_v8_2" if revision else "feedback_utility_v8_1"
            if operation:
                protocol = "feedback_operation_v8_3"
            self.assertEqual(prep["evolution_protocol"], protocol)
            self.assertEqual(update["status"], "accepted")
            if i == 1:
                ref, = update["changed"]
                self.assertEqual(len(store.resolve(ref)["sources"]), 2)
            if i >= 2:
                tools = ["route", "select", "utility"]
                if revision and i == 3:
                    tools.append("revise")
                self.assertEqual([s["tool"] for s in prep["steps"] if "output" in s],
                                 tools)
            if i == 2:
                prior_feedback = result["answers"][0]["feedback"]["ref"]
                self.assertEqual(prep["utility"]["feedback"], [])
                if operation:
                    self.assertEqual(actors[-1], task)
                    self.assertFalse(prep["delivered_versions"])
                    row, = store.db.execute("SELECT proofs FROM learning_cases WHERE feedback=?",
                                            (int(prior_feedback[1:]),))
                    prior_feedback, = json.loads(row[0])
                    continue
                self.assertEqual(prep["method_projections"], {ref: checks[0]})
                self.assertIn(checks[0], compact(actors[-1]))
            if i == 3:
                self.assertEqual(prep["utility"]["feedback"], [prior_feedback])
                self.assertEqual(prep["utility"]["decision"], "include" if expect_include else "omit")
                if revision:
                    self.assertEqual(prep["utility"]["initial"], initial)
                    self.assertEqual(prep["utility"]["revision"]["status"],
                                     "unverified" if expect_include else "changed")
                if expect_include:
                    self.assertEqual(prep["method_projections"], {ref: checks[1]})
                    self.assertIn(checks[1], compact(actors[-1]))
                else:
                    self.assertEqual(prep["utility"]["proposed_checks"], {ref: checks[1]})
                    self.assertEqual(actors[-1], task)
                    self.assertFalse(prep["delivered_versions"])
                    self.assertFalse(prep.get("method_projections"))
        self.assertEqual(len(actors), 4)
        self.assertFalse(chat.callbacks)
        outcomes = [x["text"] for x in store.feedback_for_memory(store.resolve(ref)) if not x["cited"]]
        if operation:
            self.assertEqual(outcomes, [feedback[3]])
        else:
            self.assertEqual(outcomes, feedback[2:] if expect_include else [feedback[2]])
