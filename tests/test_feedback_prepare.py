"""Turn-by-turn Prepare with scripted selection and the real serving path."""
import json
import unittest

from test_feedback_strategy_foundations import Counter, ScriptedChat, embeddings
from continual_harness import Limits, MManager, Reply, Store
from continual_harness.base_harness import FEEDBACK
from continual_harness.storage import compact


def msg(role, text):
    return dict(role=role, content=text)


def page(messages):
    candidates, task = messages[-1]["content"].split("\nCURRENT TASK\n")
    return json.loads(candidates), task


def selection(schema, keep=(), guide=()):
    votes = {k:"keep" if k in keep else "guide" if k in guide else "skip"
             for k in schema["properties"]["choose"]["properties"]}
    return dict(check="Use matching evidence", choose=votes)


def lookup(messages, schema):
    return dict(need="Look for surcharges.", verdict={ref:"open" for ref in schema["properties"]["verdict"]["properties"]})


class FeedbackPrepare(unittest.TestCase):
    def setUp(self):
        self.store = Store(":memory:", Counter(), embeddings)
        self.addCleanup(self.store.db.close)
        self.seen, self.checked = [], []
        self.history = [msg("system", "Use the supplied facts."),
                        msg("user", "Venue: Hill Hall."), msg("assistant", "Venue noted."),
                        msg("user", "Budget: 800 EUR."), msg("assistant", "Budget noted.")]

    def harness(self, chat, limits=Limits()):
        def actor(messages, limit):
            self.seen.append(messages)
            return Reply("Done", 10, 1, "stop")
        def fits(messages, limit):
            self.checked.append(messages)
            return True
        actor.fits_context = fits
        return MManager(self.store, chat, actor, Counter(), base_harness=FEEDBACK, limits=limits)

    def test_reselect_from_original_dialog_each_turn(self):
        def choose(messages, schema):
            data, task = page(messages)
            wanted = "800 EUR" if "cost" in task else "Hill Hall"
            key, = [k for k, row in data["turns"].items() if wanted in row["text"]]
            return selection(schema, [key])
        h = self.harness(ScriptedChat([choose, choose]))
        first = self.history + [msg("user", "What is the cost limit?")]
        result = h.serve("first", first, max_tokens=32)
        self.assertEqual(result["dialog"][:-1], first)
        archived = self.store.db.execute(
            "SELECT role, body FROM events WHERE request='first' AND kind='request' ORDER BY id")
        self.assertEqual([msg(role, text) for role, text in archived], first)
        self.assertEqual(self.checked[-1], self.seen[0])
        self.assertIn("800 EUR", compact(self.seen[0]))
        self.assertNotIn("Hill Hall", compact(self.seen[0]))
        self.assertEqual(self.seen[0][0], first[0])
        self.assertEqual(self.seen[0][-1], first[-1])
        second = result["dialog"] + [msg("user", "Where is the meeting?")]
        h.serve("second", second, max_tokens=32)
        self.assertEqual(len(self.seen), 2)
        self.assertIn("Hill Hall", compact(self.seen[1]))
        self.assertNotIn("800 EUR", compact(self.seen[1]))

    def test_tool_exchange_and_latest_request_remain_intact(self):
        tool = [msg("user", "Look up capacity."), msg("assistant", "Call room lookup."),
                msg("tool", "Capacity 24."), msg("assistant", "Lookup done."),
                msg("user", "Can we seat 20?")]
        h = self.harness(ScriptedChat([lambda _,schema: selection(schema)]))
        r = h.serve("lookup", self.history + tool, max_tokens=32, frozen=True)
        self.assertEqual(r["messages"][-len(tool):], tool)
        self.assertEqual(r["messages"][0], self.history[0])

    def test_unseen_history_survives_a_tight_read_budget(self):
        def choose(messages, schema):
            data, _ = page(messages)
            self.assertEqual(len(data["turns"]), 1)
            return selection(schema)
        h = self.harness(ScriptedChat([choose]), Limits(read=65))
        prompt = self.history + [msg("user", "Summarize the plan.")]
        r = h.serve("limited", prompt, max_tokens=32, frozen=True)
        self.assertEqual(r["messages"], self.history[:-1] + prompt[-1:])
        trace, = r["manager_trace"]
        self.assertLessEqual(trace["usage"]["read_tokens"], 65)
        self.assertEqual(len(trace["omitted_history"]), 1)

    def test_reference_selection_without_memory_after_history_shortening(self):
        def choose(messages, schema):
            data, _ = page(messages)
            self.assertFalse(data["rules"])
            return selection(schema, ["R1"])
        h = self.harness(ScriptedChat([choose]))
        self.store.event("evidence", "source", "corpus", "Weekend fee EUR 40.")
        h.actor.fits_context = lambda msgs, _: "old text" not in compact(msgs)
        prompt = [msg("user", "old text"), msg("assistant", "OK"), msg("user", "Weekend fee?")]
        r = h.serve("shorter", prompt, max_tokens=32, frozen=True)
        self.assertIn("EUR 40", compact(r["messages"]))
        self.assertNotIn("old text", compact(r["messages"]))
        self.assertEqual(r["messages"][-1], prompt[-1])

    def test_method_guides_selection_without_copying_it_to_actor(self):
        def choose(messages, schema):
            data, _ = page(messages)
            self.assertIn(method, data["rules"])
            ref, = [k for k, row in data["references"].items() if "EUR 40" in row["text"]]
            return selection(schema, [ref], [method])
        h = self.harness(ScriptedChat([lookup, choose]))
        source = self.store.event("old", "user", "feedback", compact(dict(text="Check fees.")))
        method, = self.store.patch([dict(condition="Events", content="Check surcharges.",
                                         sources=[source], binding=dict(scope="logical", keys={}))],
                                   [], lambda _: None, 4096, scoped="compact")
        self.store.event("fees", "source", "corpus", "Weekend fee EUR 40.")
        self.store.event("other", "source", "corpus", "Menu available online.")
        r = h.serve("event", [msg("user", "Weekend fee for events?")], max_tokens=32, frozen=True)
        self.assertEqual(self.checked[-1], self.seen[0])
        self.assertIn("EUR 40", compact(r["messages"]))
        self.assertNotIn("Menu available", compact(r["messages"]))
        self.assertNotIn("Check surcharges", compact(r["messages"]))
        self.assertNotIn("optional check", compact(r["messages"]))
        trace, = r["manager_trace"]
        self.assertEqual(trace["selection_methods"], [method])
        self.assertEqual(trace["delivered_versions"], [])
        source_ref, = trace["method_uses"][0]["grounds"]
        self.assertEqual(self.store.resolve(source_ref)["text"], "Weekend fee EUR 40.")

    def test_route_can_skip_and_adopt_without_opening_or_selecting(self):
        h = self.harness(ScriptedChat([lambda *a: skip(*a)]))
        source = self.store.event("prior", "user", "feedback", compact(dict(text="Observe scope.")))
        method, policy = self.store.patch([
            dict(target=target, condition="Reports", content=content,
                 sources=[source], binding=dict(scope="logical", keys={}))
            for target, content in (("task", "Look for cost overruns."),
                                    ("context_policy", "Use the supplied text alone for transcription."))],
            [], lambda _: None, 4096, scoped="compact")
        def skip(messages, schema):
            self.assertNotIn("overruns", messages[-1]["content"])
            route = json.loads(messages[-1]["content"])
            self.assertEqual(route["catalog"], {method: {"condition":"Reports"}})
            self.assertFalse(route["same_item_available"])
            self.assertIn(policy, route["policies"])
            fields = schema["properties"]
            self.assertEqual(set(fields), {"need", "verdict", "adopted"})
            self.assertCountEqual(fields["verdict"]["properties"][method]["enum"], ["open", "skip"])
            return dict(need="Use the title directly.", verdict={method:"skip"}, adopted=[policy])
        prompt = [msg("user", "Transcribe the report title: Meeting Room.")]
        r = h.serve("copy", prompt, max_tokens=32, frozen=True)
        self.assertEqual(r["messages"], prompt)
        trace, = r["manager_trace"]
        self.assertEqual(trace["memory_route"]["status"], "decided")
        self.assertEqual(trace["memory_route"]["choice"], "skip")
        self.assertEqual(trace["policy_adopted"], [policy])
        self.assertEqual(trace["route_catalog"], [method])
        self.assertEqual(trace["candidate_versions"], [method])
        self.assertFalse(trace["read_versions"])
        self.assertFalse(trace["delivered_versions"])
        self.assertEqual([s["tool"] for s in trace["steps"]
                          if s.get("target") in ("task", "interaction")], ["search"])
        # The same route must still let the selector use reference and dialogue evidence.
        self.store.event("fees", "source", "corpus", "Weekend fee EUR 40.")
        h = self.harness(ScriptedChat([skip, lambda _, s: selection(s, ["R1"])]))
        r = h.serve("copy-with-source", self.history + prompt, max_tokens=32, frozen=True)
        self.assertIn("Weekend fee EUR 40.", compact(r["messages"]))
        self.assertNotIn("Hill Hall", compact(r["messages"]))
        self.assertEqual(r["manager_trace"][0]["policy_adopted"], [policy])

    def test_route_queries_authorized_directory_with_system_and_user_instructions(self):
        def route(messages, schema):
            data = json.loads(messages[-1]["content"])
            self.assertTrue(data["preview"])
            self.assertEqual(data["catalog"], {allowed: {"condition":"mine"}})
            self.assertNotIn("Private details", compact(data))
            return dict(need="Use current material.", verdict={allowed:"skip"})
        def orient(messages, schema):
            self.assertNotIn("catalog", json.loads(messages[-1]["content"]))
            self.assertEqual(set(schema["properties"]), {"need", "material"})
            return dict(need="Read", material={k:"evidence" for k in schema["properties"]["material"]["properties"]})
        def check(messages, schema):
            return dict(check="Keep", material={k:"keep" for k in schema["properties"]["material"]["properties"]})
        from unittest.mock import patch
        h = self.harness(ScriptedChat([route, orient, check]))
        source = self.store.event("prior", "user", "feedback", compact(dict(text="Source.")))
        allowed, hidden = self.store.patch([
            dict(condition=scope, content="Private details", sources=[source],
                 binding=dict(scope="case", keys={"task_object":scope})) for scope in ("mine","other")],
            [], lambda _: None, 4096, scoped="compact")
        prompt = [msg("system", "Budget rule " + "s"*600 + " in EUR"),
                  msg("user", "Project " + "u"*600 + " closing date")]
        h.bind_task("mine")
        with patch.object(self.store, "search", wraps=self.store.search) as search:
            r = h.serve("bounded", prompt, max_tokens=32, frozen=True)
        search.assert_called_once()
        query = search.call_args.args[0]
        for phrase in ("Budget rule", "in EUR", "Project", "closing date"):
            self.assertIn(phrase, query)
        self.assertLess(len(query), sum(len(x["content"]) for x in prompt))
        self.assertNotIn(hidden, r["manager_trace"][0]["candidate_versions"])
        self.assertEqual(r["messages"], prompt)

    def test_same_item_history_is_advertised_without_exposing_its_content(self):
        def route(messages, schema):
            data = json.loads(messages[-1]["content"])
            self.assertTrue(data["same_item_available"])
            self.assertFalse(data["catalog"])
            for private in ("Old question", "Old answer", text):
                self.assertNotIn(private, compact(data))
            self.assertEqual(set(schema["properties"]), {"need", "history"})
            return dict(need="Read the previous correction.", history="open")
        def choose(messages, schema):
            data, _ = page(messages)
            self.assertEqual(data["cases"][ref]["feedback"], text)
            return selection(schema, [ref])
        h = self.harness(ScriptedChat([route, choose]))
        user = self.store.event("old", "user", "request", "Old question")
        answer = self.store.event("old", "assistant", "answer", "Old answer")
        self.store.bind_answer_inputs(answer, [user], "explicit")
        text = "Include the surcharge."
        body = compact(dict(text=text, actions=[]))
        ref = self.store.event("old", "user", "feedback", body, reply_to=answer)
        start = body.index(text)
        self.store.index_learning_case(ref, text, [f"{ref}:{start}-{start+len(text)}"], {}, "same", "material")
        h.bind_task("same")
        prompt = [msg("user", "Review the cost.")]
        result = h.serve("retry", prompt, max_tokens=32, frozen=True)
        self.assertIn(text, compact(result["messages"]))
        self.assertEqual(result["manager_trace"][0]["memory_route"]["choice"], "lookup")
        h.bind_task("different")
        other = h.serve("new", prompt, max_tokens=32, frozen=True)
        self.assertFalse(other["manager_trace"][0]["same_item_available"])
        self.assertEqual(other["messages"], prompt)

    def test_singleton_exclusion_has_one_binding_verdict(self):
        shown = {}
        def route(messages, schema):
            data = json.loads(messages[-1]["content"])
            data.pop("budget")
            shown.update(data)
            self.assertEqual(data["catalog"][method], dict(condition="Summaries", avoid="Single field extraction"))
            self.assertEqual(set(schema["properties"]), {"need", "verdict"})
            self.assertCountEqual(schema["properties"]["verdict"]["properties"][method]["enum"],
                                  ["open", "skip", "hit", "uncertain"])
            return dict(need="Extract one field.", verdict={method: "hit"})
        h = self.harness(ScriptedChat([route]))
        source = self.store.event("prior", "user", "feedback", compact(dict(text="Preserve exceptions.")))
        method, = self.store.patch([dict(condition="Summaries", content="Repeat exceptions.",
                                         avoid="Single field extraction", sources=[source],
                                         binding=dict(scope="logical", keys={}))],
                                    [], lambda _: None, 4096, scoped="compact")
        prompt = [msg("user", "Return only the number of seats from the summary.")]
        r = h.serve("limit", prompt, max_tokens=32, frozen=True)
        self.assertEqual(r["messages"], prompt)
        trace, = r["manager_trace"]
        self.assertEqual(trace["candidate_versions"], [method])
        self.assertEqual(trace["route_catalog"], [method])
        self.assertEqual(trace["memory_route"]["choice"], "skip")
        self.assertEqual(trace["orientation"]["avoid"], {method: "hit"})
        self.assertEqual([s["tool"] for s in trace["steps"] if s.get("target")=="task"], ["search"])
        self.assertEqual(trace["usage"]["read_tokens"], len(compact(shown)))
        self.assertFalse(trace["selection_methods"])
        self.assertFalse(trace["read_versions"])
        self.assertFalse(trace["delivered_versions"])

    def test_no_output_budget_or_truncated_selection_keeps_original(self):
        prompt = self.history + [msg("user", "Summarize the plan.")]
        def truncated(*args, **kwargs):
            return Reply('{"refs":[', 10, 3, "length")
        for chat, limits in [(ScriptedChat([]), Limits(output=0)), (truncated, Limits())]:
            h = self.harness(chat, limits)
            r = h.serve("safe", prompt, max_tokens=32, frozen=True)
            self.assertEqual(r["messages"], prompt)

    def test_current_material_requires_agreement_and_preserves_archive(self):
        text = "".join(c * 128 for c in "ABCDE")
        prompt = [msg("user", text)]
        def orient(messages, schema):
            return dict(need="Find evidence.", material=dict(U1="unrelated", U2="evidence", U3="uncertain"))
        def review(messages, schema):
            self.assertNotIn("unrelated", messages[-1]["content"])
            return dict(check="Review passages.", material=dict(U1="drop", U2="drop", U3="drop"))
        h = self.harness(ScriptedChat([orient, review]))
        result = h.serve("current", prompt, max_tokens=32)
        after = self.seen[-1][-1]["content"]
        self.assertNotIn("B"*128, after)
        self.assertIn("A"*128, after)
        self.assertIn("C"*128+"D"*128+"E"*128, after)
        self.assertEqual(result["dialog"][0], prompt[0])
        trace = json.loads(self.store.resolve(result["decisions"][0]["ref"])["text"])
        cut, = trace["omitted_material"]
        self.assertEqual(self.store.resolve(cut)["text"], "B"*128)
        self.assertLessEqual(trace["usage"]["read_tokens"], h.limits.read)
        replies = iter([orient(None, None), dict(check="Incomplete.", material=dict(U1="drop"))])
        def incomplete(*args, **kwargs):
            return Reply(compact(next(replies)), 30, 15, "stop")
        safe = self.harness(incomplete).serve("failed", prompt, frozen=True, max_tokens=32)
        self.assertEqual(safe["messages"], prompt)
