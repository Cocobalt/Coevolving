"""Controlled action/readout checks for the feedback-policy lifecycle."""
from pathlib import Path
import json
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_feedback_strategy_foundations import Counter, embeddings
from continual_harness import Feedback, MManager, Store
from continual_harness.coevolution import PolicyCycle
from continual_harness.runtime import Reply
from continual_harness.storage import InvalidAction, compact
from jsonschema import Draft202012Validator


def policy(target, operation, sources, **more):
    return dict(target=target, condition="customer ticket", content="Check the recipient before reuse",
                evidence_check="Inspect the current recipient and user correction",
                operation=operation, preserve="Keep account-specific limits local", sources=sources, **more)


class LifecycleChat:
    """Deterministic manager whose actions depend on what was actually loaded."""
    def __init__(self):
        self.inputs = []
        self.commit = None

    def __call__(self, messages, limit, *, response_schema):
        self.inputs.append(messages)
        pieces = messages[1]["content"].splitlines()
        observed = json.loads(pieces[0])
        pages = [json.loads(p) for p in pieces[1:]]
        policies = [row for page in pages if page.get("use") == "stage_policy" for row in page["records"]]
        available = response_schema["properties"]["action"]
        if "anyOf" not in available:
            search = available["properties"]
            action = dict(tool="search", target=search["target"]["const"], query="customer ticket")
        else:
            action = self.commit(observed, policies, pages, available)
            if action["context"]["mode"] == "KEEP":
                flat = action["memory"]
                views = {k:dict(mode="KEEP",evidence=[]) for k in ("task","memory_policy","context_policy")}
                for entry in flat["upserts"]:
                    item = dict(entry)
                    target = item.pop("target")
                    view = views[target]
                    if view["mode"] == "KEEP":
                        view.update(mode="EDIT",upserts=[],retire_ids=[])
                    view["evidence"] = item["sources"]
                    if target != "task":
                        item.pop("sources")
                    view["upserts"].append(item)
                if flat["retire_ids"]:
                    task = views["task"]
                    task.update(mode="EDIT", retire_ids=flat["retire_ids"])
                    task.setdefault("upserts", [])
                    if not task["evidence"]:
                        task["evidence"] = [observed["feedback"]["ref"]]
                action = {**action,"memory":views}
        result = {"action": action}
        Draft202012Validator(response_schema).validate(result)
        text = compact(result)
        return Reply(text, 25, len(text), "stop")


def choose(*, prepare=False, items=None, edits=None, retire=None, uses=None):
    return dict(tool="commit", memory=dict(upserts=edits or [], retire_ids=retire or []),
                context=dict(mode="REPLACE",items=items or []) if prepare else dict(mode="KEEP"),
                adopted_policies=uses or [])


def judgments(reason="Needed for this ticket", *, support="supported", use="useful"):
    return dict(source_support=dict(verdict=support,reason="The user's earlier correction gives the scope"),
                current_use=dict(verdict=use,reason=reason))


class LifecycleTests(unittest.TestCase):
    def setUp(self):
        self.counter = Counter()
        self.store = Store(":memory:", self.counter, embeddings)
        self.addCleanup(self.store.db.close)
        self.chat = LifecycleChat()
        self.actor_inputs = []
        def actor(messages, limit):
            self.actor_inputs.append(messages)
            return Reply("Ticket response", 10, 3, "stop")
        self.h = MManager(self.store,self.chat,actor,self.counter, policy_evolution=True)
        self.query = [{"role":"user","content":"Review this customer ticket."}]

    def seed(self):
        def seed_action(ob, policies, pages, schema):
            if "answer" not in ob:
                return choose(prepare=True)
            refs = [ob["feedback"]["ref"],ob["answer"]["ref"]]
            return choose(edits=[dict(target="task",condition="customer ticket",content="Use format B",sources=refs),
                                 policy("memory_policy","update",refs),policy("context_policy","summarize",refs)])
        self.chat.commit = seed_action
        result = self.h.serve("seed",self.query,lambda _: Feedback("Use B for this recipient only.",can_continue=True),
                              max_tokens=80)
        self.assertEqual(len(result["answers"]),1)
        self.assertEqual(self.store.resolve("m2@1")["target"], "memory_policy")
        self.assertEqual(self.store.resolve("m3@1")["target"], "context_policy")

    def test_revise_then_redundantly_retire_is_one_update(self):
        self.seed()
        def revise(ob, *_):
            return choose(edits=[dict(target="task", ref="m1@1", condition="ticket", content="Use C",
                                      sources=[ob["feedback"]["ref"]])], retire=["m1@1"])
        self.chat.commit = revise
        self.h.ingest_dialog("correction", [*self.query, dict(role="assistant", content="B"),
                             dict(role="user", content="Use C.")], initial_count=1)
        row = self.store.db.execute("SELECT body FROM events WHERE request='correction' AND kind='refine'").fetchone()
        self.assertTrue(self.store.resolve("m1@2")["active"])
        self.assertEqual(json.loads(row[0])["actual_operations"], ["update"])

    def test_policy_edit_can_inherit_indirect_evidence_but_cannot_submit_unread_sources(self):
        s = self.store
        with s.transaction():
            old = s.event("old", "user", "feedback", "A private historical source.")
            s.patch([dict(condition="ticket",content="Old rule",sources=[old])],[],lambda _:None,2048)
            ans = s.event("new", "assistant", "recorded_message", "I applied the rule.")
            fb = s.event("new", "user", "feedback", "Withdraw only this rule.", reply_to=ans)
        fragment = f"{fb}:0-13"
        readable = {"m1@1", f"{old}:0-1", fragment, ans}
        ob = dict(feedback=dict(ref=fb, reply_to=ans, text="Withdraw only this rule."), answer=dict(ref=ans))
        cycle = PolicyCycle(self.h.manager, False, ob, {}, {})
        item = policy("memory_policy","retire",[])
        for key in ("target","sources"):
            item.pop(key)
        def submit(citations):
            actions = {key:dict(mode="KEEP",evidence=[]) for key in ("task","context_policy")}
            actions["memory_policy"] = dict(mode="EDIT", evidence=citations, upserts=[item], retire_ids=[])
            return cycle.effective_action({"memory":actions},readable)
        for citations in ([fragment,old], [fb], ["m1@1"]):
            with self.subTest(citations=citations), self.assertRaises(InvalidAction):
                submit(citations)
        action = submit([fragment,"m1@1"])
        self.assertEqual(action["memory"]["upserts"][0]["sources"],[fragment,"m1@1",ans])
        self.assertEqual(cycle.patch(action,readable),["m2@1"])
        self.assertEqual(s.resolve("m2@1")["sources"],[fragment,old,ans])

    def test_loaded_adopted_feedback_revision_and_summary_lineage(self):
        self.seed()
        def act(ob, policies, pages, schema):
            ref=policies[0]["ref"]
            if "answer" not in ob:
                self.assertEqual(ref,"m3@1")
                return choose(prepare=True, items=[dict(text="Use B for this recipient.",sources=["m1@1"],
                    **judgments("Formatting the ticket"))],
                    uses=[dict(ref=ref,checked=["m1@1"],reason="Summarize the relevant limit.")])
            self.assertEqual(ref,"m2@1")
            self.assertEqual(ob["prior_context_policies"],["m3@1"])
            self.assertEqual(ob["delivery_decision"]["lineage"][0]["memory_refs"],["m1@1"])
            self.assertEqual(ob["delivery_decision"]["lineage"][0]["representation"],"summarize")
            refs=[ob["feedback"]["ref"],ob["answer"]["ref"]]
            return choose(edits=[dict(target="task",ref="m1@1",condition="customer ticket",content="Use C",sources=refs),
                                 policy("context_policy","select_source",refs,ref="m3@1")],
                          uses=[dict(ref=ref,checked=refs,reason="Same scope, revise the old task entry.")])
        self.chat.commit = act
        result=self.h.serve("revise",self.query,lambda _:Feedback("Actually, use C."),max_tokens=80)
        self.assertNotIn("Check the recipient before reuse",compact(self.actor_inputs[-1]))
        self.assertIn("Use B for this recipient.",compact(self.actor_inputs[-1]))
        for decision,expected in zip(result["decisions"],["summarize","update"]):
            trace=json.loads(self.store.resolve(decision["ref"])["text"])
            self.assertEqual(trace["status"],"accepted")
            self.assertEqual(trace["policy_alignment"][0]["expected_operation"],expected)
            self.assertTrue(trace["policy_alignment"][0]["matches"])
        self.assertFalse(self.store.resolve("m3@1")["active"])
        self.assertTrue(self.store.resolve("m3@2")["active"])
        self.assertIn(result["answers"][0]["feedback"]["ref"],self.store.resolve("m3@2")["sources"])
        feedback=self.store.feedback_for_memory(self.store.resolve("m1@1"))
        self.assertIn("Actually, use C.",[f["text"] for f in feedback])

    def test_four_arms_keep_task_updates_and_freeze_policy_edits(self):
        self.seed()
        source = self.store.snapshot()
        inputs=[]
        for memory in ("fixed","dynamic"):
            for context in ("fixed","dynamic"):
                with self.subTest(memory=memory,context=context):
                    s=Store.from_snapshot(source,self.counter,embeddings)
                    self.addCleanup(s.db.close)
                    h=MManager(s,self.chat,self.h.actor,self.counter,policy_evolution=True,
                               memory_policy=memory,context_policy=context)
                    def commit(ob, policies, pages, schema):
                        self.assertEqual(policies[0]["ref"],"m2@1")
                        inputs.append((self.chat.inputs[-1][0],self.chat.inputs[-1][1],schema))
                        refs=[ob["feedback"]["ref"],ob["answer"]["ref"]]
                        return choose(edits=[dict(target="task",ref="m1@1",condition="customer ticket",
                                                  content="C",sources=refs),
                                             policy("memory_policy","keep",refs,ref="m2@1"),
                                             policy("context_policy","empty",refs,ref="m3@1")])
                    self.chat.commit=commit
                    h.ingest_dialog("train-2",[*self.query,{"role":"assistant","content":"A"},
                                    {"role":"user","content":"Correct to C."}],initial_count=1)
                    self.assertTrue(s.resolve("m1@2")["active"])
                    self.assertEqual(s.resolve("m2@1")["active"],memory=="fixed")
                    self.assertEqual(s.resolve("m3@1")["active"],context=="fixed")
                    trace=json.loads(s.db.execute("SELECT body FROM events WHERE role='manager' AND "
                                                  "request='train-2' ORDER BY id DESC LIMIT 1").fetchone()[0])
                    wanted={t for t,mode in (("memory_policy",memory),("context_policy",context)) if mode=="fixed"}
                    self.assertEqual(set(trace["frozen_policy_edits"]),wanted)
                    self.assertTrue(all(p["mode"]=="EDIT" for p in trace["proposed_views"].values()))
        self.assertTrue(all(i==inputs[0] for i in inputs))

    def test_delayed_feedback_after_intervening_version_uses_actual_old_answer_and_current_bank(self):
        self.seed()
        def first(ob, policies, pages, schema):
            if "answer" in ob:
                return choose()
            return choose(prepare=True, items=[dict(ref="m1@1",**judgments())])
        self.chat.commit=first
        original=self.h.serve("delay",self.query,max_tokens=80)
        answer=original["answers"][0]["ref"]
        def intermediate(ob, policies, pages, schema):
            self.assertIsNone(ob["delivered_context"])
            self.assertNotIn("delivery_decision", ob)
            return choose(edits=[dict(target="task",ref="m1@1",condition="ticket",content="Newer C",
                                      sources=[ob["feedback"]["ref"]])])
        self.chat.commit=intermediate
        self.h.ingest_dialog("recorded",[*self.query,{"role":"assistant","content":"B"},
                             {"role":"user","content":"Use C here."}],initial_count=1)
        self.assertTrue(self.store.resolve("m1@2")["active"])
        def late(ob, policies, pages, schema):
            self.assertEqual(ob["answer"]["ref"],answer)
            self.assertEqual(ob["feedback"]["reply_to"],answer)
            self.assertIn("m1@1",compact(ob["delivered_context"]))
            options=schema["anyOf"][0]["properties"]["memory"]["properties"]["task"]
            self.assertIn("m1@2",compact(options))
            return choose(edits=[dict(target="task",ref="m1@2",condition="ticket",content="Latest D",
                                      sources=[ob["feedback"]["ref"]])])
        self.chat.commit=late
        with self.assertRaises(ValueError):
            self.h.receive_delayed_feedback("seed",answer,Feedback("Use D."))
        self.assertEqual(len(self.actor_inputs),2)
        result=self.h.receive_delayed_feedback("delay",answer,Feedback("Use D."))
        self.assertEqual(len(self.actor_inputs),2)
        self.assertEqual(result["answers"][0]["feedback"]["arrival"],"delayed")
        self.assertEqual(result["dialog"][-1], {"role": "user", "content": "Use D."})
        self.assertTrue(self.store.resolve("m1@3")["active"])
        calls=len(self.chat.inputs)
        self.assertEqual(self.h.receive_delayed_feedback("delay",answer,Feedback("Use D.")),result)
        self.assertEqual(len(self.chat.inputs),calls)
        with self.assertRaises(ValueError):
            self.h.receive_delayed_feedback("delay",answer,Feedback("Different feedback."))
        with self.assertRaises(ValueError):
            seeded=self.store.db.execute("SELECT result FROM requests WHERE key='seed'").fetchone()[0]
            self.h.receive_delayed_feedback("seed",json.loads(seeded)["answers"][0]["ref"],Feedback("Use D."))

    def test_policy_visibility_and_archival_isolation(self):
        self.seed()
        self.h.manager.visible_policy_targets=frozenset()
        def commit(ob,policies,pages,schema):
            self.assertFalse(policies)
            self.assertNotIn("Check the recipient before reuse",compact(self.chat.inputs[-1]))
            return choose(prepare=True)
        self.chat.commit=commit
        before=self.store.snapshot()
        result=self.h.serve("holdout",self.query,max_tokens=80,frozen=True)
        self.assertEqual(result["manager_trace"][0]["policy_loaded"],[])
        self.assertEqual(self.store.snapshot(),before)

    def test_online_feedback_can_identify_an_omission_and_change_next_prepare(self):
        self.seed()
        def choose_action(ob, policies, pages, schema):
            if "answer" not in ob:
                return choose(prepare=True, items=[dict(ref="m1@1", **judgments(use="unnecessary"))])
            receipt = ob["delivery_decision"]
            self.assertEqual(receipt["status"], "accepted")
            self.assertEqual(receipt["lineage"], [])
            self.assertEqual(receipt["review_count"], 1)
            self.assertEqual(receipt["candidate_reviews"], [dict(sources=["m1@1"], representation="reference",
                source_support="supported", current_use="unnecessary", omitted_for=["current_use"])])
            refs = [ob["feedback"]["ref"], ob["answer"]["ref"]]
            return choose(edits=[policy("context_policy", "select_memory", refs, ref="m3@1")])

        def reply_to_answer(dialog):
            self.assertEqual(dialog[-1], {"role": "assistant", "content": "Ticket response"})
            self.assertNotIn("Use format B", compact(self.actor_inputs[-1]))
            return Feedback("You omitted the applicable format B from this ticket.")

        self.chat.commit = choose_action
        result = self.h.serve("omission", self.query, reply_to_answer, max_tokens=80)
        answer, = result["answers"]
        self.assertEqual(answer["feedback"]["reply_to"], answer["ref"])
        self.assertIn(answer["feedback"]["ref"], self.store.resolve("m3@2")["sources"])
        def apply_revision(ob, policies, pages, schema):
            self.assertEqual(policies[0]["ref"], "m3@2")
            return choose(prepare=True, items=[dict(ref="m1@1", **judgments())],
                          uses=[dict(ref="m3@2", checked=["m1@1"], reason="Check the ticket format.")])
        self.chat.commit = apply_revision
        followup = self.h.serve("new-object", [{"role":"user", "content":"Format another customer ticket."}],
                                max_tokens=80, frozen=True)
        self.assertIn("Use format B", compact(followup["messages"]))
        self.assertEqual(followup["manager_trace"][0]["policy_adopted"], ["m3@2"])

    def test_delivery_uses_both_declared_verdicts_and_indexes_only_delivered_items(self):
        self.seed()
        def prepare(ob, policies, pages, schema):
            self.assertIn("automatically loads", self.chat.inputs[-1][0]["content"])
            ref = schema["anyOf"][0]["properties"]["context"]["properties"]["items"]["items"]["anyOf"][0]["properties"]["ref"]
            raw = next(r for r in ref["anyOf"][0]["enum"] if r.startswith("e"))
            return choose(prepare=True, items=[
                dict(ref="m1@1", **judgments(support="contradicted")),
                dict(ref="m1@1", **judgments()),
                dict(text="Unnecessary note",sources=[raw],**judgments(use="unnecessary")),
                dict(text="A possible note",sources=[raw],**judgments(support="insufficient",use="uncertain")),
                dict(ref=raw,**judgments()), dict(text="Relevant limited summary",sources=["m1@1"],**judgments())])
        self.chat.commit = prepare
        result=self.h.serve("selection",self.query,max_tokens=80,frozen=True)
        trace=result["manager_trace"][0]
        self.assertEqual([r["omitted_for"] for r in trace["delivery_review"]],[
            ["source_support"],["conflicting_judgment"],["current_use"],["source_support","current_use"],[],[]])
        self.assertEqual(len(trace["delivered_items"]),2)
        self.assertEqual([r["representation"] for r in trace["delivery_lineage"]],["select_source","summarize"])
        self.assertNotIn("Unnecessary note",compact(result["messages"]))
        self.assertIn("Relevant limited summary",compact(result["messages"]))
        self.chat.commit=lambda *_:choose(prepare=True,items=[dict(ref="m1@1",**judgments(use="uncertain"))])
        result=self.h.serve("omitted",self.query,max_tokens=80,frozen=True)
        self.assertEqual(result["messages"],self.query)
        self.assertEqual(result["manager_trace"][0]["delivered_items"],[])


if __name__ == "__main__":
    unittest.main()
