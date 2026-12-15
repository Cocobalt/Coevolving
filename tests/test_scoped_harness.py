"""Executable checks for per-change authority, reversible evidence and true delivery."""
import json
import unittest

from jsonschema import Draft202012Validator
from test_feedback_strategy_foundations import Counter, embeddings, ScriptedChat
from continual_harness import MManager, Store, Feedback
from continual_harness.runtime import Reply
from continual_harness.storage import compact


def rule(quote, name, field="unit", intent="requirement", text="Use cm"):
    return dict(quote=quote, object=name, value="", scope="case", field=field, intent=intent,
                condition="Measurements for "+name, content=text)


class Scoped(unittest.TestCase):
    def setUp(self):
        self.bank=Store(":memory:", Counter(), embeddings)
        self.addCleanup(self.bank.db.close)

    def ingest(self, key, changes, decide, project="p"):
        quotes=" ".join(c["quote"] for c in changes)
        def reconcile(msg,schema):
            visible=json.loads(msg[1]["content"])
            return {"edits":decide(visible,schema)}
        chat=ScriptedChat([lambda *_:{"changes":changes},reconcile])
        h=MManager(self.bank,chat,None,Counter(),base_harness="scoped_tf",scope_keys={"project":project})
        result=h.ingest_dialog(key,[dict(role="user",content="Check dimensions"),
            dict(role="assistant",content="Earlier reply"),dict(role="user",content=quotes)],
            initial_count=1,feedback_protocol="explicit")
        t=json.loads(self.bank.resolve(result["decisions"][0]["ref"])["text"])
        self.assertEqual(t["status"],"accepted",t.get("reason"))
        return t

    def seed(self):
        self.ingest("original",[rule("Use cm for table A","table A"),rule("Use cm for table B","table B")],
                    lambda *_:[dict(change=k,op="add") for k in ("c1","c2")])

    def test_edits_are_local_and_support_can_be_withdrawn(self):
        self.seed()
        first = self.bank.resolve("m1@1")["sources"][0]
        self.assertEqual(self.bank.tasks_for_feedback(first), ["m1@1"])
        self.assertEqual(self.bank.tasks_for_feedback(first.split(":")[0]), ["m1@1","m2@1"])
        def change(args,schema):
            self.assertEqual(args["allowed_targets"], {"c1":["m2@1"],"c2":["m1@1"]})
            row=dict(change="c1",op="update",ref="m2@1",mode="extend",content="Use cm, include tolerance")
            for bad in (dict(row,ref="m1@1"), dict(row,prior_sources=["m1@1"])):
                self.assertFalse(Draft202012Validator(schema).is_valid({"edits":[bad]}))
            return [row]
        t=self.ingest("correction",[rule("For table B include tolerance","table B",intent="correction"),
                                     rule("Confirm cm for table A","table A")],change)
        self.assertEqual(t["changed"],["m2@2"])
        old,cur=self.bank.resolve("m2@1"),self.bank.resolve("m2@2")
        self.assertEqual(cur["condition"],old["condition"])
        removed=cur["sources"][0]
        self.assertIn("m2@2",self.bank.tasks_for_feedback(removed))
        self.assertTrue(self.bank.resolve("m1@1")["active"])
        t=self.ingest("remove",[rule("Withdraw the tolerance citation for table B","table B",
                                   intent="withdraw_source")],
                      lambda *_:[dict(change="c1",op="withdraw",ref="m2@2",source=removed)])
        new=self.bank.resolve("m2@3")
        self.assertEqual(new["content"],cur["content"])
        self.assertEqual(new["sources"],old["sources"])
        self.assertFalse(self.bank.tasks_for_feedback(removed))
        self.assertFalse(self.bank.tasks_for_feedback(t["trigger"]))
        self.assertIn("m2@3",self.bank.tasks_for_feedback(old["sources"][0]))
        self.assertTrue(self.bank.resolve(removed)["text"])
        def cross_project(args,_):
            self.assertEqual(args["allowed_targets"],{"c1":[]})
            return []
        self.ingest("other",[rule("Use m for table A","table A",intent="correction")],cross_project,"foreign")

    def test_qualifier_and_correction_are_per_change(self):
        general = dict(rule("From now on use cm instead of inches in reports.", ""), scope="logical")
        local = dict(rule("Include the date here.", "", field="date", text="Include date"), scope="logical")
        def check(payload, _):
            first, second = (payload["changes"][k] for k in ("c1", "c2"))
            self.assertEqual((first["scope"], first["intent"]), ("logical", "correction"))
            self.assertEqual((second["scope"], second["intent"]), ("case", "requirement"))
            self.assertTrue(second["binding"]["local"])
            self.assertEqual(self.bank.resolve(second["support"])["text"], local["quote"])
            return [dict(change="c2", op="add")]
        self.ingest("mixed", [general, local], check)

    def test_scoped_ids_and_actual_terminal_feedback(self):
        self.seed()
        self.bank.event("paper","source","corpus","Ruler scale")
        def plan(*_):
            return dict(excluded=[],needs=["units"],case_query="table",rule_query="dimensions")
        def choose(messages,schema):
            payload=json.loads(messages[1]["content"])
            labels=payload["selectable"]
            self.assertFalse(Draft202012Validator(schema).is_valid({"refs":["m1@1"]}))
            return {"refs":[k for k,v in labels.items() if k.startswith("M") or
                            self.bank.resolve(v).get("kind")=="corpus"]}
        def answer(messages,limit):
            string=compact(messages)
            for value in ("Ruler scale","table A","table B","m1@1","m2@1"):
                self.assertIn(value,string)
            self.assertNotIn("applicability",string)
            return Reply("Done",30,1,"stop")
        h=MManager(self.bank,ScriptedChat([plan,choose]),answer,Counter(),base_harness="scoped_tf",
                   scope_keys={"project":"p"})
        result=h.serve("new",[dict(role="user",content="Compare table A and table B.")],
                       lambda _:Feedback("Try again.",("dislike",),False,terminated=True),max_tokens=4)
        self.assertEqual(len(result["answers"]),1)
        self.assertTrue(result["answers"][0]["feedback"]["terminated"])
        prepare,refine=[json.loads(self.bank.resolve(d["ref"])["text"]) for d in result["decisions"]]
        self.assertEqual(prepare["delivered_versions"],["m1@1","m2@1"])
        self.assertEqual(refine["outcome"],"no_supported_change")
        self.assertFalse(refine["changed"])
        self.assertTrue(self.bank.feedback_case(refine["trigger"]))

    def test_no_reverse_promotion_or_reference_drift(self):
        MManager(self.bank,None,None,Counter(),base_harness="scoped_tf")
        self.bank.event("doc","source","corpus","Reference for table A")
        before=self.bank.search_references("table A")
        self.seed()
        for i in range(22):
            self.bank.event(str(i),"user","request","table A")
        self.assertEqual(self.bank.search_references("table A"),before)
        self.assertTrue(all(self.bank.resolve(r["ref"])["kind"]!="corpus" for r in
            self.bank.search_archive("table",interactions_only=True) if r["kind"]=="source"))
