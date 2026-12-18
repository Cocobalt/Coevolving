"""Decision contracts on SQLite, using scripted Manager responses."""
import json
import unittest

from test_feedback_strategy_foundations import Counter, ScriptedChat, embeddings
from continual_harness import Feedback, MManager, Store
from continual_harness.runtime import Reply
from continual_harness.storage import compact


class Chain(unittest.TestCase):
    def setUp(self):
        self.db = Store(":memory:", Counter(), embeddings)
        self.addCleanup(self.db.db.close)

    def ingest(self, item, feedback, edits, *, name=None, material=None, scope="case",
               intent="requirement", boundary="X", mode="scoped_induction", raw=False):
        c = dict(quote=feedback,scope=scope,object="",value="",field="units",intent=intent,
                 condition="Measurements in reports",content=feedback)
        def plan(*_):
            return dict(signal="critique" if scope=="case" else "instruction",
                        need="Check units in reports",changes=[] if raw else [c])
        def compare(m,_):
            p = json.loads(m[-1]["content"])
            if callable(edits):
                return edits(p)
            return dict(local_edits=edits,induced_rules=[])
        h = MManager(self.db,ScriptedChat([plan,compare]),None,Counter(),base_harness=mode,
                     scope_keys={"project":boundary,"task_object":item})
        h.bind_task(item, material)
        result = h.ingest_dialog(name or item,[dict(role="user",content="Prepare report "+item),
            dict(role="assistant",content="Reading 7"),dict(role="user",content=feedback)],
            initial_count=1,feedback_protocol="explicit")
        t = json.loads(self.db.resolve(result["decisions"][0]["ref"])["text"])
        self.assertEqual(t["status"],"accepted",t.get("reason"))
        self.assertLessEqual(t["usage"]["manager_calls"],2)
        self.assertLessEqual(t["usage"]["read_tokens"],8192)
        self.assertLessEqual(t["usage"]["tool_calls"],4)
        return t

    def chain(self):
        a = self.ingest("A","Specify the units for this length.",[],raw=True)
        self.assertFalse(a["changed"])
        self.ingest("D","Give units for this table.",[],boundary="Y")
        self.ingest("B","For this item use inches.",[dict(change="c1",op="add")])
        self.ingest("B2","Indicate units here.",[],material="B")
        def decide(p):
            self.assertEqual(p["allowed_targets"],{"c1":["m1@1"]})
            cases=p["independent_cases"]
            self.assertEqual([i["case_ref"] for i in cases[1:]],[a["case_indexed"]])
            return dict(local_edits=[dict(change="c1",op="update",ref="m1@1",mode="replace",
                      condition="Measurements in reports",content="Use centimetres.")],
                      induced_rules=[dict(op="induce",support_spans=["E1","E2"],field="units",
                      condition="Measurements in reports",operation="Check units.",current_evidence="the measurements",skip_if="already present")])
        b = self.ingest("B","Give the units as centimetres here.",decide,name="revision-B",intent="correction")
        self.assertEqual(b["changed"],["m1@2","m2@1"])
        m = self.db.resolve("m2@1")
        self.assertEqual(m["binding"]["keys"],{"project":"X"})
        self.assertEqual(len(m["sources"]),2)
        self.assertIn("m2@1",self.db.tasks_for_feedback(a["trigger"]))
        return m

    def read(self, boundary="X", message="Prepare report C. Meter reading 9 mm."):
        def plan(*_):
            return dict(needs=["units"],case_query="report",rule_query="measurements",excluded=[])
        def choose(m,_):
            p=json.loads(m[-1]["content"])
            return {**({"conflicts":[]} if "explicitly_forbidden" in p else {}),
                    "refs":[k for k in p["selectable"] if k.startswith("M")]}
        def answer(messages,limit):
            return Reply("ok",1,1,"stop")
        h = MManager(self.db,ScriptedChat([plan,choose]),answer,Counter(),base_harness="scoped_induction",
                     scope_keys={"project":boundary,"task_object":"C"})
        r=h.serve("test-C",[dict(role="user",content=message)],max_tokens=32,frozen=True)
        self.assertEqual(len(r["answers"]),1)
        return r["manager_trace"][0]

    def test_revision_induction_application(self):
        rule = self.chain()
        self.assertEqual(self.read()["applied_methods"],["m2@1"])
        self.assertFalse(self.read("Y")["candidate_versions"])
        self.assertFalse(self.read(message="Prepare report C without units.")["delivered_versions"])
        self.ingest("C","Omit units in this report.",[],intent="exception")
        self.assertEqual(self.db.resolve("m2@1"),rule)
        self.assertEqual(self.db.invalidate_source(rule["sources"][1],"incorrect excerpt"),["m2@1"])
        self.assertFalse(self.read()["candidate_versions"])
        self.assertFalse(self.db.tasks_for_feedback(rule["sources"][1]))
        self.assertTrue(self.db.resolve("m1@2")["active"])
        self.assertTrue(self.db.resolve(rule["sources"][1])["text"])

    def test_single_general_instruction_and_last_edge(self):
        t=self.ingest("A","Report measurements require stated units.",[dict(change="c1",op="add")],scope="logical")
        self.assertTrue(t["changed"])
        ref=self.db.resolve("m1@1")["sources"][0]
        self.ingest("B","Withdraw the citation for measurements in reports.",[dict(change="c1",
            op="withdraw",ref="m1@1",source=ref,remaining_content="")],scope="logical",intent="withdraw_source")
        self.assertFalse(self.db.resolve("m1@1")["active"])
        self.assertFalse(self.db.withdrawn(ref))

    def test_frozen_arms_index_need_only(self):
        for i,mode in enumerate(("scoped_induction_cases","scoped_induction_frozen")):
            t=self.ingest(str(i),"The chart lacks units.",[],mode=mode)
            self.assertTrue(t["case_indexed"])
            self.assertFalse(t["changed"])
            self.assertEqual(t["usage"]["manager_calls"],1)
