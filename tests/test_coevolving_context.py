"""Feedback can revise how a method points to evidence without changing its operation."""
import json
import unittest
import test_induction as fixture
from continual_harness import Feedback, MManager
from continual_harness.runtime import Reply
from test_feedback_strategy_foundations import Counter, ScriptedChat


class Evidence(unittest.TestCase):
    def test_application_and_revision(self):
        c = fixture.Chain()
        c.setUp()
        self.addCleanup(c.doCleanups)
        c.chain()
        text = "Prepare report C. " + ("Readings. "*90) + "Length 9 mm."
        task = [dict(role="user",content=text)]
        feedback = "For measurements in reports, check units in the table headings and captions together."

        def plan(*_):
            return dict(needs=["units"],case_query="report",rule_query="measurements",excluded=[])

        def select(messages, _):
            p=json.loads(messages[-1]["content"])
            self.assertTrue(p["method_ids"])
            return dict(refs=[],methods=[dict(ref=p["method_ids"][0],grounds=["Q1","Q2"],deliver=show)])

        def interpret(messages, _):
            p=json.loads(messages[-1]["content"])
            self.assertEqual(p["delivery"]["method_uses"][0]["ref"],"m2@1")
            return dict(signal="instruction",need="units",changes=[dict(quote=feedback,
                 scope="logical",object="",value="",field="units",intent="correction",
                 condition="Measurements in reports",content=feedback)])

        def reconcile(messages, _):
            p=json.loads(messages[-1]["content"])
            self.assertEqual(p["allowed_targets"]["c1"],["m2@1"])
            return dict(induced_rules=[],local_edits=[dict(change="c1",op="update",mode="evidence",
                ref="m2@1",current_evidence="Check table headings and captions together",
                skip_if="units already present")])

        def setup(steps,item):
            h=MManager(c.db, ScriptedChat(steps),lambda *_:Reply("ok",1,1,"stop"),Counter(),
                       base_harness="scoped_induction_coevolving",scope_keys={"project":"X","task_object":item})
            h.bind_task(item,item)
            return h

        for show in (True,False):
            r=setup([plan,select],"C").serve("frozen-C",task,max_tokens=32,frozen=True)
            t=r["manager_trace"][0]
            self.assertEqual(t["status"],"accepted",t.get("reason"))
            self.assertEqual(t["selection_methods"],["m2@1"])
            self.assertEqual(bool(t["applied_methods"]),show)
            self.assertEqual("m2@1" in json.dumps(r["messages"]),show)
            self.assertEqual(r["messages"][-1]["content"],text)
        live=setup([plan,select,interpret,reconcile],"C")
        result=live.serve("live-C",task,lambda _:Feedback(feedback,terminated=True),max_tokens=32)
        self.assertEqual(len(result["answers"]),1)
        tr=json.loads(c.db.resolve(result["decisions"][-1]["ref"])["text"])
        self.assertEqual(tr["status"],"accepted",tr.get("reason"))
        self.assertEqual(tr["changed"],["m2@2"])
        self.assertLessEqual(tr["usage"]["tool_calls"],4)
        self.assertLessEqual(tr["usage"]["read_tokens"],8192)
        self.assertLessEqual(tr["usage"]["manager_calls"],2)
        self.assertTrue(c.db.resolve("m2@2")["content"].startswith("Check units"))
        self.assertFalse(c.db.resolve("m2@1")["active"])
        def next_read(messages, schema):
            self.assertIn("table headings and captions",messages[-1]["content"])
            return select(messages,schema)
        last=setup([plan,next_read],"D").serve("frozen-D",[dict(role="user",content=text.replace("C.","D."))],
                                               max_tokens=32,frozen=True)
        self.assertEqual(last["manager_trace"][0]["selection_methods"],["m2@2"])
