"""Scripted decisions, real runtime, versioned SQLite and immutable user feedback."""
import json
import unittest
from test_feedback_strategy_foundations import Counter, ScriptedChat, embeddings
from continual_harness import MManager, Feedback, Store
from continual_harness.base_harness import FEEDBACK
from continual_harness.runtime import Reply


class FeedbackCycle(unittest.TestCase):
    def setUp(self):
        self.s = Store(":memory:",Counter(),embeddings)
        self.addCleanup(self.s.db.close)

    def step(self, key, feedback, kind, edit, *, select=None, item=None, material=None,
             project="A", fixed=False, question="Prepare a project update"):
        def proposal(messages,schema):
            self.assertIn("F1: "+feedback,messages[-1]["content"])
            return dict(destination=kind,passage="F1",need="status update units")
        def patch(messages,schema):
            payload=json.loads(messages[-1]["content"])
            result = edit(payload) if callable(edit) else dict(edits=edit,adopted=[])
            slots={v:[] for v in payload["editable"]}
            for e in result.pop("edits"):
                view=e.pop("target",None) or next(v for v,refs in payload["editable"].items() if e["ref"] in refs)
                slots[view].append(e)
                if payload["previous_ids"] and e["op"]!="delete":
                    e.setdefault("also","")
            result.update(slots)
            if not payload["memory_policy"]:
                self.assertNotIn("adopted",schema["properties"])
                result.pop("adopted",None)
            return result
        steps = ([lambda messages,schema:select(json.loads(messages[-1]["content"].split("\nCURRENT TASK\n")[0]))] if select else [])
        if kind:steps.append(proposal)
        if edit is not None:steps.append(patch)
        chat=ScriptedChat(steps)
        mode="fixed" if fixed else "dynamic"
        def actor(messages, *_):
            self.actor_input=json.dumps(messages)
            self.assertNotIn("PRIVATE",self.actor_input)
            return Reply("Delivered.",1,1,"stop")
        h=MManager(self.s,chat,actor,Counter(),base_harness=FEEDBACK,scope_keys={"project":project},
                   memory_policy=mode,context_policy=mode)
        h.bind_task(item or key,material)
        r=h.serve(key,[dict(role="user",content=question)],lambda _:Feedback(feedback,terminated=True),max_tokens=128)
        self.assertEqual(len(r["answers"]),1)
        self.assertFalse(chat.callbacks)
        traces=[json.loads(self.s.resolve(d["ref"])["text"]) for d in r["decisions"]]
        for tr in traces:
            self.assertEqual(tr["status"],"accepted",tr.get("reason"))
            self.assertLessEqual(tr["usage"]["tool_calls"],4)
            self.assertLessEqual(tr["usage"]["read_tokens"],8192)
            self.assertLessEqual(tr["usage"]["output_tokens"],2048)
        return traces

    @staticmethod
    def add(view,content,also=""):
        return dict(op="add",target=view,condition="Project updates",content=content,
                    **({"also":also} if also else {}))

    def test_two_stage_policy_use_and_replacement(self):
        self.step("p","Remember the audience when storing preferences.","memory_policy",
                  [self.add("memory_policy","PRIVATE retain audience")])
        self.step("q","Omit examples for other audiences from future context.","context_policy",
                  [self.add("context_policy","PRIVATE check intended audience")])
        def write(data):
            self.assertIn("m1@1",data["memory_policy"])
            return dict(adopted=["m1@1"],edits=[self.add("method","Give clients the date first")])
        self.step("r","Client project updates should lead with the date.","method",write)
        def pick(data):
            self.assertEqual(set(data["policies"]),{"m2@1"})
            self.assertEqual(set(data["rules"]),{"m3@1"})
            return dict(adopted=["m2@1"],refs=["m3@1"])
        p,u=self.step("s","Change the audience check to include channel.","context_policy",
                      [dict(op="update",ref="m2@1",condition="Project updates",
                            content="PRIVATE check audience and channel")],select=pick)
        self.assertEqual(p["policy_adopted"],["m2@1"])
        self.assertEqual(u["selection_observed"]["context_policy_adopted"],["m2@1"])
        self.assertTrue(u["selection_observed"]["task"]["m3@1"]["delivered"])
        self.assertIn("Give clients",self.actor_input)
        self.assertEqual(u["changed"],["m2@2"])
        self.assertFalse(self.s.resolve("m2@1")["active"])
        self.assertTrue(any(t["outcomes"] for t in self.s.policy_history("m2@1") if t["adopted"]))
        def again(data):
            self.assertIn("m2@2",data["policies"])
            return dict(adopted=["m2@2"],refs=[])
        self.step("t","Stop applying this channel filter.","context_policy",
                  [dict(op="delete",ref="m2@2")],select=again)
        self.assertFalse(self.s.resolve("m2@2")["active"])
        self.step("cross","Thanks","none",None,project="B")
        self.step("frozen","Keep the source units in memory.","memory_policy",None,project="B",fixed=True)

    def test_keep_induce_apply_revise_and_revoke(self):
        self.step("a","Check units in this report.","local",[])
        self.step("b","Check the units for this report.","local",
                  [self.add("method","Check unit headings","E2")])
        first=self.s.resolve("m1@1")
        self.assertEqual(len(first["sources"]),2)
        self.assertEqual(set(first["binding"]),{"scope","keys"})
        def pick(data):
            return dict(adopted=[],refs=["m1@1"])
        self.step("c","Skip unit checks for estimates.","local",[],select=pick)
        def revise(data):
            prior=next(k for k,p in data["decisions"]["prior"].items() if p and "m1@1" in p["versions"])
            return dict(edits=[dict(op="update",ref="m1@1",condition="Reports except estimates",
                                    content="Check unit headings",also=prior)],adopted=[])
        _,update=self.step("d","Do not check estimates for units.","local",revise,select=pick)
        self.assertEqual(update["changed"],["m1@2"])
        self.assertEqual(len(self.s.resolve("m1@2")["sources"]),4)
        self.s.invalidate_source(first["sources"][0],"withdrawn")
        self.assertFalse(self.s.visible_ref("m1@2",public_only=True))

    def test_unrelated_material_cannot_induce_or_overwrite(self):
        self.step("a","Use a small margin on this page.","local",
                  [self.add("local","Use a small margin")],material="source")
        def check(data):
            self.assertFalse(data["previous_ids"])
            self.assertFalse(data["rules"])
            return dict(edits=[],adopted=[])
        self.step("b","Use large margins on that page.","local",check,material="source")
        self.assertTrue(self.s.resolve("m1@1")["active"])
