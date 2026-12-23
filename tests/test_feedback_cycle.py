"""Scripted decisions, real runtime, versioned SQLite and immutable user feedback."""
import json
import unittest
from test_feedback_strategy_foundations import Counter, ScriptedChat, embeddings
from test_feedback_policies import decisions, lookup
from continual_harness import MManager, Limits, Feedback, Store
from continual_harness.base_harness import FEEDBACK
from continual_harness.runtime import Reply


class FeedbackCycle(unittest.TestCase):
    def setUp(self):
        self.s = Store(":memory:",Counter(),embeddings)
        self.addCleanup(self.s.db.close)

    def step(self, key, feedback, kind, edit, *, select=None, item=None, material=None,
             project="A", batch_edit=None, fixed=False, question="Prepare a project update", directive=None):
        def proposal(messages,schema):
            self.assertIn("F1: "+feedback,messages[-1]["content"])
            changes = [] if kind == "none" else [dict(
                finding=feedback, passage="F1", scope=("management" if kind.endswith("_policy") else "standing") if directive else "current",
                directive=f"{directive} {kind}" if directive else "none")]
            return dict(changes=changes)
        def patch(messages,schema):
            payload=json.loads(messages[-1]["content"])
            if "cases" in payload:
                self.assertNotIn("answer", payload)
                self.assertNotIn("feedback", payload)
                self.assertEqual(payload["decisions"], [payload["group"]+"."+payload["purpose"]])
                if payload["purpose"] != "method":
                    cards = list(payload["cases"].values())
                    self.assertTrue(all("observed" in c and "cue" not in c for c in cards))
                    modes = {c["observed"]["mode"] for c in cards}
                    self.assertEqual(modes, {"context" if payload["purpose"]=="context_policy" else "fidelity"})
                    if getattr(self, "rendering", None) == "project" and modes == {"context"}:
                        for card in cards:
                            observed = card["observed"]
                            self.assertEqual(observed["trace"], ["Does the report show units?"])
                            self.assertEqual(observed["original_method"]["content"], "Check unit headings")
                    return decisions(schema, dict(retain="No policy change", edits=[]))
                self.assertTrue(all("observed" not in c for c in payload["cases"].values()))
                return decisions(schema, {**batch_edit(payload), "retain":"check units"})
            result = edit(payload) if callable(edit) else dict(edits=edit or [],adopted=[])
            result["retain"] = "status update units" if result["edits"] else ""
            for e in result["edits"]:
                e.setdefault("basis", "G1")
            if not (payload["storage_policy"] or payload["update_policy"] or payload["memory_policy"]):
                self.assertNotIn("adopted",schema["properties"])
                result.pop("adopted",None)
            return decisions(schema, result)
        steps = ([lookup, lambda messages,schema:select(json.loads(messages[-1]["content"].split("\nCURRENT TASK\n")[0]))] if select else [])
        steps.append(proposal)
        if kind != "none" and not (fixed and kind.endswith("_policy")):
            steps.append(patch)
        chat=ScriptedChat(steps)
        def manager(messages, limit, *, response_schema):
            # A batch can contain several independent pages for a single purpose.
            if "edits" in response_schema["properties"] and "cases" in json.loads(messages[-1]["content"]):
                self.assertIsNotNone(batch_edit)
                self.assertFalse(chat.callbacks)
                return ScriptedChat([patch])(messages, limit, response_schema=response_schema)
            return chat(messages, limit, response_schema=response_schema)
        mode="fixed" if fixed else "dynamic"
        def actor(messages, *_):
            self.actor_input=json.dumps(messages)
            self.assertNotIn("PRIVATE",self.actor_input)
            return Reply("Delivered.",1,1,"stop")
        h=MManager(self.s,manager,actor,Counter(),base_harness=FEEDBACK,limits=Limits(feedback_batch=2),scope_keys={"project":project},
                   memory_policy=mode,context_policy=mode,actor_rendering=getattr(self, "rendering", "evidence"))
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
    def add(view,content):
        return dict(op="add",target=view,condition="Project updates",content=content)

    def test_two_stage_policy_use_and_replacement(self):
        self.step("p","Remember the audience when storing preferences.","storage_policy",
                  [self.add("storage_policy","PRIVATE retain audience")], directive="require")
        self.step("q","Omit examples for other audiences from future context.","context_policy",
                  [self.add("context_policy","PRIVATE check intended audience")], directive="require")
        def write(data):
            self.assertIn("m1@1",data["storage_policy"])
            return dict(adopted=["m1@1"],edits=[self.add("method","Give clients the date first")])
        self.step("r","Client project updates should lead with the date.","method",write, directive="require")
        def pick(data):
            self.assertEqual(set(data["policies"]),{"m2@1"})
            self.assertEqual(set(data["rules"]),{"m3@1"})
            return dict(check="The audience matches.", choose={"m2@1":"use", "m3@1":"keep"})
        p,u=self.step("s","Change the audience check to include channel.","context_policy",
                      [dict(target="context_policy",op="update",ref="m2@1",condition="Project updates",
                            content="PRIVATE check audience and channel")],select=pick,directive="require")
        self.assertEqual(p["policy_adopted"],["m2@1"])
        self.assertEqual(u["selection_observed"]["context_policy_adopted"],["m2@1"])
        self.assertTrue(u["selection_observed"]["task"]["m3@1"]["delivered"])
        self.assertIn("Give clients",self.actor_input)
        self.assertEqual(u["changed"],["m2@2"])
        self.assertFalse(self.s.resolve("m2@1")["active"])
        self.assertTrue(any(t["outcomes"] for t in self.s.policy_history("m2@1") if t["adopted"]))
        def again(data):
            self.assertIn("m2@2",data["policies"])
            return dict(check="Unrelated channel.", choose={"m2@2":"use", "m3@1":"skip"})
        self.step("t","Stop applying this channel filter.","context_policy",
                  [dict(target="context_policy",op="delete",ref="m2@2")],select=again,directive="withdraw")
        self.assertFalse(self.s.resolve("m2@2")["active"])
        self.step("cross","Thanks","none",None,project="B")
        _, frozen = self.step("frozen","Keep the source units in memory.","storage_policy",None,
                              project="B",fixed=True,directive="require")
        self.assertEqual(frozen["changed"], [])

    def test_keep_induce_apply_revise_and_revoke(self):
        self.exercise_method_cycle("evidence")

    def test_compressed_use_then_narrow(self):
        self.exercise_method_cycle("project")

    def exercise_method_cycle(self, rendering):
        self.rendering = rendering
        self.step("a","Check units in this report.","local",[])
        def induce(data):
            candidates = data["cases"]
            self.assertEqual({c["feedback"] for c in candidates.values()}, {"Check units in this report.", "Check the units for this report."})
            method = self.add("method","Check unit headings")
            method["basis"] = data["group"]
            method["support"] = {k:"supports" for k in candidates}
            return dict(edits=[method])
        self.step("b","Check the units for this report.","local",[],batch_edit=induce)
        first=self.s.resolve("m1@1")
        self.assertEqual(len(first["sources"]),2)
        self.assertEqual(set(first["binding"]),{"scope","keys"})
        note = "Does the report show units?"
        def pick(data):
            vote = dict(action="apply", question=note) if rendering == "project" else "keep"
            return dict(check="Report needs units.",choose={"m1@1":vote})
        prepared,_=self.step("c","Skip unit checks for estimates.","local",[],select=pick)
        self.assertEqual(prepared["delivered_versions"], ["m1@1"])
        if rendering == "project":
            self.assertIn(note, self.actor_input)
            self.assertNotIn(first["content"], self.actor_input)
        def revise(data):
            votes = {k: "limits" if "estimates" in c["feedback"] else "supports"
                     for k,c in data["cases"].items()}
            self.assertEqual(list(votes.values()).count("limits"), 2)
            return dict(edits=[dict(target="method",op="narrow",ref="m1@1",basis=data["group"],
                                    avoid="Estimates",support=votes)])
        _,update=self.step("d","Do not check estimates for units.","local",[],batch_edit=revise,select=pick)
        self.assertEqual(set(update["batch_purposes"].values()), {"method","context_policy","feedback_policy"})
        self.assertEqual(set(update["batch_modes"].values()), {"context","fidelity"})
        self.assertEqual(update["changed"],["m1@2"])
        revised = self.s.resolve("m1@2")
        self.assertEqual(first["sources"], revised["sources"])
        self.assertEqual(first["content"], revised["content"])
        self.assertEqual(revised["avoid"], "Estimates")
        self.assertEqual({self.s.resolve(r)["request"] for r in revised["avoid_sources"]}, {"c","d"})
        self.s.invalidate_source(revised["avoid_sources"][0],"withdrawn")
        self.assertFalse(self.s.visible_ref("m1@2",public_only=True))

    def test_unrelated_material_cannot_induce_or_overwrite(self):
        self.step("a","Use a small margin on this page.","local",
                  [self.add("local","Use a small margin")],material="source")
        def check(data):
            self.assertNotIn("cases",data)
            self.assertFalse(data["rules"])
            return dict(edits=[],adopted=[])
        self.step("b","Use large margins on that page.","local",check,material="source")
        self.assertTrue(self.s.resolve("m1@1")["active"])
