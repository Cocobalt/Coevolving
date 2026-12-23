"""Scripted decisions on real cases, separate from model quality measurements."""
import json
import unittest

from continual_harness import Feedback, Limits, MManager, Reply, Store
from continual_harness.base_harness import FEEDBACK
from continual_harness.feedback_trace import past_decisions
from continual_harness.feedback_fidelity import fidelity
from continual_harness.feedback_update import DESTINATION, VERDICTS, retrospective_only
from continual_harness.storage import WRITE_POLICIES, compact
from test_feedback_strategy_foundations import Counter, ScriptedChat, embeddings


class SkillCycle(unittest.TestCase):
    def setUp(self):
        self.s = Store(":memory:", Counter(), embeddings)
        self.addCleanup(self.s.db.close)
        self.h = MManager(self.s, self.manager, self.actor, Counter(), base_harness=FEEDBACK,
                          limits=Limits(feedback_batch=2))
        self.learned = {}
        self.proposals = {}
        self.learn_fidelity = False
        self.bad_trace = False

    def actor(self, messages, limit):
        self.assertNotIn("PRIVATE", json.dumps(messages))
        return Reply("Public hours.", 1, 1, "stop")

    def manager(self, messages, limit, *, response_schema):
        return ScriptedChat([self.response])(messages, limit, response_schema=response_schema)

    def response(self, messages, schema):
        fields = schema["properties"]
        text = messages[-1]["content"]
        if "verdict" in fields or "history" in fields:
            result = dict(need="Hours")
            if "verdict" in fields:
                result["verdict"] = {r:"open" if r == self.pick else "skip"
                                     for r in fields["verdict"]["properties"]}
            if "history" in fields:
                result["history"] = "skip"
            if "adopted" in fields:
                result["adopted"] = []
            return result
        if "choose" in fields:
            return dict(check="Use terms", choose={r:"keep" if r == self.pick else "use"
                                                    for r in fields["choose"]["properties"]})
        if "changes" in fields:
            changes = [dict(passage="F1", finding=self.fact, scope="standing" if self.seed else "current",
                            directive="require method" if self.seed else "none")]
            use = {"adopted":[self.learned["feedback_policy"]]} if "adopted" in fields else {}
            return dict(changes=changes, **use)
        if "destination" in fields:
            self.assertTrue(text.startswith("PRIVATE "))
            names = {v:k for k,v in DESTINATION.items()}
            return dict(destination=names[text.removeprefix("PRIVATE ")])
        page = json.loads(text)
        if "reviews" in fields:
            aliases = fields["reviews"]["properties"]
            self.assertEqual(len(aliases),len(self.proposals))
            result = {}
            for alias in aliases:
                proposal = page[alias]
                self.assertNotIn("purpose",proposal)
                self.assertNotIn("support",proposal)
                mode, votes = self.proposals.pop(frozenset(proposal["cases"]))
                labels = {v:k for k,v in VERDICTS.items()}
                links = {}
                for e,c in proposal["cases"].items():
                    self.assertEqual(c["mode"],mode)
                    links[e] = dict(quote=c["feedback"].split()[0],
                                    trace_quote="invented" if self.bad_trace else c["trace"][0].split()[0],
                                    vote=labels[votes[e]])
                result[alias] = dict(match="符合",cases=links)
            return dict(reviews=result)
        edits = {k:dict(op="keep") for k in fields["edits"]["properties"]}
        result = dict(retain="Scope limited to site.", edits=edits)
        if "adopted" in fields:
            result["adopted"] = [] if "cases" in page else [self.learned[k] for k in ("storage_policy","update_policy")]
        if "cases" not in page:
            if self.seed:
                edits["G1.method"] = dict(op="add", condition="Hours", content=self.fact, avoid=None)
            return result

        purpose = page["purpose"]
        key, = edits
        self.assertEqual(key, page["group"]+"."+purpose)
        if purpose == "method":
            return result
        cards = page["cases"]
        mode, = {c["observed"]["mode"] for c in cards.values()}
        current = [c["observed"] for c in cards.values() if c["route"] == "batch"]
        if purpose in WRITE_POLICIES:
            self.assertEqual(len({c["observed"]["writer"] for c in cards.values()}),len(cards))
            self.assertTrue(all(w["action"] and w["trace"] for w in current))
            if mode == "use":
                self.assertEqual({w["task"] for w in current}, {"m1@1","m2@1"})
                self.assertTrue(all(w["feedback"] for w in current))
            else:
                self.assertEqual(mode,"fidelity")
                self.assertTrue(all("feedback" not in w for w in current))
        else:
            self.assertEqual(mode,"context")
        if self.learn_fidelity:
            if (mode,purpose) != ("fidelity","storage_policy"):
                return result
        elif mode == "fidelity":
            return result
        votes = {e:"supports" if c["route"] == "batch" else "other" for e,c in cards.items()}
        if not self.learned:
            edits[key] = dict(op="add", condition="Hours", content="PRIVATE "+purpose,
                              avoid="Events", support=votes)
        elif purpose == "context_policy":
            ref = self.learned[purpose]
            self.assertIn(ref, page["revisable"][purpose])
            edits[key] = dict(op="narrow", ref=ref, avoid="Independent branches",
                              support={e:"limits" if v=="supports" else v for e,v in votes.items()})
        if edits[key]["op"]!="keep":
            support = edits[key]["support"]
            self.proposals[frozenset(e for e,v in support.items() if v!="other")] = mode,support
        return result

    def serve(self, key, fact, pick=None, seed=False, material=None):
        self.fact, self.seed, self.pick = fact, seed, pick
        self.h.bind_task(key, material or key)
        report = self.h.serve(key, [dict(role="user", content="Report hours")],
                              lambda _:Feedback(fact, terminated=True), max_tokens=64)
        self.assertEqual(len(report["answers"]), 1)
        self.assertFalse(self.proposals)
        prep, write = [json.loads(self.s.resolve(d["ref"])["text"]) for d in report["decisions"]]
        for t in (prep,write):
            self.assertEqual(t["status"], "accepted", t.get("reason"))
            self.assertNotIn("batch_errors", t)
            self.assertLessEqual(t["usage"]["tool_calls"],4)
            self.assertLessEqual(t["usage"]["read_tokens"],8192)
            self.assertLessEqual(t["usage"]["output_tokens"],2048)
        return prep,write

    def test_induce_from_two_writers_apply_and_narrow(self):
        self.serve("a","Check opening dates",seed=True)
        self.serve("b","Check closing dates",seed=True)
        _,c = self.serve("c","Limit to the first branch","m1@1")
        self.assertEqual(c["changed"],[])
        _,d = self.serve("d","Limit to the last branch","m2@1")
        self.learned = {e.get("purpose",e["target"]):e["ref"] for e in d["edits"]}
        self.assertEqual(set(self.learned),set(WRITE_POLICIES)|{"context_policy"},d)
        self.assertEqual({d["batch_modes"][e["basis"]] for e in d["edits"]},{"context","use"})
        for ref in self.learned.values():
            self.assertEqual({self.s.resolve(r)["request"] for r in self.s.resolve(ref)["sources"]},{"c","d"})
        p,w = self.serve("e","This is an independent branch","m1@1")
        self.assertEqual(p["policy_adopted"],[self.learned["context_policy"]])
        self.assertEqual(set(w["policy_adopted"]),{self.learned[k] for k in WRITE_POLICIES})
        self.assertEqual(w["interpret_adopted"],[self.learned["feedback_policy"]])
        _,w = self.serve("f","Treat the new office independently","m2@1")
        old = self.learned["context_policy"]
        version = old.split("@")[0]+"@2"
        self.assertIn(version,w["changed"],w)
        self.assertEqual(self.s.resolve(version)["avoid"],"Independent branches")
        self.s.invalidate_source(self.s.resolve(version)["avoid_sources"][0],"correction")
        self.assertFalse(self.s.visible_ref(version, memory_target="context_policy", public_only=True))

    def test_same_writer_cannot_supply_independent_edits(self):
        self.serve("a","Check opening dates",seed=True)
        self.serve("b","Check closing dates",seed=True)
        self.serve("c","Limit to first branch","m1@1")
        _,d = self.serve("d","Limit to last branch","m1@1")
        self.assertNotIn("use",d["batch_modes"].values())
        self.assertIn("fidelity",d["batch_modes"].values())
        case = self.s.feedback_case(d["feedback_ref"])
        witness, = past_decisions(self.h.manager,case)["storage_policy"]
        self.assertEqual((witness["mode"],witness["task"]),("use","m1@1"))
        self.s.invalidate_source(self.s.resolve("m1@1")["sources"][0],"unsupported")
        self.assertNotIn("storage_policy",past_decisions(self.h.manager,case))

    def fidelity_batch(self):
        self.learn_fidelity = True
        self.serve("a","Check weekends",seed=True)
        _,b = self.serve("b","Check opening dates",seed=True)
        _,c = self.serve("c","Check closing dates",seed=True)
        _,d = self.serve("d","Check location")
        self.assertEqual(d["fidelity_new"],[b["feedback_ref"],c["feedback_ref"]])
        self.assertNotIn("use",d["batch_modes"].values())
        return d

    def test_check_completed_writes_without_later_use(self):
        d = self.fidelity_batch()
        edit, = d["edits"]
        self.assertEqual(edit["purpose"],"storage_policy")
        self.assertEqual(d["batch_modes"][edit["basis"]],"fidelity")
        self.assertEqual({self.s.resolve(r)["request"] for r in edit["sources"]},{"b","c"})
        self.assertTrue(d["skill_review"][edit["basis"]]["approved"])

    def test_explicit_keep_is_checkable_only_after_it_occurs(self):
        _, trace = self.serve("original","Check the opening hours.")
        self.assertEqual(trace["local_keeps"], ["G1"])
        self.assertEqual(trace["changed"], [])
        case = self.s.feedback_case(trace["feedback_ref"])
        proof = json.loads(self.s.db.execute("SELECT proofs FROM learning_cases").fetchone()[0])[0]
        self.assertFalse(fidelity(self.h.manager,case,proof,before=int(trace["feedback_ref"][1:])))
        observed = fidelity(self.h.manager,case,proof)["update_policy"]
        self.assertEqual(observed["mode"], "fidelity")
        self.assertEqual(observed["trace"], [trace["retain"]])
        self.assertNotIn("task", observed)
        self.s.invalidate_source(proof,"retracted")
        self.assertFalse(fidelity(self.h.manager,case,proof))

    def test_hindsight_requires_a_real_comparison(self):
        cards = {e:{"observed":o} for e,o in (("A",{"retrospective":True}),
                                               ("B",{"retrospective":True}),("C",{}))}
        edit = dict(op="add", support={"A":"supports","B":"supports","C":"other"})
        self.assertTrue(retrospective_only(cards,edit))
        edit["support"]["C"] = "supports"
        self.assertFalse(retrospective_only(cards,edit))
        edit.update(op="narrow",support={"A":"limits","B":"other","C":"supports"})
        self.assertTrue(retrospective_only(cards,edit))

    def test_real_feedback_does_not_authorize_invented_trace(self):
        self.bad_trace = True
        d = self.fidelity_batch()
        self.assertEqual(d["changed"],[])
        check, = d["skill_review"].values()
        self.assertFalse(check["approved"])
        self.assertEqual(set(check["cases"].values()),{"unknown"})

    def test_delayed_interpretation_and_other_batch_outputs(self):
        s = self.s
        origin = s.event("first","user","feedback",compact(dict(text="Check scope")))
        reaction = s.event("next","user","feedback",compact(dict(text="Review")))
        reader, writer, left, right = s.patch([
            dict(target=t,condition="Opening",content=body,sources=[origin]) for t,body in
            (("memory_policy","Parse"),("memory_policy","Store"),("task","Site A"),("task","Site B"))
        ], [], s.resolve, 8192)
        def refine(key,feedback,policy,**fields):
            s.event(key,"manager","refine",compact(dict(
                base_harness=FEEDBACK,status="accepted",role="refine",feedback_ref=feedback,
                policy_loaded=[policy],policy_adopted=[policy],**fields)))
        refine("first",origin,reader,interpret_adopted=[reader],changed=[])
        refine("next",reaction,writer,interpret_adopted=[],batch_adopted={"B1":[writer],"B2":[]},
               changed=[left,right],support_map={"E1":["case:"+origin,origin],"E2":["case:"+reaction,reaction]},
               edits=[dict(op="add",basis=g,ref=r,target="task",support=[a],sources=[f])
                      for g,r,a,f in (("B1",left,"E1",origin),("B2",right,"E2",reaction))])
        for ref in (left,right):
            p = s.event("live","manager","prepare",compact(dict(status="accepted",selected=[dict(ref=ref)])))
            c = s.event("live","runtime","delivered_context","[]",reply_to=p)
            a = s.event("live","assistant","answer","answer",reply_to=c)
            s.event("live","user","feedback",compact(dict(text="used "+ref)),reply_to=a)
        for policy in (reader,writer):
            hits = s.policy_history(policy)[0]["outcomes"]
            self.assertEqual([h["text"] for h in hits],["used "+left])
