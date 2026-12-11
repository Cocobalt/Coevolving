"""Short matched branches score only the designated answer and preserve the intervening log."""
import unittest
import json
import random
from contextlib import closing
from test_policy_coevolution import Counter, LifecycleChat, choose, embeddings
from continual_harness import Feedback, Limits, Store
from continual_harness.collection_1208 import SHORT_CREDIT_VERSION, collect_batch, short_advantages
from continual_harness.runtime import Reply
from continual_harness.service_stream_1208 import FeedbackPolicyStream, ServiceRequest, first_recorded_feedback_turn
from pathlib import Path
from tempfile import TemporaryDirectory


class ShortCredit(unittest.TestCase):
    def test_observed_feedback_roots_replace_missing_without_resampling(self):
        counter = Counter()
        store = Store(":memory:", counter, embeddings)
        self.addCleanup(store.db.close)
        manager = LifecycleChat()
        manager.commit = lambda obs, *_: choose(prepare="answer" not in obs)
        observed = []
        signals = {1: Feedback("  "), 2: Feedback("no next log"), 3: Feedback("", ("like",)),
                   5: Feedback("Correct that answer.")}
        def request(idx, seed):
            def feedback(dialog):
                observed.append(idx)
                self.assertEqual(dialog[-1], {"role":"assistant", "content":"actual"})
                return signals.get(idx)
            return ServiceRequest(str(idx), [{"role":"user", "content":str(idx)}], 16, feedback, None)
        env = FeedbackPolicyStream(store, lambda *_: Reply("actual", 2, 1, "stop"), counter, 8, request,
                                   limits=Limits(answers=1), recorded_update=None, has_log=lambda i: i != 3)
        roots = env.collect_roots(manager, roots_per_phase=2, horizon=2, seed=12)
        self.assertEqual(observed, list(range(6)))
        self.assertEqual([r.state.index for r in roots[:2]], sorted(random.Random(12).sample(range(6), 2)))
        self.assertEqual([r.state.index for r in roots[2:]], [3, 5])
        for root in roots[2:]:
            branch = Store.from_snapshot(root.state.snapshot, counter, embeddings)
            with closing(branch.db):
                answer = json.loads(branch.db.execute("SELECT state FROM inflight").fetchone()[0])["answers"][-1]
                self.assertEqual(branch.resolve(answer["feedback"]["ref"])["reply_to"], answer["ref"])
        signals.clear()
        observed.clear()
        with self.assertRaisesRegex(ValueError, "Only 0 Update roots.*requested 2"):
            env.collect_roots(manager, roots_per_phase=2, horizon=2, seed=12)
        self.assertEqual(observed, list(range(6)))

    def test_recorded_feedback_requires_text_or_native_action_on_the_first_answer(self):
        row = dict(input_prompt="q", dialog=[{"role":"user","content":"q"},
                                             {"role":"assistant","content":"actual"},
                                             {"role":"user","content":"  "},
                                             {"role":"assistant","content":"later"},
                                             {"role":"user","content":"later correction"}],
                   implicit_feedback=[{"round":2,"implicit_action":"like"}])
        self.assertIsNone(first_recorded_feedback_turn(row, "fixture"))
        row["dialog"][2]["content"] = ""
        self.assertIsNone(first_recorded_feedback_turn(row, "fixture"))
        row["implicit_feedback"] = [{"round":1,"implicit_action":"copy"}]
        messages, actions, initial = first_recorded_feedback_turn(row, "fixture")
        self.assertEqual((messages, actions, initial), (row["dialog"][:3], {1:("copy",)}, 1))
        row["implicit_feedback"] = []
        row["dialog"][2]["content"] = "Please correct the ordering."
        self.assertEqual(first_recorded_feedback_turn(row, "fixture")[0], row["dialog"][:3])

    def test_one_valid_effect_cannot_gain_credit_from_fallback_or_sampling_noise(self):
        def arm(reward, valid):
            return {"scores":{"return":reward}, "valid":valid}
        group = {"distinct_root_actions":1, "branches":[arm(1, True), arm(0, False)]}
        short_advantages(group)
        self.assertFalse(group["has_training_signal"])
        self.assertEqual([s["root_advantage"] for s in group["branches"]], [0., 0.])

        group.update(distinct_root_actions=2, branches=[arm(1, True), arm(0, True), arm(1, False)])
        short_advantages(group)
        self.assertTrue(group["has_training_signal"])
        self.assertAlmostEqual(group["branches"][0]["root_advantage"], 1.)
        self.assertAlmostEqual(group["branches"][1]["root_advantage"], -1.)
        self.assertEqual(group["branches"][2]["root_advantage"], 0.)

    def test_root_target_and_temporal_visibility(self):
        counter = Counter()
        store = Store(":memory:",counter,embeddings)
        self.addCleanup(store.db.close)
        actor_calls, exposed, marks = [], [], []
        def actor(messages, limit):
            actor_calls.append(messages)
            return Reply("actual answer", 10, 3, "stop")
        def request(i, seed):
            exposed.append(("request",i))
            def feedback(dialog):
                self.assertEqual(dialog[-1]["content"],"actual answer")
                return Feedback("Revise the display for this audience.", can_continue=True)
            def grade(text):
                self.assertEqual(text,"actual answer")
                marks.append(i)
                return (i+1)/10
            return ServiceRequest(f"r/{i}",[dict(role="user",content=f"request-{i}")],32,feedback,grade)
        def log(h, i):
            exposed.append(("log",i))
            return h.ingest_dialog(f"log/{i}",[dict(role="user",content=f"history-{i}"),
                                  dict(role="assistant",content=f"recorded-{i}"),
                                  dict(role="user",content="Correction for that answer.")])
        class Manager(LifecycleChat):
            def __init__(self):
                super().__init__()
                self.calls = []
                self.commit = lambda obs,*_: choose(prepare="answer" not in obs)
            def __call__(self,messages,limit,**kw):
                self.calls.append(messages)
                return super().__call__(messages,limit,**kw)
        env=FeedbackPolicyStream(store,actor,counter,5,request,limits=Limits(answers=1),recorded_update=log)
        with TemporaryDirectory() as path:
            groups=list(collect_batch(env,lambda *a,**kw: Manager(),"branches",Path(path),
                                      batch_id=0,roots_per_phase=1,horizon=2,branch_count=4,seed=17))
        self.assertEqual([g["phase"] for g in groups],["prepare","refine"])
        for g in groups:
            self.assertEqual(g["format"], SHORT_CREDIT_VERSION)
            self.assertEqual(len(g["branches"]),4)
            self.assertEqual(len({s["continuation_seed"] for s in g["branches"]}),1)
            self.assertEqual(g["distinct_root_actions"], 1)
            self.assertFalse(g["has_training_signal"])
            self.assertEqual([s["root_advantage"] for s in g["branches"]], [0.]*4)
            self.assertEqual([s["trajectory"]["continuation_reused"] for s in g["branches"]],
                             [False, True, True, True])
            for branch in g["branches"]:
                self.assertTrue(branch["valid"])
                ev=branch["trajectory"]
                idx=int(ev["evaluated_request"].split("/")[-1])
                self.assertAlmostEqual(branch["scores"]["return"],(idx+1)/10)
                joined=str(branch["root_manager_calls"])
                if g["phase"]=="refine":
                    self.assertEqual(ev["schedule_ids"],[f"log/{idx-1}",f"r/{idx}"])
                    self.assertNotIn(f"recorded-{idx-1}",joined)
                    self.assertNotIn(f"request-{idx}",joined)
                    self.assertEqual(len(ev["intermediate_update"]),1)
                else:
                    self.assertEqual(ev["schedule_ids"],[])
        self.assertEqual(len(marks),2)
        self.assertEqual(sum(kind == "log" for kind, _ in exposed), 1)
        for i,(kind,n) in enumerate(exposed):
            if kind=="log":
                self.assertEqual(exposed[i+1],("request",n+1))
