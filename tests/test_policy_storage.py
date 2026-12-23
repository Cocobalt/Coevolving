"""Check isolation and provenance needed to interpret the strategy interventions."""
import sqlite3
from tempfile import TemporaryDirectory
from pathlib import Path
import unittest

from test_feedback_strategy_foundations import Counter, Store, compact, embeddings
from continual_harness.storage import InvalidAction


class PolicyStoreTests(unittest.TestCase):
    def setUp(self):
        self.store = Store(":memory:", Counter(), embeddings)
        self.addCleanup(self.store.db.close)
        self.evidence = self.store.event("log", "user", "request", "Keep the label's original spelling.")

    def seed(self):
        return self.store.patch([dict(target=t, condition="labels", content="inspect the original spelling",
                                      sources=[self.evidence]) for t in ("task", "memory_policy", "context_policy")],
                                [], self.store.resolve, 32768, expand_sources=True)

    def test_target_filtered_before_retrieval_and_through_open(self):
        task, writer, reader = self.seed()
        private = self.store.event("log", "manager", "refine", compact({"private_policy": "specific rule"}))
        self.store.event("log", "runtime", "delivered_context", compact(["private envelope"]))
        for ref, target in ((task, "task"), (writer, "memory_policy"), (reader, "context_policy")):
            hits = self.store.search("labels", "memory", memory_target=target)
            self.assertEqual([item["ref"] for item in hits], [ref])
        self.assertFalse(list(self.store.open(reader, public_only=True, memory_target="task")))
        self.assertFalse(list(self.store.open(private, public_only=True)))
        self.assertFalse(list(self.store.open_case(private, public_only=True)))
        self.assertTrue(all(row["role"] == "user" for row in self.store.open(self.evidence, neighbors=True, public_only=True)))
        self.assertFalse(any(self.store.resolve(hit["ref"])["role"] in ("manager", "runtime")
                             for hit in self.store.search("specific rule", "source", public_only=True)))
        with self.assertRaises(InvalidAction):
            self.store.patch([dict(condition="scope", content="task", sources=[self.evidence])], [writer],
                             self.store.resolve, 32768, expand_sources=True, writable_targets={"task"})
        self.assertEqual(self.store.db.execute("SELECT count(*) FROM memories WHERE active=1").fetchone()[0], 3)
        with self.assertRaises(InvalidAction):
            self.store.patch([dict(ref=task, target="memory_policy", condition="all", content="new", sources=[self.evidence])],
                             [], self.store.resolve, 32768)
        legacy, = self.store.patch([dict(condition="labels", content="private diagnosis", sources=[private])],
                                   [], self.store.resolve, 32768)
        self.assertFalse(self.store.visible_ref(legacy, memory_target="task", public_only=True))
        hits = self.store.search("private diagnosis", "memory", memory_target="task", public_only=True)
        self.assertEqual([entry["ref"] for entry in hits], [task])

    def test_outcome_binds_to_delivered_summary_and_exact_answer(self):
        task, writer, reader = self.seed()
        s = self.store
        def decision(role, **kwargs):
            return s.event("live", "manager", role, compact(dict(status="accepted", **kwargs)))
        def answer(decision_ref, text):
            context = s.event("live", "runtime", "delivered_context", "[]", reply_to=decision_ref)
            answer = s.event("live", "assistant", "answer", "answer", reply_to=context)
            return s.event("live", "user", "feedback", compact(dict(text=text)), reply_to=answer)
        write = decision("refine", policy_loaded=[writer], policy_adopted=[writer], changed=[task])
        select = decision("prepare", policy_loaded=[reader], policy_adopted=[reader],
                          selected=[{"text":"short", "sources":[task, self.evidence]}])
        yes = answer(select, "This label is right.")
        other = answer(decision("prepare", policy_loaded=[reader], policy_adopted=[], selected=[]), "Unrelated correction.")
        self.assertNotEqual(yes, other)
        pairs = s.feedback_for_memory(s.resolve(task))
        self.assertEqual([p["feedback_ref"] for p in pairs], [yes])
        self.assertFalse(pairs[0]["cited"])
        history = s.policy_history(writer)
        self.assertEqual(history[0]["decision"], write)
        self.assertEqual(history[0]["outcomes"][0]["via"], [task])
        self.assertEqual(history[0]["outcomes"][0]["feedback_ref"], yes)
        history = s.policy_history(reader)
        self.assertFalse(history[0]["adopted"])
        self.assertEqual(history[1]["outcomes"][0]["feedback_ref"], yes)

    def test_versioned_exclusions_are_not_positive_retrieval_evidence(self):
        s = self.store
        def feedback(req, text):
            return s.event(req, "user", "feedback", compact(dict(text=text)))
        a = feedback("a", "Mention units in reports.")
        b = feedback("b", "Leave numeric fields bare.")
        c = feedback("c", "Skip units already present in the header.")
        opts = dict(scoped="compact", expand_sources=True, preserve_unchanged_sources=True)
        body = dict(binding=dict(scope="logical", keys={}), condition="Reports",
                    content="Include units.", sources=[a])
        rule = dict(body, avoid="Numeric fields", avoid_sources=[b])
        first, = s.patch([rule], [], s.resolve, 32768, **opts)
        self.assertEqual(s.tasks_for_feedback(a), [first])
        self.assertEqual(s.tasks_for_feedback(b), [])
        self.assertEqual(s.resolve(first)["avoid_sources"], [b])
        self.assertEqual(s.db.execute("SELECT text FROM docs WHERE ref=?", (first,)).fetchone()[0],
                         "Reports\nInclude units.")
        writer = s.event("later", "manager", "refine", compact(dict(
            role="refine", status="accepted", base_harness="scoped_induction_feedback",
            edits=[dict(ref=first, op="add")])))
        self.assertEqual(s.db.execute("SELECT decision FROM feedback_writers WHERE ref=?", (first,)).fetchone()[0],
                         int(writer[1:]))
        update = dict(body, ref=first, avoid="Header already includes units", avoid_sources=[c])
        with self.assertRaises(InvalidAction):
            s.patch([update], [], s.resolve, s.memory_usage(), **opts)
        self.assertTrue(s.resolve(first)["active"])
        second, = s.patch([update], [], s.resolve, 32768, **opts)
        self.assertEqual(s.resolve(second)["avoid_sources"], [c])
        self.assertEqual(s.resolve(first)["avoid"], "Numeric fields")
        restored = s.fork()
        self.addCleanup(restored.db.close)
        self.assertEqual(restored.invalidate_source(b, "withdrawn"), [])
        self.assertEqual(restored.invalidate_source(c, "withdrawn"), [second])
        self.assertFalse(restored.visible_ref(second, public_only=True))
        self.assertEqual(restored.tasks_for_feedback(a), [])
        self.assertTrue(s.visible_ref(second, public_only=True))

    def test_exclusions_require_logical_scope_and_survive_source_only_edits(self):
        s = self.store
        binding = dict(scope="logical", keys={})
        body = dict(condition="Reports", content="Mention units.", avoid="Single numeric value",
                    sources=[self.evidence])
        with self.assertRaises(InvalidAction):
            case = dict(scope="case", keys=dict(task_object="A"))
            s.patch([dict(body, binding=case)], [], s.resolve, 32768, scoped="compact")
        opts = dict(scoped="compact", preserve_unchanged_sources=True)
        extra = s.event("other", "user", "feedback", compact(dict(text="Use units.")))
        rule = dict(body, target="context_policy", binding=binding, sources=[self.evidence, extra])
        first, = s.patch([rule], [], s.resolve, 32768, **opts)
        withdrawal = dict(ref=first, binding=binding, sources=[extra],
                          withdraw=dict(refs=[self.evidence], reason="Unrelated source"))
        second, = s.patch([withdrawal], [], s.resolve, 32768, **opts)
        self.assertEqual(s.resolve(second)["avoid"], rule["avoid"])
        self.assertEqual(s.resolve(second)["sources"], [extra])

    def test_legacy_file_and_serialized_snapshot_migrate_as_task(self):
        with TemporaryDirectory() as folder:
            p=Path(folder)/"old.sqlite"
            with sqlite3.connect(p) as db:
                db.execute("CREATE TABLE memories(id INTEGER,version INTEGER,active INTEGER,condition TEXT, "
                           "content TEXT,sources TEXT,PRIMARY KEY(id,version))")
                db.execute("INSERT INTO memories VALUES(1,1,1,'a','b','[]')")
            old=Store(p,Counter(),embeddings)
            try:
                self.assertEqual(old.resolve("m1@1").get("target","task"),"task")
                old.db.execute("DROP INDEX active_target")
                old.db.execute("ALTER TABLE memories DROP COLUMN target")
                old.db.execute("ALTER TABLE memories DROP COLUMN avoid")
                old.db.execute("ALTER TABLE memories DROP COLUMN avoid_sources")
                old.db.execute("DROP TABLE delivery_inputs")
                image=old.snapshot()
            finally:
                old.db.close()
            restored=Store.from_snapshot(image,Counter(),embeddings)
            try:
                self.assertEqual(restored.db.execute("SELECT target FROM memories").fetchone()[0],"task")
                self.assertEqual(restored.resolve("m1@1")["content"],"b")
                self.assertNotIn("avoid", restored.resolve("m1@1"))
            finally:
                restored.db.close()


if __name__ == "__main__":
    unittest.main()
