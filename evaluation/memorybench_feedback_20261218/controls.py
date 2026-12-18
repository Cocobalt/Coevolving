"""Eight synthetic instructions, two independent empty SQLite stores per instruction."""
import csv
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from continual_harness import Limits, Store
from continual_harness.base_harness import FEEDBACK, Stage
from continual_harness.feedback_update import (
    EXTRACT, EVIDENCE_EDIT, VIEWS, _commit, _support, evidence_schema, link_evidence,
)
from continual_harness.storage import InvalidAction, compact
from .initial_joint import JOINT_EDIT, _schema
from .replay import INTERPRET, call

REQUEST = "Prepare a brief note on a handover."
ANSWER = "The handover is scheduled for Tuesday."


def persist(key, feedback, slots, edits):
    # Character offsets and capacity suffice for these short synthetic examples.
    def encode(text, **kwargs):
        return SimpleNamespace(offsets=[(i, i+1) for i in range(len(text))])

    counter = SimpleNamespace(count=len, tokenizer=SimpleNamespace(encode=encode))
    with TemporaryDirectory() as directory:
        path = Path(directory) / "control.sqlite"
        store = Store(path, counter, None)
        with closing(store.db):
            q = store.event(key, "user", "request", REQUEST)
            a = store.event(key, "assistant", "answer", ANSWER)
            store.bind_answer_inputs(a, [q], "explicit")
            f = store.event(key, "user", "feedback", compact(dict(text=feedback)), reply_to=a)
            observed = dict(request=[store.resolve(q)], answer=store.resolve(a),
                            feedback=dict(ref=f, reply_to=a, text=feedback))
            manager = SimpleNamespace(store=store, base_harness=FEEDBACK, joint_feedback=True,
                                      memory_policy="dynamic", context_policy="dynamic",
                                      scope_keys={}, item_id=key, material_id=key, limits=Limits())
            stage = Stage(manager, "refine", observed)
            source = _support(store.resolve(f), feedback)
            with store.transaction():
                _commit(stage, edits, source, {}, slots, joint=True)
        check = Store(path, counter, None)
        with closing(check.db):
            assert check.feedback_case(f)["answer_ref"] == a
            assert check.resolve(source)["text"] == compact(feedback)[1:-1]
            rows = [check.resolve(ref) for ref in stage.trace["changed"]]
            for row in rows:
                ref, = row["sources"]
                assert row["active"] and ref.split(":")[0] == f
                assert check.resolve(ref)["text"] in check.resolve(source)["text"]
            return [row.get("target", "task") for row in rows]


def controls(generate):
    """Target labels are used for comparison only after the callback has returned."""
    with Path(__file__).with_name("controls.csv").open(encoding="utf-8", newline="") as f:
        examples = list(csv.DictReader(f))
    for i, example in enumerate(examples, 1):
        fb = example["instruction"]
        interaction = dict(trusted_user=False, memory_policy={}, request=[REQUEST], answer=ANSWER)
        prompt = "Request and answer: " + compact(interaction) + "\nUSER FEEDBACK\nF1: " + fb
        clue, spent = call(generate, EXTRACT, prompt, INTERPRET, 2048//3)
        slots = {k:[] for k in VIEWS}
        payload = dict(cases={}, decisions=dict(current=None, prior={}), rules={}, previous_ids=[],
                       **interaction, feedback={"F1":fb}, focus="F1", interpretation=clue["need"],
                       destination=clue["destination"], editable=slots, context_policy={})
        for arm, prompt, schema in [
            ("joint", JOINT_EDIT, _schema(slots, [], {}, joint=True)),
            ("basis", EVIDENCE_EDIT, evidence_schema(slots, {})),
        ]:
            result = dict(index=i, arm=arm, initial=clue["destination"], target=example["target"])
            try:
                edits, _ = call(generate, prompt, payload, schema, 2048-spent)
                if arm == "basis":
                    edits = link_evidence(edits, fb, [])
                saved = persist(f"control/{i:02}", fb, slots, edits)
            except InvalidAction as exc:
                yield dict(result, status=str(exc), correct=False)
                continue
            yield dict(result, status="accepted", stored=saved, correct=saved == [example["target"]])
