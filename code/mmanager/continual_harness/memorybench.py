"""MemoryBench adapter. Only the feedback environment receives the private dataset row."""
from __future__ import annotations

import ast
import json
from pathlib import Path
import re

from .policy import CURRENT_POLICY
from .runtime import Feedback, public_messages
from .storage import compact


def decode(value):
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return ast.literal_eval(value)


def native_actions(rows):
    offset = int(any(row.get("round") == 0 for row in rows))
    by_round = {}
    for row in rows:
        values = row.get("implicit_actions", row.get("implicit_action", []))
        if isinstance(values, str):
            values = [values]
        by_round[int(row["round"]) + offset] = tuple(
            action for action in (values or []) if action in ("like", "dislike", "copy"))
    return by_round


def shared_log(harness, dataset_name, row, *, key=None):
    corpus = dataset_name.lower().startswith(("locomo-", "dialsim-"))
    suffix = "_bm25" if corpus else ""
    recorded = decode(row["dialog" + suffix])
    messages = public_messages(recorded)
    actions = native_actions(decode(row["implicit_feedback" + suffix]) or [])
    if key is None:
        key = "train/" + str(row["test_idx"])
    if harness.policy_version == CURRENT_POLICY:
        prompt = initial_messages(row)
        # NFCats and BM25 logs can contain a different rendered input. Keep the text the
        # historical actor actually saw. Only the initial role sequence sets the boundary.
        roles = [m["role"] for m in messages[:len(prompt)]]
        if roles != [m["role"] for m in prompt]:
            raise ValueError(f"Recorded dialog has a different initial role sequence: {dataset_name}/{key}")
        return harness.ingest_dialog(key, messages, actions, initial_count=len(prompt),
                                     feedback_protocol="memorybench")
    return harness.ingest_dialog(key, messages, actions)


def initial_messages(row):
    if row.get("input_prompt"):
        return [{"role": "user", "content": row["input_prompt"]}]
    return public_messages(decode(row["input_chat_messages"]))


def online_request(harness, dataset, row, simulator):
    def feedback(dialog):
        stop, text, implicit = simulator.get_feedback(messages=dialog, data=row, dataset_instance=dataset)
        action = getattr(implicit, "value", implicit)
        if not text and action in (None, "none") and stop:
            return None
        return Feedback(text or "", (action,) if action in ("like","dislike","copy") else (), not stop)
    return harness.serve("train/" + str(row["test_idx"]), initial_messages(row), feedback,
                         max_tokens=dataset.max_output_len)


def readout(harness, dataset, row):
    return harness.serve("test/" + str(row["test_idx"]), initial_messages(row),
                         max_tokens=dataset.max_output_len, frozen=True)


def load_background(harness, dataset):
    """Expose the same public corpus before service starts, independently of derived memory."""
    for key, body in dataset.background():
        def archive():
            harness.store.event(key, "source", "corpus", body)
            return {"request_id": key}
        harness._once(key, body, archive)


class _UnusableJudgment(BaseException):
    """Escape native evaluators that otherwise turn API failures into a numeric grade."""


def _checked_judge(name, generate):
    def checked(*args, **kwargs):
        try:
            text = generate(*args, **kwargs)
        except Exception as exc:
            raise _UnusableJudgment("judge request failed") from exc
        if not isinstance(text, str) or not text.strip():
            raise _UnusableJudgment("empty judge response")
        if name == "NFCats":
            rating = text.split("###Score of the answer:")[-1].strip()
            if not re.fullmatch(r"[1-5][.]?", rating):
                raise _UnusableJudgment("missing native 1–5 rating")
        if name.startswith("DialSim-") and text.strip().lower() not in {"correct", "wrong", "correct.", "wrong."}:
            raise _UnusableJudgment("missing Correct/Wrong decision")
        return text
    return checked


class LocalDataset:
    """Load exactly the requested columns from the vendored Arrow split, including on resume."""
    def __init__(self, name, root, benchmark_root):
        import pyarrow as pa
        self.name, self.root = name, Path(root)
        self.config = json.loads((benchmark_root / "configs/datasets/each.json").read_text())[name]
        self.max_output_len = self.config.get("max_output_len") or 8192
        self.tables, self.ids, self.location = {}, {}, {}
        self.evaluator = None
        for split in ("train", "test"):
            directory = self.root / "dataset" / name / split
            state = json.loads((directory / "state.json").read_text())
            tables = [pa.ipc.open_stream(pa.memory_map(str(directory / shard["filename"]))).read_all()
                      for shard in state["_data_files"]]
            table = pa.concat_tables(tables)
            self.tables[split] = table
            self.ids[split] = table["test_idx"].to_pylist()
            for index, key in enumerate(self.ids[split]):
                if key in self.location:
                    raise ValueError(f"Duplicate official ID {key}")
                self.location[key] = (split, index)

    def row(self, key, mode):
        split, index = self.location[key]
        table = self.tables[split]
        common = ["test_idx", "dataset_name", "lang"]
        prompt_fields = [k for k in ("input_prompt", "input_chat_messages") if k in table.column_names]
        if mode == "shared-log":
            suffix = "_bm25" if self.name.lower().startswith(("locomo-", "dialsim-")) else ""
            fields = common + prompt_fields + ["dialog" + suffix, "implicit_feedback" + suffix]
        else:
            fields = common + prompt_fields
            if mode == "online":
                fields.append("info")
        row = table.select(fields).slice(index, 1).to_pylist()[0]
        if "info" in row:
            row["info"] = decode(row["info"])
            if self.name.lower().startswith("locomo-"):
                info = row["info"]
                answer = info["golden_answer"]
                info["golden_answer"] = json.dumps(answer) if info["category"] == 5 else str(answer)
        return row

    def background(self):
        import re
        if not self.name.lower().startswith(("locomo-", "dialsim-")):
            return
        with (self.root / "corpus" / (self.name + ".jsonl")).open() as stream:
            for n, line in enumerate(stream):
                text = json.loads(line)["text"]
                if self.name.lower().startswith("locomo-"):
                    conv = json.loads(text)["conversation"]
                    ids = sorted(int(k[8:]) for k in conv if k.startswith("session_") and k[8:].isdigit())
                    for i in ids:
                        session = f"session_{i}"
                        yield f"corpus/{n}/{i}", compact({"time":conv[session + "_date_time"],"turns":conv[session]})
                else:
                    sessions = re.split(r"(?m)(?=^\[Date: [^\n]*?, Session #\d+\])", text)
                    for i, session in enumerate(s for s in sessions if s):
                        yield f"corpus/{n}/{i}", session

    def evaluate_single(self, **kwargs):
        # Only the isolated feedback environment or the training scorer receives the private row.
        if self.evaluator is None:
            import importlib
            import inspect
            mod, name = self.config["class_name"].rsplit(".", 1)
            base = getattr(importlib.import_module("src.dataset." + mod), name)
            class Evaluator(base):
                def _load_data(self):
                    return {"train": [], "test": []}
            params = inspect.signature(base).parameters
            evaluator = Evaluator(**{k:v for k,v in self.config.items() if k in params})
            judge = getattr(evaluator, "openai_model", None)
            if judge is not None:
                judge.generate_response = _checked_judge(self.name, judge.generate_response)
            if self.name.startswith("WritingBench-"):
                # The vendored parser accepts Python literals as a fallback to JSON.
                from src.dataset.writingbench import evaluate_benchmark
                evaluate_benchmark.eval = ast.literal_eval
            self.evaluator = evaluator
        try:
            metrics = self.evaluator.evaluate_single(**kwargs)
        except _UnusableJudgment as exc:
            raise ValueError(f"{self.name}: {exc}") from exc
        if self.name.startswith("HelloBench-"):
            rubric = metrics["checklist_evaluation"]
            ids = [r["checklist_id"] for r in rubric]
            if (not rubric or len(rubric) != len(kwargs["info"]["checklist"]) or len(set(ids)) != len(ids)
                    or any(i < 0 for i in ids) or any(r["evaluation_score"] not in (0,.25,.5,.75,1) for r in rubric)):
                raise ValueError("Incomplete HelloBench checklist judgment")
        if self.name == "LimitGen-Syn" and any(
                value in ("Error", "Invalid Message") for value in metrics["explanation_list"]):
            raise ValueError("Incomplete LimitGen judgment")
        if self.name == "IdeaBench" and (
                not isinstance(metrics["llm_rating_score"], (int, float)) or
                any("A" not in metrics[f"llm_{axis}_ranking"]["ranking"] for axis in ("novelty", "feasibility"))):
            raise ValueError("Incomplete IdeaBench judgment")
        return metrics


def feedback_environment(generate):
    from src.agent.feedback import FeedbackAgent

    class Environment(FeedbackAgent):
        def __init__(self, transport):
            self.transport = transport

        def generate_response(self, messages, **options):
            return self.transport(messages, **options)

        def get_feedback(self, messages, data, dataset_instance):
            # Use the official prompts and native corpus evaluator. A failed model call
            # must propagate rather than being converted into a fictitious user response.
            name = self._extract_dataset_name(data)
            if self._requires_dataset_based_feedback(name):
                prompt = next(m["content"] for m in messages if m["role"] == "user")
                answer = messages[-1]["content"]
                evaluate = (self._evaluate_locomo_with_instance if "locomo" in name.lower()
                            else self._evaluate_dialsim_with_instance)
                return evaluate(dataset_instance, prompt, answer, data)
            return self._generate_llm_based_feedback(messages, data, name)

    return Environment(generate)
