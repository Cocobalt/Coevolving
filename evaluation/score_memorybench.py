"""Score frozen first answers with MemoryBench's llm-as-judge rubrics."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import random
import threading
from collections import deque
import os
from pathlib import Path
import re
import sys
import time

import httpx

from .common import load, save
from .memorybench import MANIFEST, PARTITIONS, key

MODEL = "deepseek-v4.1-flash-1017-B300-elastic"
AIHUB_DECODE = {"reasoning_effort": "low"}


class JudgeUnavailable(BaseException):
    """Escape upstream handlers that convert ordinary client failures into numeric grades."""


class BatchLimit:
    """One admission clock for all grader threads. One outstanding batch per project."""
    def __init__(self, rpm, tpm):
        self.spacing, self.tpm = 60/rpm, tpm
        self.guard, self.pending, self.ready = threading.Lock(), deque(), 0.

    def reserve(self, payload):
        # Conservatively reserve a byte per input token plus the whole output.
        # Reconcile the reservation with billed tokens as soon as a reply arrives.
        estimate = len(json.dumps(payload, ensure_ascii=False).encode()) + payload["max_tokens"] + 128
        if estimate > self.tpm:
            raise JudgeUnavailable("Request exceeds the configured token window")
        while True:
            with self.guard:
                now = time.monotonic()
                while self.pending and self.pending[0][0]+60 <= now:
                    self.pending.popleft()
                delay = self.ready-now
                if estimate+sum(r[1] for r in self.pending)>self.tpm:
                    delay = max(delay, self.pending[0][0]+60-now)
                if delay <= 0:
                    entry = [now,estimate]
                    self.pending.append(entry)
                    self.ready = now+self.spacing
                    return entry
            time.sleep(delay)

    def finish(self, entry, body):
        with self.guard:
            entry[1] = int((body.get("usage") or {}).get("total_tokens") or entry[1])

    def cooldown(self, seconds):
        with self.guard:
            self.ready = max(self.ready,time.monotonic()+seconds)


class BlindJudge:
    local_27b = False
    usage_path = None
    limit = None

    def __init__(self, http, url, model, *, aihub=False):
        self.http, self.model = http, model
        self.url = url.rstrip("/") + "/chat/completions"
        self.aihub = aihub

    def request_body(self, messages, **options):
        if self.aihub:
            payload = dict(model=self.model, messages=messages, **AIHUB_DECODE,
                           max_tokens=options.get("max_tokens") or 1024)
            if options.get("response_format") is not None:
                payload["response_format"] = options["response_format"]
            return payload
        payload = dict(model=self.model, messages=messages, temperature=0, top_p=0.1, max_tokens=1024,
                       chat_template_kwargs={"enable_thinking": False, "thinking": False})
        for name in ("temperature", "top_p", "max_tokens", "response_format"):
            if options.get(name) is not None:
                payload[name] = options[name]
        if self.local_27b:
            payload.update(seed=42, max_tokens=max(8192, payload["max_tokens"]))
        return payload

    def generate_response(self, messages, **options):
        payload = self.request_body(messages, **options)
        for attempt in range(4):
            try:
                ticket = self.limit.reserve(payload) if self.limit else None
                result = self.http.post(self.url, json=payload)
                result.raise_for_status()
                body = result.json()
                if self.limit:
                    self.limit.finish(ticket,body)
                choice = body["choices"][0]
                if self.usage_path:
                    with self.usage_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(dict(model=self.model, usage=body.get("usage"),
                                                finish=choice.get("finish_reason"))) + "\n")
                if self.aihub and choice.get("finish_reason") != "stop":
                    if choice.get("finish_reason")=="length" and payload["max_tokens"] < 16384 and attempt < 3:
                        payload["max_tokens"]=16384
                        continue
                    raise JudgeUnavailable("Incomplete AIHub verdict")
                if self.local_27b:
                    if choice.get("finish_reason") == "length" and payload["max_tokens"] < 16384 and attempt < 3:
                        payload["max_tokens"] = 16384
                        continue
                    if choice.get("finish_reason") != "stop" or body.get("model") != self.model:
                        raise JudgeUnavailable("Incomplete response or unexpected local model")
                text = choice["message"]["content"]
                if not isinstance(text, str) or not text.strip():
                    raise ValueError("Empty judge response")
                if (options.get("response_format") is None and
                        messages[-1]["content"].rstrip().endswith("###Score of the answer:") and
                        not re.search(r"\b[1-5]\b", text.split("###Score of the answer:")[-1])):
                    raise ValueError("Missing native NFCats rating")
                return text
            except (ValueError, KeyError, IndexError, httpx.HTTPError) as exc:
                if self.aihub and isinstance(exc,httpx.HTTPStatusError):
                    response = exc.response
                    status = response.status_code
                    try:
                        gateway = int(response.json().get("error",{}).get("code") or 0)
                    except (AttributeError,TypeError,ValueError):
                        gateway = 0
                    retry = status in (429,500,502,503,504)
                    if gateway:
                        retry &= gateway in {1001,1006,1008,1009,1010,1011,1012,1013,1030,2007,
                                              3000,3001,3002,3003,3004,3006,3007,3008,3009,3010,3011,3012}
                    if not retry:
                        raise JudgeUnavailable(f"AIHub HTTP {status} gateway {gateway}") from None
                    wait = response.headers.get("Retry-After","")
                    seconds = float(wait) if wait.isdigit() else random.uniform(0,min(30,2**attempt))
                    if self.limit:
                        self.limit.cooldown(max(self.limit.spacing,seconds))
                    if attempt<3:
                        time.sleep(seconds)
                        continue
                if attempt == 3:
                    code = f" {exc.response.status_code}" if isinstance(exc, httpx.HTTPStatusError) else ""
                    raise JudgeUnavailable(f"Judge call failed ({type(exc).__name__}{code})") from None
                time.sleep(2 ** attempt)


def official_evaluators(args, judge, names):
    import pyarrow as pa
    os.environ["MEMORY_BENCH_PATH"] = str(args.data_root.resolve())
    os.environ["PYTHON_DOTENV_DISABLED"] = "1"
    sys.path.insert(0, str(args.judge_code.resolve()))
    import memorybench
    from src.dataset import utils
    from src.llms import LlmFactory
    if Path(memorybench.__file__).resolve() != args.judge_code.resolve() / "memorybench.py":
        raise RuntimeError("Unexpected MemoryBench judge checkout")

    def from_arrows(name):
        data = {}
        for split in ("train", "test"):
            folder = args.data_root / "dataset" / name / split
            rows = []
            for part in load(folder / "state.json")["_data_files"]:
                with pa.memory_map(str(folder / part["filename"])) as shard:
                    rows.extend(utils.convert_str_to_obj(row) for row in pa.ipc.open_stream(shard).read_all().to_pylist())
            data[split] = rows
        return dict(dataset_name=name, dataset=data, corpus=None, session_cnt=None)

    utils.load_from_hf = from_arrows
    LlmFactory.create = staticmethod(lambda *args, **kwargs: judge)
    return {n: memorybench.load_single_dataset(n, True) for n in names}


def judge_profile(args, *, limit):
    # Changes to a task rubric or metric implementation invalidate old decisions.
    base = args.judge_code.resolve()
    code = hashlib.sha256()
    for f in sorted(base.rglob("*")):
        if f.is_file() and f.suffix in (".py",".json",".yaml",".yml",".jinja",".txt",".md") and (
                f == base / "memorybench.py" or f.relative_to(base).parts[0] in ("configs","src","prompts")):
            code.update(str(f.relative_to(base)).encode())
            code.update(f.read_bytes())
    decode = (dict(provider="aihub", retry_on_length=16384, **AIHUB_DECODE) if getattr(args, "aihub", False)
              else dict(temperature=0, top_p=0.1, thinking=False))
    return dict(model=args.model, revision=getattr(args,"judge_revision",""),
                endpoint=hashlib.sha256(args.base_url.encode()).hexdigest(),
                data_revision=args.data_revision, rubric=code.hexdigest(),
                max_tokens=limit, **decode)


def judge_key(profile, name, idx, prompt, info, answer):
    obj = [profile, name, idx, prompt, info, answer]
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def valid(score):
    return type(score) in (int, float) and math.isfinite(score) and 0 <= score <= 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--judge-code", type=Path, required=True, help="Upstream llm-as-judge checkout")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--group", choices=PARTITIONS, required=True)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--judge-revision", default="")
    parser.add_argument("--data-revision", default="balanced")
    parser.add_argument("--base-url", default=os.environ.get("EVALUATE_BASE_URL"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if not args.base_url or args.workers < 1:
        parser.error("Set EVALUATE_BASE_URL or --base-url and use a positive --workers")
    answers = load(args.predictions)
    spec = load(args.manifest)["groups"][args.group]
    if ([key(r) for r in answers] != [key(r) for r in spec["test"]] or
            any(not r["response"].strip() for r in answers)):
        parser.error("Predictions must contain one non-empty answer per question in manifest order")
    out = args.predictions.parent / "grading"
    token = os.environ.get("EVALUATE_API_KEY")
    headers = {"Authorization": "Bearer " + token} if token else {}
    with httpx.Client(timeout=120, headers=headers) as client:
        models = official_evaluators(args, BlindJudge(client, args.base_url, args.model), spec["datasets"])
        profile = judge_profile(args, limit=1024)
        def grade(row):
            final = row["response"]
            native = models[row["dataset"]]
            data = native.get_data(row["test_idx"])
            prompt = data.get("input_prompt") or data["input_chat_messages"]
            fingerprint = judge_key(profile, row["dataset"], row["test_idx"], prompt, data["info"], final)
            path = out / "scores" / key(row) / (fingerprint + ".json")
            digest = hashlib.sha256(final.encode()).hexdigest()
            if path.is_file():
                cached = load(path)
                if cached["model"] == args.model and cached["answer_sha256"] == digest and valid(cached["score"]):
                    return cached["score"]
            metrics = native.evaluate_single(prompt, data["info"], final)
            score = metrics["llm_judge_score"]
            if (not valid(score) or native._contains_judge_error(metrics) or metrics.get("semantic_alignment_error")
                    or metrics.get("judge_reason", "").startswith("Judge failed")
                    or (row["dataset"] == "NFCats" and score == 0)):
                raise ValueError(f"Invalid official judgment for {key(row)}")
            save(path, dict(model=args.model, profile=profile, answer_sha256=digest, score=score, metrics=metrics))
            return score
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            scores = list(pool.map(grade, answers))
    result = dict(group=args.group, model=args.model, n=len(scores), mean=sum(scores) / len(scores),
                  predictions_sha256=hashlib.sha256(args.predictions.read_bytes()).hexdigest())
    save(out / "score.json", result)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
