"""Score held-out first answers or replay arms in a separate process. Never update a bank."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path

import httpx

from evaluation.common import ROOT, load, save
from evaluation.score_memorybench import MODEL, BatchLimit, BlindJudge, JudgeUnavailable, official_evaluators, valid, judge_key, judge_profile


class CheckedJudge(BlindJudge):
    def generate_response(self, messages, **options):
        options.setdefault("max_tokens", 4096)
        text = super().generate_response(messages, **options)
        if 'Your answer can only be "Correct" or "Wrong"' in messages[-1]["content"]:
            if text.strip().lower().rstrip(".") not in ("correct", "wrong"):
                raise JudgeUnavailable("Malformed DialSim verdict")
        return text


def prompt_for(data, mode):
    if data.get("input_prompt"):
        return data["input_prompt"]
    messages = data["input_chat_messages"]
    # Historical adapter for exact protocol comparison. Upstream passes the full list.
    return messages[-1]["content"] if mode == "last-user" else messages


def records(args):
    if args.replay:
        for p in sorted((args.replay / "questions").glob("*/*.json")):
            r = load(p)
            for arm, a in r["answers"].items():
                yield arm, r["dataset"], r["test_idx"], a["text"]
    elif args.offline:
        for p in sorted((args.offline / "outputs").glob("*/*/predict.json")):
            for r in load(p):
                yield "offline/"+p.parent.parent.name, r["dataset"], r["test_idx"], r["response"]
    else:
        for p in sorted((args.work_dir / "memorybench").glob("*/step_*/test_predicts.json")):
            if args.step and int(p.parent.name.split("_")[-1]) not in args.step:
                continue
            for r in load(p):
                yield p.parent.parent.name + "/" + p.parent.name, r["dataset"], r["test_idx"], r["response"]


def main(argv=None, *, api_key=None):
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--work-dir", type=Path)
    src.add_argument("--replay", type=Path)
    src.add_argument("--offline", type=Path)
    parser.add_argument("--step", type=int, nargs="+")
    parser.add_argument("--dataset", nargs="+")
    parser.add_argument("--judge-revision", default="")
    protocol = parser.add_mutually_exclusive_group()
    protocol.add_argument("--local-27b", action="store_true",
                          help="Qwen3.5-27B with seed 42 and an 8192-token minimum, retry at 16384 on truncation")
    protocol.add_argument("--aihub", action="store_true",
                          help="DeepSeek V4 Flash via AIHub standard chat, reasoning disabled")
    parser.add_argument("--data-revision", default="balanced")
    parser.add_argument("--judge-code", type=Path, default=ROOT / "benchmarks/MemoryBench/judge")
    parser.add_argument("--data-root", type=Path, default=ROOT / "benchmarks/MemoryBench/balanced")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model")
    parser.add_argument("--base-url", default=os.environ.get("EVALUATE_BASE_URL"))
    parser.add_argument("--prompt-mode", default="upstream", choices=("last-user", "upstream"))
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--record-filtered", action="store_true",
                        help="Keep AIHub policy refusals separate from valid judgments")
    parser.add_argument("--rpm",type=int)
    parser.add_argument("--tpm",type=int)
    args = parser.parse_args(argv)
    if args.model is None:
        args.model = "deepseek-v4-flash" if args.aihub else MODEL
    if args.aihub and args.model != "deepseek-v4-flash":
        parser.error("--aihub requires --model deepseek-v4-flash")
    if not args.base_url:
        parser.error("Set EVALUATE_BASE_URL or --base-url")
    if args.step and not args.work_dir:
        parser.error("--step requires --work-dir")
    items = [row for row in records(args) if not args.dataset or row[1] in args.dataset]
    if not items:
        parser.error("No predictions found")
    root = args.output / args.prompt_mode
    if args.local_27b and args.model != "Qwen3.5-27B":
        parser.error("--local-27b requires --model Qwen3.5-27B")
    settings = dict(prompt=args.prompt_mode, **judge_profile(args, limit=8192 if args.local_27b else 4096))
    if args.local_27b:
        settings.update(seed=42, retry_on_length=16384)
    if (root / "settings.json").exists() and load(root / "settings.json") != settings:
        raise ValueError("Use another output directory for a new judge configuration")
    save(root / "settings.json", settings)
    unique, slots = {}, []
    for arm, name, idx, text in items:
        digest = hashlib.sha256(text.encode()).hexdigest()
        unique[name, idx, digest] = text
        slots.append((arm, (name, idx, digest)))
    token = api_key if api_key is not None else os.environ.get("EVALUATE_API_KEY")
    headers = {"Authorization": "Bearer " + token} if token else {}
    with httpx.Client(headers=headers, timeout=1200 if args.local_27b else 120, trust_env=False) as client:
        judge = CheckedJudge(client, args.base_url, args.model, aihub=args.aihub)
        judge.local_27b = args.local_27b
        if args.aihub:
            judge.usage_path = root / "judge_usage.jsonl"
            if args.rpm and args.tpm:
                judge.limit = BatchLimit(args.rpm,args.tpm)
        datasets = official_evaluators(args, judge, sorted({k[0] for k in unique}))

        def evaluate(k):
            name, idx, digest = k
            ds = datasets[name]
            data = ds.get_data(idx)
            prompt = prompt_for(data, args.prompt_mode)
            fingerprint = judge_key(settings, name, idx, prompt, data["info"], unique[k])
            path = root / "cache" / name / str(idx) / (fingerprint + ".json")
            if path.exists():
                result = load(path)
                if result["answer_sha256"] == digest and valid(result["score"]):
                    return result["score"]
            marker = root / "unavailable" / name / str(idx) / (fingerprint + ".json")
            if args.record_filtered and args.aihub and marker.exists():
                return None
            try:
                metrics = ds.evaluate_single(prompt, data["info"], unique[k])
            except JudgeUnavailable as exc:
                if not (args.record_filtered and args.aihub and str(exc) == "AIHub HTTP 400 gateway 3007"):
                    raise
                save(marker, dict(answer_sha256=digest, code=3007))
                return None
            score = metrics.get("llm_judge_score")
            if (not valid(score) or ds._contains_judge_error(metrics) or metrics.get("semantic_alignment_error")
                    or metrics.get("judge_reason", "").startswith("Judge failed") or (name == "NFCats" and score == 0)):
                raise ValueError(f"Unusable judgment for {name}/{idx}")
            save(path, dict(answer_sha256=digest, score=score, metrics=metrics))
            return score

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            scores = dict(zip(unique, pool.map(evaluate, unique), strict=True))
    result = [dict(arm=arm, dataset=k[0], test_idx=k[1], score=scores[k])
              for arm, k in slots if scores[k] is not None]
    suffix = "" if not (args.dataset or args.step) else "_" + hashlib.sha256(
        repr((args.dataset,args.step, [v[0] for v in slots])).encode()).hexdigest()[:12]
    if args.record_filtered:
        missing = [dict(arm=arm, dataset=k[0], test_idx=k[1], code=3007)
                   for arm, k in slots if scores[k] is None]
        save(root / ("filtered" + suffix + ".json"), missing)
        print(len(missing), "filtered slots excluded")
    save(root / ("scores" + suffix + ".json"), result)
    print(len(result), "scores from", sum(s is not None for s in scores.values()), "distinct question/answer pairs")


if __name__ == "__main__":
    main()
