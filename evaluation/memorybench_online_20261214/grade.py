"""Score held-out first answers or replay arms in a separate process. Never update a bank."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path

import httpx

from evaluation.common import ROOT, load, save
from evaluation.score_memorybench import MODEL, BlindJudge, JudgeUnavailable, official_evaluators, valid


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
    else:
        for p in sorted((args.work_dir / "memorybench").glob("*/step_*/test_predicts.json")):
            for r in load(p):
                yield p.parent.parent.name + "/" + p.parent.name, r["dataset"], r["test_idx"], r["response"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--work-dir", type=Path)
    src.add_argument("--replay", type=Path)
    parser.add_argument("--judge-code", type=Path, default=ROOT / "benchmarks/MemoryBench/judge")
    parser.add_argument("--data-root", type=Path, default=ROOT / "benchmarks/MemoryBench/balanced")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--base-url", default=os.environ.get("EVALUATE_BASE_URL"))
    parser.add_argument("--prompt-mode", required=True, choices=("last-user", "upstream"))
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    if not args.base_url:
        parser.error("Set EVALUATE_BASE_URL or --base-url")
    items = list(records(args))
    if not items:
        parser.error("No predictions found")
    root = args.output / args.prompt_mode
    settings = dict(model=args.model, prompt=args.prompt_mode, rubric=str(args.judge_code.resolve()))
    if (root / "settings.json").exists() and load(root / "settings.json") != settings:
        raise ValueError("Use another output directory for a new judge configuration")
    save(root / "settings.json", settings)
    unique, slots = {}, []
    for arm, name, idx, text in items:
        digest = hashlib.sha256(text.encode()).hexdigest()
        unique[name, idx, digest] = text
        slots.append((arm, (name, idx, digest)))
    token = os.environ.get("EVALUATE_API_KEY")
    headers = {"Authorization": "Bearer " + token} if token else {}
    with httpx.Client(headers=headers, timeout=120, trust_env=False) as client:
        judge = CheckedJudge(client, args.base_url, args.model)
        datasets = official_evaluators(args, judge, sorted({k[0] for k in unique}))

        def evaluate(k):
            name, idx, digest = k
            path = root / "cache" / name / str(idx) / (digest + ".json")
            if path.exists():
                result = load(path)
                if result["answer_sha256"] == digest and valid(result["score"]):
                    return result["score"]
            ds = datasets[name]
            data = ds.get_data(idx)
            metrics = ds.evaluate_single(prompt_for(data, args.prompt_mode), data["info"], unique[k])
            score = metrics.get("llm_judge_score")
            if (not valid(score) or ds._contains_judge_error(metrics) or metrics.get("semantic_alignment_error")
                    or metrics.get("judge_reason", "").startswith("Judge failed") or (name == "NFCats" and score == 0)):
                raise ValueError(f"Unusable judgment for {name}/{idx}")
            save(path, dict(answer_sha256=digest, score=score, metrics=metrics))
            return score

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            scores = dict(zip(unique, pool.map(evaluate, unique), strict=True))
    result = [dict(arm=arm, dataset=k[0], test_idx=k[1], score=scores[k]) for arm, k in slots]
    save(root / "scores.json", result)
    print(len(result), "scores from", len(unique), "distinct question/answer pairs")


if __name__ == "__main__":
    main()
