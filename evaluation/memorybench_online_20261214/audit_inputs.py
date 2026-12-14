"""Inspect exact message inclusion in cached DeepSeek prompts. Export counts only."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path


def read(p):
    return json.loads(p.read_bytes())


def inspect(item):
    p, cache, s, online = item
    n, i, digest = s["dataset"], str(s["test_idx"]), s["answer_sha256"]
    req = read(p / n / f"{i}.json")
    if online:
        messages = req["request"]
    else:
        messages = req["messages"] if req["read_policy"] == "vanilla" else req["dialog"][:-1]
    assert [m["role"] for m in messages] == ["system", "user"]
    metrics = read(cache / n / i / f"{digest}.json")["metrics"]
    assert metrics["llm_judge_score"] == s["score"]
    return Counter(n=1, **{m["role"]: int(m["content"] in metrics["judge_prompt"]) for m in messages})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--online", required=True, type=Path)
    p.add_argument("--offline", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    result = {}
    with ThreadPoolExecutor(max_workers=12) as pool:
        for n, group, d in [("JuDGE", "Short-Long", "Legal"), ("LimitGen-Syn", "Long-Short", "Academic&Knowledge")]:
            result[n] = {}
            for tag in ["vanilla", "case_rag", "v6", "base_tf", "step_00", "step_01", "step_10"]:
                online = tag.startswith("step")
                if online:
                    folder = args.online / "memorybench" / d / tag
                    cache, inputs = args.online / "judgments", folder / "test"
                else:
                    folder = args.offline / "outputs" / tag / group
                    cache, inputs = args.offline / "judgments" / group, folder / "answers"
                scores = [s for s in read(folder / "verified_scores.json") if s["dataset"] == n]
                assert len(scores) == 50
                counts = Counter(n=0, system=0, user=0)
                for row in pool.map(inspect, [(inputs, cache, s, online) for s in scores]):
                    counts.update(row)
                result[n][tag] = counts
                print(n, tag, counts)
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
