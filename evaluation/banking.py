"""Run Banking L1 W0–W3 with 12 serving episodes per memory update."""
import argparse
from collections import Counter
import fcntl
import hashlib
from importlib.resources import files
import json
import os
import threading
import time

from .common import ACTOR_DECODE, Harness, index_history, load, model_arguments, save, write_bytes
from continual_harness.storage import compact
from continual_harness.runtime import render_actor_messages
from servelearnbench import llm, protocol, runner, scoring
from servelearnbench.methods import Method


class BankingMemory(Method):
    name = "MManager"
    learns = True
    block_size = 12

    def __init__(self, out, scenario, args):
        self.out = out
        self.factory = Harness(args, out, dict(scenario=scenario, block_size=self.block_size,
                                         protocol="public_episode_record", max_tokens=protocol.MAX_TOKENS))
        self.local = threading.local()
        self.blocks = out / "blocks"
        self.blocks.mkdir(exist_ok=True)
        self.published = 0

    def setup(self, bundle):
        self.system = bundle["meta"]["system_prompt"]
        with self.factory.open() as harness:
            self.frozen = harness.store.snapshot()

    def config(self):
        return dict(method=self.name, block_size=self.block_size, actor_decode=ACTOR_DECODE)

    def messages(self, instruction):
        return [dict(role="system", content=self.system), dict(role="user", content=instruction)]

    def context(self, task, phase, window):
        original = self.messages(task.instruction)
        with self.factory.open(self.frozen) as harness, harness.store.transaction(discard=True):
            state = harness._start(f"{phase}/{task.task_id}", original, protocol.MAX_TOKENS)
            decision = state["decisions"][0]
            trace = json.loads(harness.store.resolve(decision["ref"])["text"])
            self.local.prepared = dict(view=state["view"], supplement=state["supplement"], renderer=harness.actor_rendering,
                                       trace=trace, memory_through=self.published)
        self.local.instruction = task.instruction
        return ""

    def row_extra(self, task, phase, window):
        return {"mmanager_prepare": self.local.prepared}

    def refine(self, harness, episode):
        key = "serving/" + episode.task_id
        prepared = episode.prepared
        original = self.messages(episode.instruction)
        header = f"INSTRUCTION: {episode.instruction}\n"
        body, sep, outcome = episode.record.rpartition("\n")
        if not sep or outcome != protocol.score_line(episode.reward) or not body.startswith(header):
            raise ValueError(f"Unexpected public episode record for {key}")
        trajectory = body[len(header):].strip()
        if not trajectory or prepared["memory_through"] != self.published:
            raise ValueError(f"Missing trajectory or unexpected serving prefix for {key}")

        def publish():
            request = [harness._event(key, m["role"], "request", m["content"]) for m in original]
            decisions = []
            pref = harness._record_decision(key, "prepare", prepared["trace"], decisions)
            delivered = render_actor_messages(original, prepared["supplement"], mode=prepared.get("renderer","legacy"))
            context = harness.store.event(key, "runtime", "delivered_context", compact(delivered), reply_to=pref)
            answer = harness._event(key, "assistant", "answer", trajectory, reply_to=context)
            feedback = dict(text=outcome, actions=[], env_continue=False)
            ref = harness.store.event(key, "user", "feedback", compact(feedback), reply_to=answer["ref"])
            answer.update(context=context, finish=episode.finish,
                          feedback=dict(ref=ref, reply_to=answer["ref"], **feedback))
            state = dict(request=request, answers=[answer], protected=original, decisions=decisions,
                         view=prepared["view"], supplement=prepared["supplement"])
            harness._refine(key, original, state, protocol.MAX_TOKENS)
            return dict(refine=decisions[-1], answer=answer["ref"])

        return harness._once(key, [original, episode.record, prepared], publish)

    def update(self, results):
        positions = [r.timestamp for r in results]
        if positions != list(range(self.published + 1, self.published + len(results) + 1)):
            raise ValueError("Non-contiguous serving block")
        last = positions[-1]
        block = self.blocks / f"{last:04d}.json"
        bank = block.with_suffix(".sqlite")
        digest = hashlib.sha256(compact([(r.task_id, r.record, r.prepared) for r in results]).encode()).hexdigest()
        if block.exists():
            if load(block)["public_sha256"] != digest:
                raise ValueError("Serving records differ from the published block")
            self.frozen = bank.read_bytes()
        else:
            with self.factory.open(self.frozen) as harness:
                decisions = [self.refine(harness, r) for r in results]
                index_history(harness)
                self.frozen = harness.store.snapshot()
            write_bytes(bank, self.frozen)
            save(block, dict(positions=positions, public_sha256=digest, decisions=decisions))
        self.published = last
        save(self.out / "progress.json", dict(phase="serving", published=last, time=time.time()))
        print(f"Published serving episodes through {last}", flush=True)


class BankingActor:
    def __init__(self, config, method):
        self.model = llm.LLM(config)
        self.method = method

    def complete(self, messages, **kwargs):
        local = self.method.local
        if messages[:2] != self.method.messages(local.instruction):
            raise ValueError("Protected Banking prompt changed")
        head = render_actor_messages(messages[:2], local.prepared["supplement"],
                                     mode=local.prepared.get("renderer","legacy"))
        return self.model.complete([*head, *messages[2:]], **kwargs)


class BankingRunner(runner.Runner):
    @staticmethod
    def _learning_result(row):
        result = runner.Runner._learning_result(row)
        result.prepared = row["mmanager_prepare"]
        result.finish = row["trace"][-1].get("kind", "episode_end")
        return result


def run(args, out):
    scenario = "banking_l1"
    method = BankingMemory(out, scenario, args)
    try:
        cfg = llm.ModelConfig(model=args.actor_model, base_url=args.actor_url,
                              api_key=os.environ.get("MMANAGER_API_KEY", "local"),
                              reasoning_effort=None, max_tokens=protocol.MAX_TOKENS, extra_body=ACTOR_DECODE)
        episodes = str(out / "episodes.jsonl")
        BankingRunner(scenario, method, cfg, episodes, workers=args.workers, resume=True,
                      model=BankingActor(cfg, method)).run()
        _, rows = scoring.read_rows(episodes)
        expected = json.loads(files("servelearnbench").joinpath("fingerprints.json").read_text())[scenario]
        counts = Counter(r["phase"] for r in rows)
        if (counts != {"serving": expected["n_serving"], "test": expected["n_test"]} or
                len({(r["phase"], r["task_id"]) for r in rows}) != len(rows)):
            raise ValueError(f"Incomplete official Banking stream: {counts}")
        tests = [r for r in rows if r["phase"] == "test"]
        if any(r["reward"] not in (0, 1) for r in tests):
            raise ValueError("Banking requires binary rewards")
        def tally(subset):
            return dict(success=sum(row["reward"] == 1 for row in subset), total=len(subset))
        save(out / "score.json", dict(scenario=scenario, method=method.name, model=args.actor_model,
             judge="ServeLearnBench official banking environment", counts=counts, overall=tally(tests),
             official=scoring.setting_scores(tests),
             by_window={w: tally([r for r in tests if r["window"] == w]) for w in sorted({r["window"] for r in tests})},
             by_category={c: tally([r for r in tests if r["category"] == c]) for c in ("hidden", "fully_specified")}))
        print(f"Banking L1: {tally(tests)}")
    finally:
        method.factory.client.http.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    model_arguments(parser)
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    out = args.work_dir / "banking_l1"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run(args, out)


if __name__ == "__main__":
    main()
