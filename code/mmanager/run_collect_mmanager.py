#!/usr/bin/env python3
"""Collect December 8 MManager training examples with fixed model endpoints."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
from importlib import import_module
import json
import os
from pathlib import Path
import random
import sys
import tempfile

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(1, str(CODE_DIR))

from coevolving_memory.paths import artifact_path
from continual_harness.clients import Endpoints
from continual_harness.coevolution import PROTOCOL as EVOLUTION_PROTOCOL
from continual_harness.collection_1208 import ManagerDraw, SHORT_CREDIT_VERSION, SHORT_ROOT_SAMPLING, collect_batch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("demonstrations", "branches"),
                   help="Accepted teacher decisions or all sampled same-state alternatives")
    p.add_argument("--output", type=artifact_path, required=True, help="Directory for JSONL shards and snapshots")
    p.add_argument("--environment", default="continual_harness.service_stream_1208:memorybench_environment",
                   help="Importable module:factory taking the environment configuration")
    p.add_argument("--environment-config", type=Path, required=True, help="JSON configuration of the training stream")
    p.add_argument("--manager-url", required=True, help="Manager or demonstration teacher /v1 endpoint")
    p.add_argument("--manager-model", required=True)
    p.add_argument("--roots-per-phase", type=int, default=4)
    p.add_argument("--branches", type=int, default=4)
    p.add_argument("--horizon", type=int, help="Future training requests (default 4 for branches, 0 for demos)")
    p.add_argument("--batches", type=int, default=1, help="Target number of batches, including existing shards")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--temperature", type=float,
                   help="Shorthand that sets both root and continuation temperature")
    p.add_argument("--root-temperature", type=float,
                   help="Sampling temperature of the K root actions (default 1.0 for branches)")
    p.add_argument("--continuation-temperature", type=float,
                   help="Frozen-policy temperature over the H future requests "
                        "(default 0.1; should match the deployed decoding)")
    p.add_argument("--token-ids", action=argparse.BooleanOptionalAction, default=None,
                   help="Request per-token evidence from vLLM (default on for branches)")
    args = p.parse_args()
    branches = args.mode == "branches"
    config = json.loads(args.environment_config.read_bytes())
    short = config.get("protocol") == "feedback-coevolution"
    horizon = args.horizon if args.horizon is not None else ((2 if short else 4) if branches else 0)
    if short and horizon != (2 if branches else 0):
        p.error("feedback-coevolution uses one subsequent log and one future query for Update branches")
    root_temperature = args.root_temperature
    continuation_temperature = args.continuation_temperature
    if args.temperature is not None:
        # One explicit value still wins for both, so older invocations stay reproducible.
        root_temperature = args.temperature if root_temperature is None else root_temperature
        continuation_temperature = args.temperature if continuation_temperature is None else continuation_temperature
    root_temperature = 1.0 if root_temperature is None else root_temperature
    continuation_temperature = 0.1 if continuation_temperature is None else continuation_temperature
    if not branches:
        continuation_temperature = 0.0  # demonstrations are a single accepted decision
    if min(args.batches, args.roots_per_phase) < 1 or horizon < 0:
        p.error("batches and roots-per-phase must be positive and horizon must be nonnegative")
    if min(root_temperature, continuation_temperature) < 0:
        p.error("Temperatures must be nonnegative")
    if branches and (root_temperature == 0 or args.branches < 2):
        p.error("Matched branches require stochastic root decoding and at least two samples")
    token_ids = args.token_ids if args.token_ids is not None else branches
    if args.environment == "continual_harness.service_stream_1208:memorybench_environment":
        config.setdefault("manager_model", args.manager_model)
        if branches and not config.get("score_metric"):
            p.error("Set score_metric in the MemoryBench environment configuration for branch collection")
    module, factory = args.environment.rsplit(":", 1)
    path = args.output
    path.mkdir(parents=True, exist_ok=True)
    cfg_hash = sha256(json.dumps(config, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    settings = dict(mode=args.mode, model=args.manager_model, environment=args.environment,
                    environment_config_sha256=cfg_hash, roots_per_phase=args.roots_per_phase,
                    branches=args.branches if branches else 1, horizon=horizon,
                    root_temperature=root_temperature, continuation_temperature=continuation_temperature,
                    token_ids=token_ids, seed=args.seed)
    if short:
        settings["evolution_protocol"] = EVOLUTION_PROTOCOL
        settings["credit_protocol"] = SHORT_CREDIT_VERSION
        settings["root_sampling"] = SHORT_ROOT_SAMPLING
    with ExitStack() as stack:
        import fcntl
        lock = stack.enter_context((path / "collector.lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity = path / "collection.json"
        if identity.exists():
            if json.loads(identity.read_bytes()) != settings:
                p.error("Output contains a collection with different settings")
        else:
            identity.write_text(json.dumps(settings, indent=2) + "\n")
        shards = path / "batches"
        shards.mkdir(exist_ok=True)
        rng = random.Random(args.seed)
        schedule = [(i, shards / f"{i:06}.jsonl", rng.randrange(2**31)) for i in range(args.batches)]
        pending = [item for item in schedule if not item[1].exists() or item[1].stat().st_size == 0]
        if not pending:
            print(f"{args.batches} batch shards already published", flush=True)
            return
        environment = getattr(import_module(module), factory)(config)
        if hasattr(environment, "close"):
            stack.callback(environment.close)
        backend = Endpoints(path / "manager_usage.jsonl")
        stack.callback(backend.http.close)

        def draw(seed, *, temperature, record=False):
            return ManagerDraw(backend, args.manager_model, args.manager_url, temperature=temperature,
                               seed=seed, record=record, token_ids=token_ids)

        for batch_id, shard, batch_seed in pending:
            with tempfile.NamedTemporaryFile(mode="w", dir=shard.parent, encoding="utf-8", delete=False) as output:
                tmp = Path(output.name)
                try:
                    counts = {"prepare": 0, "refine": 0}
                    for group in collect_batch(environment, draw, args.mode, path, batch_id=batch_id,
                                               roots_per_phase=args.roots_per_phase, horizon=horizon,
                                               branch_count=args.branches, seed=batch_seed,
                                               root_temperature=root_temperature,
                                               continuation_temperature=continuation_temperature):
                        output.write(json.dumps(group, ensure_ascii=False, allow_nan=False) + "\n")
                        counts[group["phase"]] += 1
                    if not any(counts.values()):
                        raise RuntimeError("No valid teacher decisions. Check manager_usage.jsonl for incomplete "
                                           "completions and verify the serving model's action format.")
                except BaseException:
                    tmp.unlink(missing_ok=True)
                    raise
            os.replace(tmp, shard)
            print(f"{shard}: Prepare {counts['prepare']}/{args.roots_per_phase}, "
                  f"Refine {counts['refine']}/{args.roots_per_phase} root groups", flush=True)


if __name__ == "__main__":
    main()
