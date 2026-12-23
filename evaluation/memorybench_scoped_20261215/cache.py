"""One Actor draw per complete frozen input. Online answers never enter this cache."""
from dataclasses import asdict
import fcntl
from hashlib import sha256
import json
from pathlib import Path

from evaluation.common import ACTOR_DECODE, load, save
from continual_harness.storage import compact
from continual_harness.runtime import Reply


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def actor_profile(args):
    if not args.model_revision:
        raise ValueError("Frozen answers require an explicit deployment revision")
    path = Path(args.actor_tokenizer)
    files = [path / name for name in ("tokenizer_config.json", "chat_template.jinja", "generation_config.json")]
    return dict(model=args.actor_model, revision=args.model_revision, template=args.template_revision,
                settings={f.name:sha256(f.read_bytes()).hexdigest() for f in files if f.is_file()},
                decode=ACTOR_DECODE)


def manager_profile(args):
    p = Path(args.manager_tokenizer)
    files = [p / name for name in ("tokenizer_config.json","chat_template.jinja","generation_config.json")]
    return dict(model=args.manager_model, revision=args.model_revision, template=args.template_revision,
                settings={f.name:sha256(f.read_bytes()).hexdigest() for f in files if f.is_file()},
                temperature=0, top_p=1, thinking=False)


def frozen(h, key, messages, limit, directory, profile, manager=None):
    """Isolate one read-only query. Neither cache is used during service or Update."""
    original = h.actor
    receipt = {"manager":[]}
    previous = h.manager.chat
    def plan(full, budget, *, response_schema):
        # Preserve schema order because it can affect constrained decoding.
        k = digest(dict(messages=full, schema=compact(response_schema), max_tokens=budget, profile=manager))
        path = directory / "prepare" / k[:2] / (k+".json")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            receipt["manager"].append(dict(key=k, hit=path.is_file()))
            if path.exists():
                return Reply(**load(path))
            reply = previous(full, budget, response_schema=response_schema)
            save(path, asdict(reply))
            return reply
    def draw(full, budget):
        k = digest(dict(messages=full, max_tokens=budget, profile=profile))
        path = directory / k[:2] / (k + ".json")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            receipt.update(key=k, hit=path.is_file())
            if path.is_file():
                return Reply(**load(path))
            reply = original(full, budget)
            if reply.finish not in ("stop","length") or not (reply.text or "").strip():
                raise ValueError("No usable frozen answer")
            save(path, asdict(reply))
            return reply
    draw.fits_context = getattr(original, "fits_context", None)
    draw.prompt_tokens = getattr(original, "prompt_tokens", None)
    h.actor = draw
    if manager is not None:
        h.manager.chat = plan
    try:
        result = h.serve(key, messages, max_tokens=limit, frozen=True)
        result["cache"] = receipt
        return result
    finally:
        h.actor = original
        h.manager.chat = previous
