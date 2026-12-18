"""Grade the seven cold streams as each frozen panel arrives.

Run one queue on the same compute host as the prior AIHub queue. The node-local
judge directory is disposable. Only completed panel records, usage and compact
recovery data need to cross the shared filesystem.
"""
import argparse
from collections import Counter, defaultdict
from contextlib import closing, contextmanager
import fcntl
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import tempfile
import time

from evaluation.common import load, save, write_bytes
from evaluation.memorybench_induction_20261215.grade_queue import grade_batch
from evaluation.memorybench_induction_20261215.summary import Provenance, arm_root, costs, paired
from evaluation.score_memorybench import valid
from .grade import ARMS as BASELINES, panel_file


ARMS = (*BASELINES, "Coevolving", "MemRSI")
PHASES = {"baselines": BASELINES, "coevolving": ARMS[:-1], "all": ARMS}
STEPS = range(6)
POST = range(1, 6)
CONTRASTS = [("C", b) for b in BASELINES if b != "C"] + [
    ("Coevolving", b) for b in ARMS if b != "Coevolving"]


def plans_at(root):
    plans = [load(p) for p in sorted((root / "plans").glob("*/plan.json"))]
    if len(plans) != 3 or len({p["domain"] for p in plans}) != 3 or any(
            p["protocol"] != "cold_feedback_induction_v2" or p["warm"] or p["retrieval_dev"]
            or p["steps"] != 5 or p["batch"] != 200 or set(p["arms"]) != set(ARMS)
            or [pos for pos, _, _ in p["service"]] != list(range(1, 1001)) for p in plans):
        raise ValueError("Expected three zero-history domains, seven arms, five 200-event batches")
    tests = [(n, i) for p in plans for n, i in p["panel"]]
    service = {(n, i) for p in plans for _, n, i in p["service"]}
    if len(tests) != 819 or len(set(tests)) != 819 or len(service) != 2024 or service.intersection(tests):
        raise ValueError("Unexpected service repetitions or held-out question set")
    return plans


@contextmanager
def exclusive(path, wait=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX if wait else fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def classify(source, trace, n, i, counts):
    """Keep re-excerpts of the current request separate from historical delivery."""
    items = trace.get("delivered_items", [])
    previous = [item for item in items if not item.get("current_input")]
    current = len(items) - len(previous)
    uses = trace.get("method_uses", [])
    selected = set(trace.get("selection_methods", []))
    applied = set(trace.get("applied_methods", []))
    counts.update(slots=1, method_uses=len(uses), selection_methods=len(selected),
                  applied_methods=len(applied), method_use_slots=bool(uses),
                  selection_slots=bool(selected), applied_slots=bool(applied),
                  selection_without_text_slots=bool(selected - applied),
                  current_excerpt_slots=bool(current), current_only_slots=bool(current and not previous),
                  delivered_slots=bool(previous))
    flags = source.classify({**trace, "delivered_items": previous}, n, i)
    # Legacy C reports only direct method delivery. Never infer a grounding
    # decision that it did not log, and never add the two overlapping totals.
    flags.update(method_uses=len(uses), selection_methods=sorted(selected),
                 applied_methods=sorted(applied), current_excerpts=current)
    return flags


def annotate(folder, plan, arm, t, record):
    """Audit both complete and gateway-filtered panels against the actual frozen draws."""
    predictions = {(r["dataset"], r["test_idx"]): r["response"]
                   for r in load(folder / "test_predicts.json")}
    bank = folder / "bank.sqlite" if t else folder.parents[2] / "warm.sqlite"
    test, service, reuse = Counter(), Counter(), Counter()
    with closing(sqlite3.connect(bank.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        source = Provenance(db, plan)
        for row in record.get("rows", record.get("valid", [])) + record.get("missing", []):
            n, i = row["dataset"], row["test_idx"]
            item = load(folder / "test" / n / f"{i}.json")
            answer, = item["answers"]
            trace, = item["manager_trace"]
            if answer["text"] != predictions[n, i]:
                raise ValueError(f"Prediction changed at {plan['domain']}/{arm}/{t}/{n}/{i}")
            row.update(classify(source, trace, n, i, test),
                       input_id=item["cache"]["key"], domain=plan["domain"],
                       answer_sha256=sha256(answer["text"].encode()).hexdigest())
        if t:
            for pos, n, i in plan["service"][(t-1)*plan["batch"]:t*plan["batch"]]:
                event = f"service/{plan['domain']}/{pos:04d}"
                (body,), = db.execute("SELECT body FROM events WHERE request=? AND kind='prepare' "
                                      "AND role='manager'", (event,))
                flags = classify(source, json.loads(body), n, i, service)
                reuse.update({k: int(v) for k, v in flags.items() if type(v) is bool})
            reuse["services"] = service["slots"]
            record.setdefault("service_cost", load(folder / "service_usage.json"))
        record.setdefault("test_cost", load(folder / "test_usage.json"))
        record.update(method_usage=dict(test=dict(test), service=dict(service)),
                      service_reuse=dict(reuse), storage_bytes=bank.stat().st_size)


class JudgeWorkspace:
    """Run grade_batch unmodified against local scratch and the shared read-only streams."""

    def __init__(self, args):
        self.shared = args.root / "grades" / "upstream"
        self.shared.mkdir(parents=True, exist_ok=True)
        target = (args.streams or args.root / "streams").resolve()
        run_id = sha256(str(args.root).encode()).hexdigest()[:20]
        self.path = args.judge_cache.resolve() / ("cold-" + run_id)
        self.path.mkdir(parents=True, exist_ok=True)
        streams = self.path / "streams"
        if not streams.is_symlink():
            streams.symlink_to(target, target_is_directory=True)
        if streams.resolve() != target.resolve():
            raise ValueError("Judge workspace points at another experiment")
        self.local = self.path / "grades" / "upstream"
        self.local.mkdir(parents=True, exist_ok=True)
        self.args = argparse.Namespace(**{**vars(args), "root": self.path})
        for name in ("settings.json", "judge_usage.jsonl"):
            src, dst = self.shared / name, self.local / name
            if src.exists() and not dst.exists():
                write_bytes(dst, src.read_bytes())
        self.backup = self.shared / "answer_cache.json.gz"
        self.entries = {}
        if self.backup.exists():
            self.entries = json.loads(gzip.decompress(self.backup.read_bytes()))
            for key, entry in self.entries.items():
                if not (self.local / key).is_file():
                    save(self.local / key, entry)

    def checkpoint(self):
        # The upstream judge keys each result by model, rubric, full grading
        # input and answer. Restore these same keys if a node has to be replaced.
        for name in ("settings.json", "judge_usage.jsonl"):
            src, dst = self.local / name, self.shared / name
            if src.is_file():
                if name == "settings.json" and dst.exists() and load(src) != load(dst):
                    raise ValueError("Judge profile changed during the run")
                write_bytes(dst, src.read_bytes())
        before = len(self.entries)
        for sub in ("cache", "unavailable"):
            for path in (self.local / sub).glob("*/*/*.json"):
                key = str(path.relative_to(self.local))
                if key not in self.entries:
                    entry = load(path)
                    self.entries[key] = {k: entry[k] for k in ("answer_sha256", "score", "code") if k in entry}
        if len(self.entries) != before:
            write_bytes(self.backup, gzip.compress(json.dumps(self.entries).encode(), compresslevel=1))

    def grade(self, plan, t, arms):
        ok = grade_batch(self.args, plan, t, arms)
        self.checkpoint()
        if not ok:
            return
        for a in arms:
            domain = plan["domain"]
            local = panel_file(self.path / "grades", domain, a, t)
            record = load(local)
            folder = arm_root(self.path, domain, a) / "memorybench" / a / f"step_{t:02d}"
            annotate(folder, plan, a, t, record)
            yield a, local.parent.parent.parent.name, record


class Results:
    def __init__(self, root, plans, local_root):
        self.root, self.plans = root, plans
        self.local_root = local_root
        self.coverage, self.scores, self.inputs = {}, {}, {}
        self.usage = defaultdict(Counter)
        self.frozen_draws, self.judgments = {}, {}
        self.groups = defaultdict(list)
        for p in plans:
            d = p["domain"]
            for n, i in p["panel"]:
                for group in ("all", d, "dataset/" + n, "reference" if n in p["corpus"] else "other"):
                    self.groups[group].append((d, n, i, p["material"][f"{n}/{i}"]))

    def ingest(self, p, a, t, record):
        d = p["domain"]
        rows = record["rows"] if "rows" in record else record["valid"]
        missing = record.get("missing", [])
        expected = {(n, i) for n, i in p["panel"]}
        for row in rows + missing:
            n, i = row["dataset"], row["test_idx"]
            if row["arm"] != f"{a}/step_{t:02d}" or (n, i) not in expected:
                raise ValueError(f"Duplicate or mismatched score in {d}/{a}/{t}/{n}/{i}")
            expected.remove((n, i))
            key = (a, t, d, n, i)
            cache_id, answer = row["input_id"], row["answer_sha256"]
            if self.frozen_draws.setdefault((d, cache_id), answer) != answer:
                raise ValueError(f"Identical frozen input has different answers at {key}, key={cache_id}")
            self.inputs[key] = cache_id
            score = row.get("score")
            if self.judgments.setdefault((n, i, answer), score) != score:
                raise ValueError(f"Identical question and answer received different scores at {key}")
            if "score" in row:
                if not valid(score):
                    raise ValueError(f"Invalid score at {key}")
                self.scores[key] = score
            elif row.get("code") != 3007:
                raise ValueError(f"Missing score without an explicit content-filter marker at {key}")
        if expected or sum("score" in r for r in rows) != len(rows):
            raise ValueError(f"Incomplete score coverage in {d}/{a}/{t}")
        self.coverage[d, a, t] = dict(valid=len(rows), filtered=len(missing))
        for kind, usage in record["method_usage"].items():
            if usage:
                period = "initial" if not t else kind
                self.usage[a, "all", period].update(usage)
                self.usage[a, d, period].update(usage)

    def completed(self, arms):
        return all((p["domain"], a, t) in self.coverage for p in self.plans for a in arms for t in STEPS)

    def summarize(self, arms):
        result = {}
        for name, keys in self.groups.items():
            curves, contrasts = {}, {}
            for a in arms:
                curves[a] = []
                for t in STEPS:
                    vals = [self.scores[a, t, *k[:3]] for k in keys if (a, t, *k[:3]) in self.scores]
                    curves[a].append(dict(n=len(vals), mean=sum(vals) / len(vals) if vals else None))
            for a, b in CONTRASTS:
                if a not in arms or b not in arms:
                    continue
                matched = [k for k in keys if all((arm, t, *k[:3]) in self.scores
                                                  for arm in (a, b) for t in POST)]
                stats = dict(n=len(matched), excluded=len(keys) - len(matched))
                if matched:
                    delta = [[self.scores[a, t, *k[:3]] - self.scores[b, t, *k[:3]]
                              for t in POST] for k in matched]
                    means = [sum(x) / len(POST) for x in delta]
                    same = sum(self.inputs[a, t, *k[:3]] == self.inputs[b, t, *k[:3]]
                               for k in matched for t in POST)
                    stats.update(post=(dict(mean=sum(means) / len(means)) if name.startswith("dataset/")
                                       else paired(means, [k[3] for k in matched])),
                                 last=sum(x[-1] for x in delta) / len(delta),
                                 same_input_slots=same, paired_slots=len(matched) * len(POST))
                contrasts[f"{a}-{b}"] = stats
            result[name] = dict(n=len(keys), available_curves=curves, contrasts=contrasts)
        primary = ["Coevolving-A", "Coevolving-MemRSI"] if "Coevolving" in arms else ["C-A"]
        return dict(primary=[k for k in primary if k in result["all"]["contrasts"]],
                    metric="paired per-question mean over steps 1 through 5, clustered by material",
                    coverage={f"{d}/{a}/{t}": v for (d, a, t), v in self.coverage.items() if a in arms},
                    method_usage={f"{a}/{d}/{period}": dict(v) for (a, d, period), v in self.usage.items()
                                  if a in arms},
                    arms=arms, groups=result)

    def publish(self, selected):
        out = self.root / "analysis"
        save(out / "progress.json", dict(
            expected=len(selected) * len(self.plans) * len(STEPS), accounted=len(self.coverage),
            distinct_actor_inputs=len(self.frozen_draws), distinct_question_answers=len(self.judgments),
            coverage={f"{d}/{a}/{t}": v for (d, a, t), v in self.coverage.items()}))
        for a in selected:
            path = out / "arms" / f"{a}.json"
            if self.completed([a]) and not path.exists():
                save(path, self.summarize([a]))
                print("complete arm", a, flush=True)
        for phase, arms in PHASES.items():
            target = out / phase
            if set(arms) <= set(selected) and self.completed(arms) and not (target / "cost.json").exists():
                save(target / "learning.json", self.summarize(arms))
                save(target / "cost.json", costs(self.local_root, self.plans, arms))
                print("complete phase", phase, flush=True)


def run(args):
    args.root = args.root.resolve()
    selected = PHASES[args.through]
    plans = plans_at(args.root)
    out = args.root / "grades"
    with exclusive(out / "queue.lock", wait=False):
        workspace = JudgeWorkspace(args)
        results = Results(args.root, plans, workspace.path)
        for p in plans:
            for a in selected:
                for t in STEPS:
                    previous = panel_file(out, p["domain"], a, t)
                    if previous:
                        results.ingest(p, a, t, load(previous))
        results.publish(selected)
        print("Cold judge", len(results.coverage), "panels ready of", len(selected)*18, flush=True)
        while not results.completed(selected):
            for t in STEPS:
                for p in plans:
                    d = p["domain"]
                    ready = [a for a in selected if (d, a, t) not in results.coverage and
                             (arm_root(workspace.path, d, a) / "memorybench" / a /
                              f"step_{t:02d}" / "test_usage.json").is_file()]
                    if not ready:
                        continue
                    print("waiting for quota", d, t, ready, flush=True)
                    with exclusive(args.quota_lock):
                        for a, kind, record in workspace.grade(p, t, ready):
                            results.ingest(p, a, t, record)
                            save(out / kind / d / a / f"step_{t:02d}.json", record)
                    results.publish(selected)
            if args.once or results.completed(selected):
                break
            time.sleep(args.interval)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--judge", type=Path, required=True)
    parser.add_argument("--quota-lock", type=Path, required=True)
    parser.add_argument("--judge-cache", type=Path, default=Path(tempfile.gettempdir()))
    parser.add_argument("--streams", type=Path, help="Unpacked local streams directory on the judge node")
    parser.add_argument("--through", choices=PHASES, default="all")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--interval", type=int, default=45)
    parser.add_argument("--once", action="store_true")
    opts = parser.parse_args()
    if opts.workers < 1 or opts.interval <= 0:
        parser.error("A positive number of workers and polling interval are required")
    if opts.quota_lock.resolve() == (opts.root / "grades" / "queue.lock").resolve():
        parser.error("Pass the warm queue lock as --quota-lock, not the cold queue's own lock")
    run(opts)
