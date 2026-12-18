"""Training-free MemRSI-Env, adapted to single-answer text service.

Use the author's prompt, parser and transaction executor. Use the same text
encoder, Actor rendering, service stream and stage budgets as the other local
controls. MEMRSI_ROOT may point at a separate checkout of Litong-Liu/MemRSI.
"""
import importlib.util
import json
import os
from pathlib import Path
import sys

import numpy as np

from evaluation.common import load, save
from continual_harness.base_harness import Stage
from continual_harness.base_prepare import _pack
from continual_harness.storage import compact, RecoverableAction


def _author_module(benchmark):
    root = Path(os.environ.get("MEMRSI_ROOT") or
                Path(benchmark).resolve().parents[1] / "baselines/MemRSI")
    op = root / "benchmark/memengine/operation"
    spec = importlib.util.spec_from_file_location("_memrsi_author_manager", op / "memory_manager.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    if (mod.MANAGER_PROMPT_VERSION != "original" or mod.reconciliation_packet_mode() or
            mod.MANAGER_SYSTEM_PROMPT != (op / "manager_system_prompt.txt").read_text().strip()):
        raise ValueError("MemRSI-Env requires the original manager prompt without an evolved packet")
    return mod


def _vectors(embed, texts):
    vec = np.asarray(embed(texts), dtype=np.float32)
    norms = np.linalg.norm(vec, axis=1, keepdims=True)
    if len(vec) != len(texts) or not np.isfinite(norms).all() or (norms == 0).any():
        raise ValueError("Invalid MemRSI embeddings")
    return vec / norms


def _observations(store, observed):
    answer, feedback = observed["answer"], observed["feedback"]
    if not feedback or feedback["reply_to"] != answer["ref"]:
        raise ValueError("Expected the simulator observation for this answer")
    session = store.resolve(answer["ref"])["request"]
    turns = [*observed["request"], dict(answer, role="assistant")]
    # Keep even a terminal observation without text. Do not label it a positive vote.
    signal = {k: feedback[k] for k in ("text", "actions", "terminated") if k in feedback}
    turns.append(dict(role="user", ref=feedback["ref"], text=compact(signal)))
    result = []
    for i, turn in enumerate(turns):
        metadata = dict(session_id=session, turn_index=i, dialogue_id=turn["ref"])
        result.append(dict(**metadata, metadata=metadata, images=[],
                           text=turn["role"] + ": " + turn["text"]))
    return result


def _sources(record):
    refs = ((record.get("metadata") or {}).get("source_dialogue_ids") or
            record.get("merged_dialogue_ids") or record.get("dialogue_id") or [])
    if isinstance(refs, str):
        refs = [refs]
    return [x for x in refs if isinstance(x, str)] if isinstance(refs, list) else []


class _Bank:
    """One connection per service stream or frozen reader. No process-global online state."""

    def __init__(self, harness, adapter):
        self.m = harness.manager
        self.db = harness.store.db
        self.adapter = adapter
        self.scope = compact(dict(sorted(self.m.scope_keys.items())))
        self.ids, self.versions, self.records, self.refs, self.vectors = [], [], [], [], []
        if self.db.execute("SELECT 1 FROM sqlite_master WHERE name='memrsi_records'").fetchone():
            for pk, version, body, refs, vec in self.db.execute(
                    "SELECT id, version, body, refs, vec FROM memrsi_records WHERE scope=? ORDER BY id",
                    (self.scope,)):
                self.ids.append(pk)
                self.versions.append(version)
                self.records.append(json.loads(body))
                self.refs.append(json.loads(refs))
                self.vectors.append(np.frombuffer(vec, dtype=np.float32))
        self.matrix = None

    def ref(self, i):
        return f"rsi{self.ids[i]}@{self.versions[i]}"

    def rank(self, text):
        if not self.records:
            return []
        if self.matrix is None:
            self.matrix = np.stack(self.vectors)
        query, = _vectors(self.adapter.embed, [text or " "])
        return np.argsort(-(self.matrix @ query), kind="stable")[:10].tolist()

    def commit(self, records, log, visible):
        # The upstream executor resolves all indices against the pre-transaction
        # bank, replaces in place, removes in descending order, then appends.
        removed = {j for action in log["actions"] if action["operation"] == "DELETE"
                   for j in action["resolved_target_record_indices"]}
        self.db.execute("""CREATE TABLE IF NOT EXISTS memrsi_records (
            id INTEGER PRIMARY KEY AUTOINCREMENT, scope TEXT, version INTEGER,
            body TEXT, refs TEXT, vec BLOB)""")
        for j in sorted(removed, reverse=True):
            self.db.execute("DELETE FROM memrsi_records WHERE id=?", (self.ids[j],))
            for seq in (self.ids, self.versions, self.records, self.refs, self.vectors):
                seq.pop(j)
        if len(records) < len(self.records):
            raise ValueError("MemRSI transaction did not preserve the expected record order")
        changed = [i for i, r in enumerate(records) if i >= len(self.records) or self.records[i] != r]
        vector_updates = [i for i in changed if i >= len(self.records)
                          or self.records[i].get("text") != records[i].get("text")]
        vectors = {}
        for j in range(0, len(vector_updates), 16):
            idx = vector_updates[j:j+16]
            vectors.update(zip(idx, _vectors(self.adapter.embed, [records[i].get("text") or " " for i in idx])))
        rejected = []
        for i in changed:
            # Bind citations at commit. A fabricated future ID can never become
            # readable once that ID happens to exist in a later session.
            links = _sources(records[i])
            refs = sorted(visible.intersection(links), key=lambda r: int(r[1:]))
            rejected.extend(sorted(set(links) - visible))
            body = compact(records[i])
            if i == len(self.ids):
                vec = vectors[i]
                pk = self.db.execute(
                    "INSERT INTO memrsi_records(scope,version,body,refs,vec) VALUES (?,1,?,?,?)",
                    (self.scope, body, compact(refs), vec.tobytes())).lastrowid
                self.ids.append(pk)
                self.versions.append(1)
                self.refs.append(refs)
                self.vectors.append(vec)
            else:
                vec = vectors.get(i, self.vectors[i])
                self.db.execute("UPDATE memrsi_records SET version=version+1,body=?,refs=?,vec=? WHERE id=?",
                                (body, compact(refs), vec.tobytes(), self.ids[i]))
                self.versions[i] += 1
                self.refs[i] = refs
                self.vectors[i] = vec
        self.records = records
        if removed or vector_updates:
            self.matrix = None
        # The author's applied_operations also contains unresolved targets
        # (UPDATE -> ADD or DELETE -> SKIP). Count persisted state changes.
        appended = len(records) - log["old_count"] + len(removed)
        actual = (["DELETE"] * len(removed) + ["UPDATE"] * (len(changed) - appended)
                  + ["ADD"] * appended)
        return [self.ref(i) for i in changed], rejected, actual

    def update(self, stage, observed):
        author = self.adapter.author
        obs = _observations(self.m.store, observed)
        related = [dict(self.records[i], _record_index=i, _mid=i, _rank=k)
                   for k, i in enumerate(self.rank("\n".join(x["text"] for x in obs)))]
        related = author.pin_entity_overviews(related, self.records, cap=12)
        # The input session and fixed instructions are charged as model input.
        # Related records and the optional entity registry share the read budget.
        base = self.m.counter.count(author.build_manager_prompt(obs, []))
        while True:
            prompt = author.build_manager_prompt(obs, related, max_text_chars=700)
            cost = max(0, self.m.counter.count(prompt) - base)
            if cost <= stage.read_left:
                break
            related.pop()
        stage.used["read_tokens"] += cost
        ids = [r["_record_index"] for r in related]
        stage.charge("search", target="memrsi", returned_refs=[self.ref(i) for i in ids])
        visible = {o["dialogue_id"] for o in obs}
        for i in ids:
            visible.update(self.refs[i])
        payload = dict(model=self.adapter.model, prompt=prompt, max_tokens=stage.output_left,
                       temperature=0, top_p=1, seed=42, structured_outputs={"json_object": True})
        reply = self.adapter.client._post(self.adapter.url, "/completions", "manager", payload)
        choice, usage = reply["choices"][0], reply["usage"]
        raw = choice["text"] or ""
        stage.used.update(input_tokens=usage["prompt_tokens"], output_tokens=usage["completion_tokens"],
                          manager_calls=1)
        if stage.used["output_tokens"] > self.m.limits.output:
            raise ValueError("Unexpected MemRSI completion budget overrun")
        stage.charge("memrsi_transaction", output=raw, finish=choice["finish_reason"])
        records, log = author.apply_manager_action(self.records, obs, raw,
                                                   related_old_memories=related, inplace=True)
        changed, rejected, actual = self.commit(records, log, visible)
        stage.trace.update(status="accepted" if log["valid_action"] else "fallback",
                           outcome="memrsi_transaction", transaction=log,
                           actual_operations=actual or ["NOOP"], changed=changed,
                           rejected_source_ids=rejected, bank_size=len(records))

    def prepare(self, stage, observed):
        req = observed["request"]
        text = next(x["text"] for x in reversed(req) if x["role"] == "user")
        docs = (self.m.store.search_references(self.m.counter.clip(text, 384),
                    exclude_events=[x["ref"] for x in req]) if self.m.static_material else [])
        candidates = [x["ref"] for x in docs]
        if self.m.static_material:
            stage.charge("search", target="reference", returned_refs=candidates)
        ids = self.rank(text)
        refs = [self.ref(i) for i in ids]
        stage.charge("search", target="memrsi", returned_refs=refs)
        tr = stage.trace
        tr.update(read_refs=[], candidate_versions=refs, candidate_references=candidates)
        # The static corpus is identical to the other external arms. Spend the
        # remaining shared allowance on ranked records and ordered source rounds.
        cards, read, _ = _pack(stage, docs, stage.read_left) if docs else ([], set(), set())
        memory, evidence = [], set()
        for i in ids:
            card = dict(kind="memory", ref=self.ref(i), text=self.records[i].get("text", ""),
                        sources=self.refs[i])
            if self.m.counter.count(compact(card)) + 1 > stage.read_left - 2:
                continue
            stage.read(card)
            stage.used["read_tokens"] += 1
            memory.append(card)
            evidence.update(self.refs[i])
        if memory:
            stage.used["read_tokens"] += 2
        linked = sorted(evidence, key=lambda r: int(r[1:]))
        if linked and stage.read_left > 2:
            stage.charge("open", target="original_rounds", returned_refs=linked)
            extra, shown, _ = _pack(stage, [dict(kind="source", ref=r) for r in linked], stage.read_left)
            read.update(shown)
        else:
            extra = []
        chosen = []
        for card in cards + memory + extra:
            if self.m.actor_counter.count(compact(chosen + [card])) <= self.m.limits.view:
                chosen.append(card)
        while chosen and self.m.validate_delivery:
            try:
                self.m.validate_delivery(compact(chosen))
                break
            except RecoverableAction:
                chosen.pop()
        entries = [dict(ref=e["ref"]) for card in chosen for e in card.get("excerpts", [])]
        selected = [card for card in chosen if card["kind"] == "memory"]
        entries.extend(dict(ref=c["ref"], sources=c["sources"]) for c in selected)
        tr.update(status="accepted", outcome="external", selected=entries, delivered_items=entries,
                  original_rounds=[e["ref"] for c in extra if c in chosen for e in c["excerpts"]],
                  read_refs=sorted(read), read_versions=[c["ref"] for c in memory],
                  delivered_versions=[c["ref"] for c in selected],
                  delivery_lineage=[dict(memory_refs=[c["ref"]], source_refs=c["sources"]) for c in selected])
        return entries, compact(chosen) if chosen else "", tr

    def decide(self, role, observed, view, supplement):
        if compact(dict(sorted(self.m.scope_keys.items()))) != self.scope:
            raise ValueError("Reattach a dedicated MemRSI reader before changing trusted scope")
        stage = Stage(self.m, role, observed)
        stage.trace["baseline"] = "MemRSI"
        if role == "prepare":
            return self.prepare(stage, observed)
        if role != "refine" or observed["can_continue"]:
            raise ValueError("MemRSI adapter expects a single-answer service")
        self.update(stage, observed)
        return view, supplement, stage.trace


class MemRSI:
    def __init__(self, args, factory):
        self.author = _author_module(args.benchmark_root)
        self.embed, self.client = factory.embed, factory.client
        self.url, self.model = args.manager_url, args.manager_model

    def attach(self, h):
        bank = _Bank(h, self)
        h.manager.decide = bank.decide
        h.memrsi = bank

    def observe(self, h, event, row):
        # The refine hook commits the external state in the same SQLite
        # transaction as the completed request, including after crash recovery.
        answer, = row["answers"]
        if (row["request_id"] != event or answer["feedback"]["reply_to"] != answer["ref"]
                or row["decisions"][-1]["role"] != "refine"):
            raise ValueError("MemRSI service has no matching feedback transaction")

    def bank_stats(self, h):
        records = h.memrsi.records
        return dict(active=len(records), usage=h.manager.counter.count(compact(records)) if records else 0)


def make(arm, args, plan, data, factory, root, warm):
    if arm != "MemRSI" or warm or plan["protocol"] != "cold_feedback_induction_v2":
        raise ValueError("MemRSI online adapter requires an empty cold-start history")
    adapter = MemRSI(args, factory)
    settings = dict(protocol="memrsi_env_text_v1", top_k=10, pin_overviews=12, max_text_chars=700,
                    domain=plan["domain"], manager=args.manager_model, embedding=args.embedding_model,
                    actor=args.actor_model, output=factory.limits.output, read=factory.limits.read,
                    view=factory.limits.view, training=False, source_rounds="ordered_unique")
    path = root / "settings.json"
    if path.exists() and load(path) != settings:
        raise ValueError("Different MemRSI protocol already used in this run directory")
    save(path, settings)
    return adapter
