"""One sequential service stream: immutable evidence, versioned memories and two retrieval indexes."""
from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from contextlib import contextmanager
import json
import re
import sqlite3
import time
from pathlib import Path

import numpy as np


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


class InvalidAction(ValueError):
    """A manager proposal failed validation. Infrastructure failures propagate separately."""


class RecoverableAction(InvalidAction):
    """A well-formed proposal that this bank state cannot accept yet.

    The intent is unambiguous and the same action would succeed after one edit, so the
    manager is told what blocked it and may resubmit. Schema, citation and budget errors
    stay plain InvalidAction: those are the manager's own decoding failures.
    """


EVENT = re.compile(r"e([1-9]\d*)(?::(\d+)-(\d+))?")
MEMORY = re.compile(r"m([1-9]\d*)@([1-9]\d*)")
WORDS = re.compile(r"[\u3400-\u9fff]|[^\W_\u3400-\u9fff]+")
SENTENCE_END = re.compile(r'[。！？；\n]+|[.!?;](?=\s|$)')


def spans(text, counter, limit=512, overlap=64):
    """Cover the original string in character offsets; use sentence ends where possible."""
    if not text:
        return
    offsets = counter.tokenizer.encode(text, add_special_tokens=False).offsets
    ends = [hi for _, hi in offsets]
    boundaries = [m.end() for m in SENTENCE_END.finditer(text)]
    start, covered = 0, 0
    while start < len(text):
        token = bisect_right(ends, start)
        end = len(text) if token + limit >= len(ends) else ends[token + limit - 1]
        end = max(start + 1, end)
        # Token boundaries can change when a substring is encoded in isolation.
        while counter.count(text[start:end]) > limit:
            end -= max(1, (end - start) // 32)
            if end <= start:
                raise ValueError("A single source character exceeds the chunk budget")
        if end < len(text):
            boundary = bisect_right(boundaries, end) - 1
            if (boundary >= 0 and boundaries[boundary] > covered
                    and counter.count(text[start:boundaries[boundary]]) <= limit):
                end = boundaries[boundary]
        yield start, end
        covered = end
        if end == len(text):
            break
        new_start = end
        if overlap:
            i = bisect_right(ends, end) - overlap
            lower = max(start + 1, offsets[max(0, i)][0]) if offsets else end
            j = bisect_right(boundaries, lower - 1)
            if j < len(boundaries) and boundaries[j] < end:
                candidate = boundaries[j]
                if counter.count(text[candidate:end]) <= overlap:
                    new_start = candidate
        start = new_start


class Store:
    def __init__(self, path, counter, embed, *, identity=None):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), isolation_level=None, timeout=120)
        self.db.row_factory = sqlite3.Row
        self.counter, self.embed = counter, embed
        self._usage_cache = [None, 0]  # (committed-patch counter, token cost)
        self._usage_key = 0
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS requests (key TEXT PRIMARY KEY, signature TEXT, result TEXT);
            CREATE TABLE IF NOT EXISTS inflight (slot INTEGER PRIMARY KEY CHECK(slot=1),
                key TEXT NOT NULL, signature TEXT NOT NULL, phase TEXT NOT NULL, state TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY, request TEXT NOT NULL, role TEXT NOT NULL,
                kind TEXT NOT NULL, body TEXT NOT NULL, reply_to TEXT, origin TEXT, origin_start INTEGER);
            CREATE INDEX IF NOT EXISTS events_by_request ON events(request,id);
            CREATE TABLE IF NOT EXISTS event_times (
                event INTEGER PRIMARY KEY, archived_at REAL NOT NULL, occurred_at TEXT);
            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER, version INTEGER, active INTEGER NOT NULL, condition TEXT NOT NULL,
                content TEXT NOT NULL, sources TEXT NOT NULL, PRIMARY KEY(id,version));
            CREATE UNIQUE INDEX IF NOT EXISTS current_memory ON memories(id) WHERE active=1;
            CREATE TABLE IF NOT EXISTS memory_times (
                id INTEGER, version INTEGER, modified_at REAL NOT NULL, PRIMARY KEY(id,version));
            CREATE TABLE IF NOT EXISTS docs (
                ref TEXT PRIMARY KEY, target TEXT NOT NULL, text TEXT NOT NULL, vector BLOB,
                event INTEGER, lo INTEGER, hi INTEGER);
            CREATE INDEX IF NOT EXISTS event_spans ON docs(event,lo);
            CREATE INDEX IF NOT EXISTS docs_by_target ON docs(target,ref);
            CREATE VIRTUAL TABLE IF NOT EXISTS source_fts USING fts5(ref UNINDEXED, terms);
            CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts USING fts5(ref UNINDEXED, terms);
        """)
        signature = compact(identity or {})
        self.db.execute("INSERT OR IGNORE INTO meta VALUES ('identity',?)", (signature,))
        if self.db.execute("SELECT value FROM meta WHERE key='identity'").fetchone()[0] != signature:
            self.db.close()
            raise ValueError("This database belongs to a different stream or model configuration")

    def snapshot(self):
        """Freeze this connection's entire state, including its current transaction and indexes."""
        if self.db.in_transaction:
            # FTS5 can retain its latest postings outside the database pager until the
            # next savepoint. Flush the virtual tables while keeping the outer transaction open.
            self.db.execute("SAVEPOINT snapshot_indexes")
            self.db.execute("RELEASE snapshot_indexes")
        image = self.db.serialize()
        # serialize() includes the visible WAL pages. A detached in-memory database has
        # no WAL file, so its standalone image must open in rollback-journal mode.
        if image[18:20] == bytes((2, 2)):
            image = image[:18] + bytes((1, 1)) + image[20:]
        return image

    @classmethod
    def from_snapshot(cls, snapshot, counter, embed):
        """Restore an independent SQLite database. Requires Python 3.11+ with SQLite serialization."""
        store = cls(":memory:", counter, embed)
        try:
            store.db.deserialize(snapshot)
        except BaseException:
            store.db.close()
            raise
        return store

    def fork(self, snapshot=None):
        image = self.snapshot() if snapshot is None else snapshot
        return self.from_snapshot(image, self.counter, self.embed)

    @contextmanager
    def transaction(self, *, discard=False):
        self.db.execute("BEGIN IMMEDIATE")
        try:
            yield
            if discard:
                self.db.rollback()
            else:
                self.db.commit()
        except BaseException:
            self.db.rollback()
            raise

    def _index(self, ref, target, text, event=None, lo=None, hi=None):
        self.db.execute("INSERT INTO docs(ref,target,text,event,lo,hi) VALUES (?,?,?,?,?,?)",
                        (ref, target, text, event, lo, hi))
        terms = " ".join(WORDS.findall(text.casefold()))
        self.db.execute(f"INSERT INTO {target}_fts(ref,terms) VALUES (?,?)", (ref, terms))

    def event(self, request, role, kind, body, *, reply_to=None, origin=None, origin_start=0, occurred_at=None):
        self.db.execute("SAVEPOINT archive_event")
        try:
            row = self.db.execute("INSERT INTO events(request,role,kind,body,reply_to,origin,origin_start) VALUES (?,?,?,?,?,?,?)",
                                  (request, role, kind, body, reply_to, origin, origin_start))
            number = row.lastrowid
            self.db.execute("INSERT INTO event_times VALUES (?,?,?)", (number, time.time(), occurred_at))
            for lo, hi in spans(body, self.counter):
                self._index(f"e{number}:{lo}-{hi}", "source", body[lo:hi], number, lo, hi)
        except BaseException:
            self.db.execute("ROLLBACK TO archive_event")
            raise
        finally:
            self.db.execute("RELEASE archive_event")
        return f"e{number}"

    def resolve(self, ref, *, with_times=False):
        if not isinstance(ref, str):
            raise InvalidAction("Expected a reference string")
        match = EVENT.fullmatch(ref)
        if match:
            event, lo, hi = match.groups()
            row = self.db.execute("SELECT * FROM events WHERE id=?", (event,)).fetchone()
            if row is not None:
                start, end = (int(lo), int(hi)) if lo is not None else (0, len(row["body"]))
                if 0 <= start <= end <= len(row["body"]) and (lo is None or start < end):
                    times = None
                    if with_times:
                        times = self.db.execute("SELECT archived_at,occurred_at FROM event_times WHERE event=?",
                                                (event,)).fetchone()
                    return {"ref": ref, "request": row["request"], "role": row["role"],
                            "kind": row["kind"], "reply_to": row["reply_to"],
                            **(dict(times) if times else {}),
                            **({"origin": row["origin"], "offset": row["origin_start"] + start} if row["origin"] else {}),
                            "text": row["body"][start:end]}
        match = MEMORY.fullmatch(ref)
        if match:
            row = self.db.execute("SELECT * FROM memories WHERE id=? AND version=?", match.groups()).fetchone()
            if row is not None:
                times = None
                if with_times:
                    times = self.db.execute("SELECT modified_at FROM memory_times WHERE id=? AND version=?",
                                            match.groups()).fetchone()
                return {"ref": ref, "condition": row["condition"], "content": row["content"],
                        **(dict(times) if times else {}),
                        "sources": json.loads(row["sources"]), "active": bool(row["active"])}
        raise InvalidAction(f"Unknown reference {ref}")

    def feedback_for_memory(self, memory):
        """Return observed answer/feedback pairs for cited feedback and later uses of this version."""
        cases = set()
        cited = set()
        for source in memory["sources"]:
            match = EVENT.fullmatch(source)
            if match:
                event = self.resolve(f"e{match[1]}")
                if event["role"] == "user" and event["kind"] == "feedback":
                    cases.add(event["request"])
                    cited.add(event["ref"])
        if not cases:
            return []
        # Live deliveries link context -> management decision and answer -> context.
        # Read later feedback on actual uses too, even if the writer left this version active.
        for row in self.db.execute("""
            SELECT DISTINCT c.request FROM events c
            JOIN events d ON d.id=CAST(substr(c.reply_to,2) AS INTEGER)
            WHERE c.kind='delivered_context' AND c.reply_to='e'||d.id AND d.kind IN ('prepare','refine')
              AND EXISTS (SELECT 1 FROM json_each(d.body,'$.selected') AS s
                          WHERE CASE WHEN s.type='object' THEN json_extract(s.value,'$.ref') END=?)
        """, (memory["ref"],)):
            cases.add(row[0])

        rows = []
        for case in sorted(cases):
            for row in self.db.execute("""
                SELECT f.id AS fid, f.body, a.id AS aid, a.body AS answer,
                       (SELECT body FROM events q WHERE q.request=f.request AND q.role='user'
                        AND q.kind IN ('request','recorded_message') ORDER BY id LIMIT 1) AS task
                FROM events f JOIN events a ON a.id=CAST(substr(f.reply_to,2) AS INTEGER)
                WHERE f.request=? AND f.role='user' AND f.kind='feedback' AND f.reply_to='e'||a.id
                  AND a.request=f.request AND a.role='assistant' AND a.kind IN ('answer','recorded_message')
                ORDER BY f.id
            """, (case,)):
                feedback = json.loads(row["body"])
                if not (feedback.get("text") or feedback.get("actions")):
                    continue
                ref = f"e{row['fid']}"
                rows.append((row["fid"], dict(feedback_ref=ref, cited=ref in cited,
                            answer_ref=f"e{row['aid']}", task=row["task"] or "", answer=row["answer"],
                            text=feedback.get("text") or "", actions=feedback.get("actions") or [])))
        return [pair for _, pair in sorted(rows)]

    def open(self, ref, neighbors=False, *, with_times=False):
        record = self.resolve(ref, with_times=with_times)
        match = EVENT.fullmatch(ref)
        if not match:
            yield record
            return
        event = int(match[1])
        if match[2] is None and record["text"]:
            for row in self.db.execute("SELECT ref FROM docs WHERE event=? ORDER BY lo", (event,)):
                yield self.resolve(row[0], with_times=with_times)
        else:
            yield record
        if neighbors:
            # Adjacent fragments and the immediately preceding/following events within this request.
            for op, order, offset in (("<", "DESC", match[2]), (">", "ASC", match[2])):
                if offset is not None:
                    row = self.db.execute(f"SELECT ref FROM docs WHERE event=? AND lo {op} ? "
                                          f"ORDER BY lo {order} LIMIT 1", (event, int(offset))).fetchone()
                    if row:
                        yield self.resolve(row[0], with_times=with_times)
                row = self.db.execute(f"SELECT d.ref FROM events e JOIN docs d ON d.event=e.id "
                                      f"WHERE e.request=? AND e.id {op} ? ORDER BY e.id {order},d.lo {order} LIMIT 1",
                                      (record["request"], event)).fetchone()
                if row:
                    yield self.resolve(row[0], with_times=with_times)

    def open_case(self, ref, *, before_event=None, with_times=False):
        """Open recorded answer endings and their observed feedback in the anchor's case."""
        event = EVENT.fullmatch(ref)
        if event is None:
            raise InvalidAction("open_case requires an archived event")
        anchor = self.resolve(ref)
        if before_event is not None:
            current = self.db.execute("SELECT request FROM events WHERE id=?", (before_event,)).fetchone()
            if int(event[1]) >= before_event or anchor["request"] == current["request"]:
                return

        answer_ref = None
        if anchor["kind"] == "feedback":
            answer_ref = anchor["reply_to"]
            if not answer_ref:
                return
        elif anchor["role"] == "assistant" and anchor["kind"] in ("answer", "recorded_message"):
            answer_ref = f"e{event[1]}"
        answers = self.db.execute("""
            SELECT id, (SELECT ref FROM docs WHERE event=a.id ORDER BY lo DESC LIMIT 1) AS ending
            FROM events a WHERE request=? AND role='assistant' AND kind IN ('answer','recorded_message')
              AND (? IS NULL OR id<?) AND (? IS NULL OR 'e'||id=?) ORDER BY id
        """, (anchor["request"], before_event, before_event, answer_ref, answer_ref))
        for answer in answers:
            request = self.db.execute("""
                SELECT id FROM events WHERE request=? AND id<? AND role='user'
                  AND kind IN ('request','recorded_message','feedback') ORDER BY id DESC LIMIT 1
            """, (anchor["request"],answer["id"])).fetchone()
            condition = {"preceding_user_event":{"ref":f"e{request['id']}"}} if request else {}
            feedback = self.db.execute("""
                SELECT id FROM events WHERE request=? AND role='user' AND kind='feedback'
                  AND reply_to=? AND (? IS NULL OR id<?) ORDER BY id
            """, (anchor["request"], f"e{answer['id']}", before_event, before_event))
            feedback_rows = feedback.fetchall()
            for row in feedback_rows:
                # Keep the link to the actual answer and its original character offsets.
                yield {**next(self.open(f"e{row['id']}", with_times=with_times)), **condition}
            if answer["ending"]:
                # Executed actions can occur at the end of a long tool trajectory.
                yield {**self.resolve(answer["ending"], with_times=with_times), **condition,
                       "linked_feedback":"observed" if feedback_rows else "not_observed"}

    def _vectors(self, texts):
        vectors = np.asarray(self.embed(texts), dtype=np.float32)
        if vectors.ndim != 2 or len(vectors) != len(texts):
            raise ValueError("Embedding endpoint returned an invalid batch")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if np.any(norms == 0) or not np.all(np.isfinite(norms)):
            raise ValueError("Embedding endpoint returned a zero or non-finite vector")
        return vectors / norms

    @staticmethod
    def _search_scope(target, exclude_events, primary_evidence):
        excluded = set()
        if target == "source":
            for ref in exclude_events:
                if isinstance(ref, int):
                    excluded.add(ref)
                else:
                    event = EVENT.fullmatch(ref)
                    if event is None:
                        raise InvalidAction("Expected an event to exclude from search")
                    excluded.add(int(event[1]))
        # Filter before both top-20 cuts so copies of the current request cannot
        # displace older candidates. event is stored on the docs index.
        excluded = tuple(sorted(excluded))
        omit = f" AND d.event NOT IN ({','.join('?' for _ in excluded)})" if excluded else ""
        if target == "source" and primary_evidence:
            # The serialized delivery envelope repeats already indexed inputs. An aborted
            # manager generation is only an audit record. Both remain accessible via open.
            omit += (" AND d.event NOT IN (SELECT id FROM events WHERE "
                     "(role='runtime' AND kind='delivered_context') OR (role='manager' "
                     "AND kind IN ('prepare','refine') AND CASE WHEN json_valid(body) "
                     "THEN json_extract(body,'$.status')='noop' ELSE 1 END))")
        return omit, excluded

    def has_candidates(self, target, *, exclude_events=(), primary_evidence=False):
        omit, excluded = self._search_scope(target, exclude_events, primary_evidence)
        return self.db.execute("SELECT 1 FROM docs d WHERE target=?" + omit + " LIMIT 1",
                               (target, *excluded)).fetchone() is not None

    def index_vectors(self, target, *, exclude_events=(), primary_evidence=False):
        omit, excluded = self._search_scope(target, exclude_events, primary_evidence)
        while True:
            rows = self.db.execute("SELECT ref,text FROM docs d WHERE target=? AND vector IS NULL"
                                   + omit + " ORDER BY ref LIMIT 32", (target, *excluded)).fetchall()
            if not rows:
                break
            vectors = self._vectors([r["text"] for r in rows])
            self.db.executemany("UPDATE docs SET vector=? WHERE ref=?",
                                [(vec.tobytes(), row["ref"]) for vec, row in zip(vectors, rows)])

    def search(self, query, target, *, exclude_events=(), primary_evidence=False):
        if target not in ("source", "memory") or not isinstance(query, str) or not query.strip():
            raise InvalidAction("search requires a query and a source or memory target")
        omit, excluded = self._search_scope(target, exclude_events, primary_evidence)
        args = (target, *excluded)
        if not self.db.execute("SELECT 1 FROM docs d WHERE target=?" + omit + " LIMIT 1", args).fetchone():
            return []
        words = dict.fromkeys(WORDS.findall(query.casefold()))
        sparse = []
        if words:
            expr = " OR ".join('"' + word + '"' for word in words)
            table = target + "_fts"
            join = " JOIN docs d ON d.ref=f.ref" if omit else ""
            sparse = [row[0] for row in self.db.execute(
                f"SELECT f.ref FROM {table} f{join} WHERE {table} MATCH ?{omit} ORDER BY f.rank,f.ref LIMIT 20",
                (expr, *excluded))]
        self.index_vectors(target, exclude_events=excluded, primary_evidence=primary_evidence)
        query_vector = self._vectors([query])[0]
        dense = []
        cursor = self.db.execute("SELECT ref,vector FROM docs d WHERE target=?" + omit, args)
        while rows := cursor.fetchmany(256):
            vectors = np.stack([np.frombuffer(row["vector"], dtype=np.float32) for row in rows])
            scores = vectors @ query_vector
            dense.extend((float(score), row["ref"]) for score, row in zip(scores, rows))
            dense.sort(key=lambda v: (-v[0], v[1]))
            del dense[20:]
        fusion = defaultdict(float)
        for ranking in (sparse, [ref for _, ref in dense]):
            for rank, ref in enumerate(ranking, 1):
                fusion[ref] += 1 / (60 + rank)
        hits = []
        for ref in sorted(fusion, key=lambda key: (-fusion[key], key))[:10]:
            text = self.db.execute("SELECT text FROM docs WHERE ref=?", (ref,)).fetchone()[0]
            hit = {"ref": ref, "preview": self.counter.clip(text, 96)}
            if target == "source":
                record = self.resolve(ref)
                hit.update(role=record["role"], kind=record["kind"])
            hits.append(hit)
        return hits

    def _measure(self):
        """Token cost of the active bank under the same serialization used for capacity."""
        records = [{"ref": f"m{row['id']}@{row['version']}", "condition": row["condition"],
                    "content": row["content"], "sources": json.loads(row["sources"])}
                   for row in self.db.execute("SELECT * FROM memories WHERE active=1 ORDER BY id")]
        return self.counter.count(compact(records)) if records else 0

    def memory_usage(self):
        """Cached measurement for the per-turn budget; invalidated by every committed patch.

        The cache is keyed on a counter bumped only after a patch commits, so a rolled-back
        transaction can never leave an uncommitted size behind.
        """
        if self._usage_cache[0] != self._usage_key:
            self._usage_cache[:] = [self._usage_key, self._measure()]
        return self._usage_cache[1]

    def source_refs(self, refs, known):
        """Resolve observed versions to immutable original evidence, without modifying the bank."""
        if not isinstance(refs, list) or not refs:
            raise InvalidAction("Nonempty source citations required")
        expanded = {}
        for ref in refs:
            if not isinstance(ref, str):
                raise InvalidAction("Expected a source or version reference")
            known(ref)
            record = self.resolve(ref)
            for source in record.get("sources", [ref]):
                if not EVENT.fullmatch(source):
                    raise InvalidAction("Memory provenance must resolve to original events or spans")
                if source != ref:
                    self.resolve(source)
                expanded[source] = None
        return list(expanded)

    def patch(self, upserts, retire_ids, known, capacity, *, expand_sources=False, preserve_unchanged_sources=False):
        """Apply a validated final action as a unit, including versions, FTS and dense-index changes."""
        if not isinstance(upserts, list) or not isinstance(retire_ids, list):
            raise InvalidAction("upserts and retire_ids must be lists")
        if not upserts and not retire_ids:
            return []
        self.db.execute("SAVEPOINT memory_patch")
        changed, redundant = [], []  # redundant: retire ids the patch already retired
        retired = set()  # versions this patch already deactivated
        try:
            # Resolve against the pre-commit state; a new version in this patch cannot
            # become another proposal's evidence.
            if expand_sources:
                prepared = []
                for item in upserts:
                    if not isinstance(item, dict):
                        raise InvalidAction("A memory upsert must be an object")
                    prepared.append(dict(item, sources=self.source_refs(item.get("sources"), known)))
                upserts = prepared
            fields = {"condition", "content", "sources"}
            allowed = [fields, fields | {"ref"}]
            if preserve_unchanged_sources:
                allowed.append({"ref", "withdraw", "sources"})
            for item in upserts:
                if not isinstance(item, dict) or set(item) not in allowed:
                    raise InvalidAction("Invalid upsert fields")
                if "withdraw" in item:
                    ref = item["ref"]
                    known(ref)
                    if not isinstance(ref, str) or not MEMORY.fullmatch(ref):
                        raise InvalidAction("Source withdrawal requires a versioned memory")
                    old = self.resolve(ref)
                    item = dict(item, condition=old["condition"], content=old["content"])
                for key in ("condition", "content"):
                    if not isinstance(item[key], str) or not item[key].strip():
                        raise InvalidAction(f"Empty {key}")
                sources = item["sources"]
                if not isinstance(sources, list) or not sources:
                    raise InvalidAction("A memory requires source citations")
                for source in sources:
                    if not expand_sources:
                        known(source)
                    if not EVENT.fullmatch(source):
                        raise InvalidAction("Memory citations must point to original events or spans")
                    self.resolve(source)
                if "ref" in item:
                    ref = item["ref"]
                    known(ref)
                    mid, version = self._retire(ref)
                    retired.add(ref)
                    version += 1
                    if preserve_unchanged_sources:
                        old = self.resolve(ref)
                        unchanged = item["condition"] == old["condition"] and item["content"] == old["content"]
                        if unchanged:
                            sources = list(dict.fromkeys(old["sources"] + sources))
                        if "withdraw" in item:
                            withdrawal = item["withdraw"]
                            if not unchanged or not isinstance(withdrawal, dict) or set(withdrawal) != {"refs", "reason"}:
                                raise RecoverableAction("Source withdrawal requires an unchanged claim, refs and reason")
                            removed = withdrawal["refs"]
                            if (not isinstance(removed, list) or not removed or
                                    any(r not in old["sources"] for r in removed) or
                                    not isinstance(withdrawal["reason"], str) or not withdrawal["reason"].strip()):
                                raise RecoverableAction("Name the prior source citations being withdrawn and explain why")
                            sources = [r for r in sources if r not in removed]
                            if not sources:
                                raise RecoverableAction("Keep a supporting source, supply a replacement, or retire the memory")
                else:
                    mid = self.db.execute("SELECT coalesce(max(id),0)+1 FROM memories").fetchone()[0]
                    version = 1
                ref = f"m{mid}@{version}"
                self.db.execute("INSERT INTO memories VALUES (?,?,1,?,?,?)",
                                (mid, version, item["condition"], item["content"], compact(sources)))
                self.db.execute("INSERT INTO memory_times VALUES (?,?,?)", (mid, version, time.time()))
                self._index(ref, "memory", item["condition"] + "\n" + item["content"])
                changed.append(ref)
            for ref in retire_ids:
                known(ref)
                if ref in retired:
                    # Revising a version retires it implicitly. Listing it again names the
                    # same intent, so it is redundant rather than contradictory.
                    redundant.append(ref)
                    continue
                self._retire(ref)
                retired.add(ref)
                changed.append(ref)
            usage = self._measure()  # uncached: this value may describe a state that rolls back
            if usage > capacity:
                # Both the size and the overflow are actionable, so the model can merge or retire.
                raise RecoverableAction(f"Active memory needs {usage} tokens, limit is {capacity}; "
                                        f"retire or merge {usage - capacity} tokens")
        except BaseException:
            self.db.execute("ROLLBACK TO memory_patch")
            raise
        finally:
            self.db.execute("RELEASE memory_patch")
        self._usage_key += 1  # committed: retire the cached size
        return changed

    def _retire(self, ref):
        match = MEMORY.fullmatch(ref)
        if not match:
            raise InvalidAction("Expected a versioned memory reference")
        mid, version = map(int, match.groups())
        row = self.db.execute("UPDATE memories SET active=0 WHERE id=? AND version=? AND active=1", (mid, version))
        if row.rowcount != 1:
            raise RecoverableAction(f"Stale or inactive memory {ref}")
        self.db.execute("DELETE FROM memory_fts WHERE ref=?", (ref,))
        self.db.execute("DELETE FROM docs WHERE ref=?", (ref,))
        return mid, version
