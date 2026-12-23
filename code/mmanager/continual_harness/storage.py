"""One sequential service stream: immutable evidence, versioned memories and two retrieval indexes."""
from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from contextlib import contextmanager
from itertools import zip_longest
import json
import re
import sqlite3
import time
from pathlib import Path


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _avoid(row):
    """Old frozen banks may be queried without a schema upgrade."""
    if "avoid" not in row.keys() or not row["avoid"]:
        return {}
    fields = {"avoid": row["avoid"]}
    if "avoid_sources" in row.keys() and row["avoid_sources"]:
        fields["avoid_sources"] = json.loads(row["avoid_sources"])
    return fields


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
MEMORY_TARGETS = ("task", "memory_policy", "context_policy")
WRITE_POLICIES = {"feedback_policy": "interpretation", "storage_policy": "retain", "update_policy": "op"}
PUBLIC_ROLES = ("system", "user", "assistant", "tool", "source")
# Legacy task records can cite the manager's own archived decision. Keep their original
# versions for audit and historical baselines, but omit them from the isolated task view.
PUBLIC_TASK_SOURCES = """NOT EXISTS (
    SELECT 1 FROM json_each(m.sources) s LEFT JOIN events e ON e.id=CAST(substr(s.value,2) AS INTEGER)
    WHERE s.value NOT LIKE 'e%' OR e.id IS NULL OR e.role NOT IN ('system','user','assistant','tool','source')
)"""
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
        self._upgrade_policy_storage()

    def _upgrade_policy_storage(self):
        # Old snapshots and live files have the same archived evidence and version IDs.
        # Serialize the schema change with other writers, including after deserialize().
        with self.transaction():
            columns = {row["name"] for row in self.db.execute("PRAGMA table_info(memories)")}
            if "target" not in columns:
                self.db.execute("ALTER TABLE memories ADD COLUMN target TEXT NOT NULL DEFAULT 'task' "
                                "CHECK(target IN ('task','memory_policy','context_policy'))")
            self.db.execute("CREATE INDEX IF NOT EXISTS active_target ON memories(target,id,version) WHERE active=1")
            self.db.execute("CREATE INDEX IF NOT EXISTS events_by_reply ON events(reply_to,kind)")
            self._upgrade_case_storage()
            for column in ("binding", "avoid", "avoid_sources"):
                if column not in columns:
                    self.db.execute(f"ALTER TABLE memories ADD COLUMN {column} TEXT")
            self.db.execute("CREATE TABLE IF NOT EXISTS request_scope (request TEXT PRIMARY KEY, keys TEXT)")
            # v10 assignments remain private. These rows are not indexed as evidence.
            self.db.execute("""CREATE TABLE IF NOT EXISTS probe (
                seq INTEGER PRIMARY KEY, request TEXT UNIQUE NOT NULL, decision TEXT UNIQUE,
                grp TEXT NOT NULL, version TEXT NOT NULL, base TEXT NOT NULL, edit TEXT NOT NULL,
                p REAL NOT NULL CHECK(p>0 AND p<1), a INTEGER CHECK(a IN (0,1)),
                CHECK(base<>edit))""")
            self.db.execute("CREATE INDEX IF NOT EXISTS probe_group ON probe(grp,seq)")
            self.db.execute("""CREATE TABLE IF NOT EXISTS outcome (
                decision TEXT PRIMARY KEY REFERENCES probe(decision), answer TEXT NOT NULL UNIQUE,
                delivered TEXT NOT NULL, mismatch INTEGER NOT NULL, feedback TEXT UNIQUE,
                y INTEGER CHECK(y IN (0,1)), CHECK(y IS NULL OR feedback IS NOT NULL))""")
            self.db.execute("CREATE TABLE IF NOT EXISTS task_control_events (feedback INTEGER PRIMARY KEY)")
            self.db.execute("""CREATE TABLE IF NOT EXISTS learning_cases (
                feedback INTEGER PRIMARY KEY, boundary TEXT, item TEXT, material TEXT,
                need TEXT, proofs TEXT, vector BLOB)""")
            self.db.execute("CREATE INDEX IF NOT EXISTS learning_scope ON learning_cases(boundary,feedback)")
            # A mixed reaction can have several retrieval cues. Only the spans in
            # learning_cases.proofs remain citable, including after a retraction.
            self.db.execute("""CREATE TABLE IF NOT EXISTS case_operations (
                feedback INTEGER, proof TEXT, need TEXT, vector BLOB,
                PRIMARY KEY(feedback,proof,need))""")
            # Private search keys for witnessed decisions. They must never appear
            # in task recall, Actor context or a rule's supporting text.
            self.db.execute("""CREATE TABLE IF NOT EXISTS skill_cases (
                boundary TEXT, feedback INTEGER, purpose TEXT, proof TEXT,
                item TEXT, material TEXT, vector BLOB,
                PRIMARY KEY(boundary, feedback, purpose, proof))""")
            if "pointers" not in {r["name"] for r in self.db.execute("PRAGMA table_info(skill_cases)")}:
                self.db.execute("ALTER TABLE skill_cases ADD COLUMN pointers TEXT")
            self.db.execute("""CREATE TABLE IF NOT EXISTS revoked_evidence (
                event INTEGER, lo INTEGER, hi INTEGER, reason TEXT, PRIMARY KEY(event,lo,hi))""")
            self.db.execute("CREATE TABLE IF NOT EXISTS review_pending (ref TEXT PRIMARY KEY, reason TEXT)")
            # IDF and average document length must depend on the reference collection alone.
            if not self.db.execute("SELECT 1 FROM sqlite_master WHERE name='interaction_fts'").fetchone():
                self.db.execute("CREATE VIRTUAL TABLE interaction_fts USING fts5(ref UNINDEXED, terms)")
                self.db.execute("""INSERT INTO interaction_fts(ref,terms)
                    SELECT s.ref,s.terms FROM source_fts s JOIN docs d ON d.ref=s.ref
                    JOIN events e ON e.id=d.event WHERE e.kind!='corpus'
                      AND e.role IN ('system','user','assistant','tool','source')""")
            if not self.db.execute("SELECT 1 FROM sqlite_master WHERE name='reference_fts'").fetchone():
                self.db.execute("CREATE VIRTUAL TABLE reference_fts USING fts5(ref UNINDEXED, terms)")
                self.db.execute("""INSERT INTO reference_fts(ref,terms)
                    SELECT s.ref,s.terms FROM source_fts s JOIN docs d ON d.ref=s.ref
                    JOIN events e ON e.id=d.event WHERE e.kind='corpus'""")
            self.db.execute("CREATE TABLE IF NOT EXISTS policy_uses "
                            "(ref TEXT, decision INTEGER, adopted INTEGER, PRIMARY KEY(ref,decision))")
            self.db.execute("CREATE TABLE IF NOT EXISTS feedback_writers "
                            "(ref TEXT PRIMARY KEY, decision INTEGER NOT NULL)")
            self.db.execute("""CREATE TABLE IF NOT EXISTS policy_outputs (
                policy TEXT, feedback TEXT, version TEXT, PRIMARY KEY(policy,feedback,version))""")
            if self.db.execute("SELECT 1 FROM sqlite_master WHERE name='delivery_inputs'").fetchone() is None:
                self.db.execute("CREATE TABLE delivery_inputs (ref TEXT, decision INTEGER, PRIMARY KEY(ref,decision))")
                for row in self.db.execute("""
                    SELECT d.id,d.body FROM events d WHERE d.role='manager' AND d.kind IN ('prepare','refine')
                      AND EXISTS (SELECT 1 FROM events c WHERE c.reply_to='e'||d.id AND c.kind='delivered_context')
                """):
                    self._index_decision(row["id"], row["body"])

    def _upgrade_case_storage(self):
        # Only a producer that knows the actual input can populate these links.
        # In older banks an unlinked dialog remains discoverable as ordinary sources.
        self.db.execute("""
            CREATE TABLE IF NOT EXISTS answer_inputs (
                answer INTEGER, position INTEGER, input INTEGER NOT NULL,
                input_link_status TEXT NOT NULL CHECK(input_link_status IN ('explicit','memorybench')),
                PRIMARY KEY(answer,position))
        """)
        self.db.execute("CREATE INDEX IF NOT EXISTS answers_by_input ON answer_inputs(input,answer)")
        self.db.execute("""
            CREATE VIEW IF NOT EXISTS feedback_cases AS
            SELECT a.id AS answer, f.id AS feedback, i.input_link_status,
                   f.id AS available_from, c.reply_to AS prepare_ref
            FROM answer_inputs i JOIN events a ON i.answer=a.id
            JOIN events f ON f.reply_to='e'||a.id AND f.request=a.request AND f.id>a.id
            LEFT JOIN events c ON 'e'||c.id=a.reply_to AND c.kind='delivered_context'
              AND c.request=a.request AND c.id=CAST(substr(a.reply_to,2) AS INTEGER)
            WHERE i.position=0 AND a.role='assistant' AND a.kind IN ('answer','recorded_message')
              AND f.role='user' AND f.kind='feedback'
              AND CASE WHEN json_valid(f.body) THEN
                  length(trim(json_extract(f.body,'$.text')))>0 OR json_array_length(f.body,'$.actions')>0
                  ELSE 0 END
        """)
        if self.db.execute("SELECT 1 FROM sqlite_master WHERE name='task_feedback_sources'").fetchone() is None:
            self.db.execute("""
                CREATE TABLE task_feedback_sources (
                    feedback INTEGER, memory_ref TEXT, source_ref TEXT,
                    PRIMARY KEY(feedback,memory_ref,source_ref))
            """)
            self.db.execute("CREATE INDEX feedback_by_memory ON task_feedback_sources(memory_ref)")
            for row in self.db.execute("SELECT id,version,sources FROM memories WHERE active=1 AND target='task'"):
                self._index_task_feedback(f"m{row['id']}@{row['version']}", json.loads(row["sources"]))

    def bind_answer_inputs(self, answer_ref, input_refs, status):
        """Persist the original chronological input, excluding private delivery envelopes."""
        answer = self.resolve(answer_ref)
        if answer["role"] != "assistant" or answer["kind"] not in ("answer", "recorded_message"):
            raise ValueError("An input binding requires an assistant answer")
        number = int(answer_ref[1:])
        bindings = []
        for position, ref in enumerate(input_refs):
            event = self.resolve(ref)
            if (event["request"] != answer["request"] or event["role"] not in PUBLIC_ROLES
                    or int(ref[1:]) >= number):
                raise ValueError("Answer inputs must precede this answer in the same public dialog")
            bindings.append((number, position, int(ref[1:]), status))
        self.db.executemany("INSERT INTO answer_inputs VALUES (?,?,?,?)", bindings)

    def feedback_case(self, feedback_ref):
        """Resolve only exact feedback edges. A fragment never changes the identity of its case."""
        event = EVENT.fullmatch(feedback_ref)
        if not event:
            return None
        row = self.db.execute("SELECT * FROM feedback_cases WHERE feedback=?", (int(event[1]),)).fetchone()
        if row is None:
            return None
        inputs = self.db.execute("SELECT input FROM answer_inputs WHERE answer=? ORDER BY position",
                                 (row["answer"],))
        return dict(kind="case", case_ref=f"case:e{row['feedback']}",
                    input_refs=[f"e{item[0]}" for item in inputs],
                    answer_ref=f"e{row['answer']}", feedback_ref=f"e{row['feedback']}",
                    input_link_status=row["input_link_status"], available_from=row["available_from"],
                    prepare_ref=row["prepare_ref"])

    def index_learning_case(self, feedback, need, proofs, protected, item, material, *, vector=None):
        """A need is a search key. Only real event spans can become evidence."""
        case = self.feedback_case(feedback)
        if not case or not need.strip():
            return False
        if any(not EVENT.fullmatch(p) or p.partition(":")[0] != feedback or ":" not in p for p in proofs):
            raise InvalidAction("Invalid learning-case citation")
        if vector is None:
            vector = self._vectors([need])[0].tobytes()
        self.db.execute("INSERT INTO learning_cases VALUES(?,?,?,?,?,?,?)",
                        (int(feedback[1:]), compact(dict(sorted(protected.items()))), item, material,
                         need, compact(proofs), vector))
        return True

    def index_operations(self, feedback, groups, protected, item, material):
        """Embed each operation once, sharing its vector with this turn's search."""
        needs = list(dict.fromkeys(g["need"] for g in groups.values()))
        proofs = list(dict.fromkeys(g["proof"] for g in groups.values()))
        vectors = dict(zip(needs, self._vectors(needs), strict=True))
        if not self.index_learning_case(feedback, needs[0], proofs, protected, item, material,
                                        vector=vectors[needs[0]].tobytes()):
            return {}
        # Single-operation cases already have the complete index. For mixed
        # cases, keep the original need-to-proof mapping even if proofs shrink.
        if len(groups) > 1:
            self.db.executemany("INSERT OR IGNORE INTO case_operations VALUES (?,?,?,?)", [
                (int(feedback[1:]), g["proof"], g["need"],
                 None if g["need"] == needs[0] else vectors[g["need"]].tobytes())
                for g in groups.values()])
        return vectors

    def operation_rows(self, protected, before, item, material):
        """Only independent, earlier cases in the authorized partition can compete."""
        return self.db.execute("""
            SELECT z.feedback,z.item,z.material,p.value AS proof,
                   coalesce(o.need,z.need) AS need,coalesce(o.vector,z.vector) AS vector
            FROM learning_cases z
            JOIN events e ON e.id=z.feedback JOIN request_scope s ON s.request=e.request
            LEFT JOIN case_operations o ON o.feedback=z.feedback
            JOIN json_each(z.proofs) p ON o.feedback IS NULL OR o.proof=p.value
            WHERE z.boundary=? AND z.feedback<? AND z.item<>? AND z.material<>?
              AND (NOT EXISTS (SELECT 1 FROM task_control_events c WHERE c.feedback=z.feedback)
                   OR EXISTS (SELECT 1 FROM task_feedback_sources t
                              WHERE t.feedback=z.feedback AND t.source_ref=p.value))
            ORDER BY z.feedback DESC""",
            (compact(dict(sorted(protected.items()))), before, item, material))

    def index_skill_cases(self, feedback, proofs, protected, item, material, options):
        """Keep the request and the reaction searchable separately from the observed operation."""
        if not proofs:
            return []
        from .feedback_records import user_text
        boundary = compact(dict(sorted(protected.items())))
        prompts = {p:self.resolve(p)["text"] for p in proofs}
        inputs = [self.resolve(r) for r in self.feedback_case(feedback)["input_refs"]]
        # The procedure being requested and the user's subsequent reaction may differ.
        # These embeddings are private search keys, never citable evidence.
        topic = "\n".join(self.counter.clip(user_text(x), 128) for x in inputs
                          if x["role"] in ("system", "user"))
        texts = {ref:"\n".join(card["trace"]) for ref,card in options.items()}
        keys = list(dict.fromkeys([*prompts.values(), *texts.values(), *([topic] if topic else [])]))
        vectors = dict(zip(keys, self._vectors(keys), strict=True))
        rows = []
        for proof, text in prompts.items():
            query = vectors[text]
            for key, vector in (("request", vectors.get(topic)), ("reaction", query)):
                if vector is not None:
                    rows.append((boundary,int(feedback[1:]),key,proof,item,material,vector.tobytes(),"[]"))
            # A directory preview should not displace an equally relevant full observation.
            ordered = sorted(texts, key=lambda r: (-float(vectors[texts[r]] @ query),
                                                   bool(options[r].get("preview"))))
            for purpose in ("context_policy", "use"):
                refs = [r for r in ordered if options[r]["mode"] == purpose.removesuffix("_policy")]
                if refs:
                    vector = query + vectors[texts[refs[0]]]
                    scale = float(vector @ vector)**0.5
                    combined = vector / scale if scale else query
                    rows.append((boundary,int(feedback[1:]),purpose,proof,item,material,
                                 combined.tobytes(),compact(refs)))
        self.db.executemany("""INSERT OR IGNORE INTO skill_cases
            (boundary,feedback,purpose,proof,item,material,vector,pointers) VALUES(?,?,?,?,?,?,?,?)""", rows)
        return keys

    def skill_rows(self, protected, before, purpose):
        return self.db.execute("""SELECT s.*, s.purpose AS need FROM skill_cases s
            JOIN learning_cases z ON z.feedback=s.feedback AND s.boundary=z.boundary
            JOIN json_each(z.proofs) p ON s.proof=p.value
            WHERE s.boundary=? AND s.feedback<? AND s.purpose=? AND s.pointers IS NOT NULL ORDER BY s.feedback DESC""",
            (compact(dict(sorted(protected.items()))), before, purpose))

    def learning_hits(self, query, protected, *, before=None, item="", material="", exact_scope=None, limit=8):
        """Search the need index inside the authorized partition before any top-k cut."""
        rows = self.db.execute("""SELECT z.* FROM learning_cases z
            JOIN events e ON e.id=z.feedback JOIN request_scope s ON s.request=e.request
            WHERE z.boundary=? AND z.feedback<? AND z.item<>? AND z.material<>?
            AND (? IS NULL OR z.proofs<>'[]')
            AND (? IS NULL OR s.keys=?)
            AND (z.feedback NOT IN (SELECT feedback FROM task_control_events)
                 OR (? IS NOT NULL AND EXISTS (
                     SELECT 1 FROM task_feedback_sources t, json_each(z.proofs) p
                     WHERE t.feedback=z.feedback AND t.source_ref=p.value)))
            ORDER BY z.feedback DESC""",
            (compact(dict(sorted(protected.items()))), before or 2**62, item, material, before,
             exact_scope, exact_scope, before))
        import numpy as np
        ranked = []
        vec = None
        for r in rows:
            if vec is None:
                vec = self._vectors([query])[0]
            score = float(np.frombuffer(r["vector"], dtype=np.float32) @ vec)
            ranked.append((score, r))
        items, materials, hits = set(), set(), []
        for score, row in sorted(ranked, key=lambda pair: -pair[0]):
            if row["item"] in items or row["material"] in materials:
                continue
            case = self.feedback_case("e"+str(row["feedback"]))
            if not case or not self.case_visible(case):
                continue
            hits.append((case, row, score))
            items.add(row["item"])
            materials.add(row["material"])
            if len(hits) >= limit:
                break
        return hits

    def withdrawn(self, ref):
        ev = EVENT.fullmatch(ref)
        if not ev:
            return False
        return self.db.execute("SELECT 1 FROM revoked_evidence WHERE event=? AND lo<? AND hi>? LIMIT 1",
                               (int(ev[1]), int(ev[3] or 2**62), int(ev[2] or 0))).fetchone() is not None

    def case_visible(self, case):
        return all(not self.withdrawn(r) for r in [*case["input_refs"], case["answer_ref"], case["feedback_ref"]])

    def invalidate_source(self, ref, reason):
        """Trusted archive operation. Keep original text, block every overlapping dependency immediately."""
        if not EVENT.fullmatch(ref) or not reason.strip():
            raise InvalidAction("A source withdrawal requires an event or fragment and a reason")
        self.resolve(ref)
        ev = EVENT.fullmatch(ref)
        event, lo, hi = int(ev[1]), int(ev[2] or 0), int(ev[3] or 2**62)
        self.db.execute("SAVEPOINT revoke_source")
        affected = []
        try:
            self.db.execute("INSERT OR IGNORE INTO revoked_evidence VALUES(?,?,?,?)", (event,lo,hi,reason))
            candidates = list(self.db.execute("""SELECT 'm'||m.id||'@'||m.version
                FROM memories m WHERE m.active AND EXISTS (
                    SELECT 1 FROM json_each(m.sources) WHERE value=?1 OR value GLOB ?2
                    UNION ALL
                    SELECT 1 FROM json_each(m.avoid_sources) WHERE value=?1 OR value GLOB ?2
                )""", (f"e{event}", f"e{event}:*")))
            for (version,) in candidates:
                record = self.resolve(version)
                sources = record["sources"]
                left = [s for s in sources if not self.withdrawn(s)]
                if len(left) == len(sources) and not any(map(self.withdrawn, record.get("avoid_sources", []))):
                    continue
                affected.append(version)
                if not left:
                    self._retire(version)
                else:
                    self.db.execute("INSERT OR REPLACE INTO review_pending VALUES(?,?)", (version, reason))
                    self.db.execute("DELETE FROM task_feedback_sources WHERE memory_ref=?", (version,))
            self._usage_key += 1
        except BaseException:
            self.db.execute("ROLLBACK TO revoke_source")
            raise
        finally:
            self.db.execute("RELEASE revoke_source")
        return affected

    def _index_task_feedback(self, ref, sources):
        self.db.executemany("""
            INSERT OR IGNORE INTO task_feedback_sources(feedback,memory_ref,source_ref)
            SELECT id,?,? FROM events WHERE id=? AND role='user' AND kind='feedback'
        """, [(ref, source, int(EVENT.fullmatch(source)[1])) for source in sources])

    def obsolete_support(self, ref):
        """A retired citation remains inspectable but cannot silently reactivate its old rule."""
        event = EVENT.fullmatch(ref)
        if not event:
            return False
        if self.db.execute("SELECT 1 FROM task_control_events WHERE feedback=?", (event[1],)).fetchone():
            # A mixed turn remains unavailable as a whole. Only its independently
            # retained task evidence may survive, while the exact support is live.
            return not self.db.execute("""
                SELECT 1 FROM learning_cases z, json_each(z.proofs) p, task_feedback_sources t
                WHERE z.feedback=? AND t.feedback=z.feedback AND p.value=? AND t.source_ref=p.value
            """, (event[1], ref)).fetchone()
        lo, hi = int(event[2] or 0), int(event[3] or 2**62)
        seen = False
        for row in self.db.execute("""
                SELECT s.value, m.active FROM memories m, json_each(m.sources) s
                WHERE m.binding IS NOT NULL AND m.target='task' AND
                      (s.value=? OR s.value GLOB ?)
                """, ("e"+event[1], "e"+event[1]+":*")):
            prior = EVENT.fullmatch(row[0])
            if lo < int(prior[3] or 2**62) and int(prior[2] or 0) < hi:
                if row["active"]:
                    return False
                seen = True
        return seen

    def tasks_for_feedback(self, feedback_ref):
        event = EVENT.fullmatch(feedback_ref)
        if not event:
            return []
        rows = self.db.execute("""
            SELECT memory_ref,source_ref FROM task_feedback_sources WHERE feedback=? ORDER BY memory_ref
        """, (int(event[1]),))
        refs = {}
        for ref, source in rows:
            span = EVENT.fullmatch(source)
            if event[2] and span[2] and (int(event[2]) >= int(span[3]) or int(span[2]) >= int(event[3])):
                continue
            if self.visible_ref(ref, memory_target="task", public_only=True):
                refs[ref] = None
        return list(refs)

    def credit_summary(self):
        """Recompute operation effects from assigned decisions, including pending outcomes."""
        from .feedback_credit import summary
        return summary(self)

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
            store._upgrade_policy_storage()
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
            if role == "manager" and kind in ("prepare", "refine"):
                self._index_decision(number, body)
            for lo, hi in spans(body, self.counter):
                ref = f"e{number}:{lo}-{hi}"
                self._index(ref, "source", body[lo:hi], number, lo, hi)
                if role in PUBLIC_ROLES:
                    channel = "reference" if kind == "corpus" else "interaction"
                    terms = " ".join(WORDS.findall(body[lo:hi].casefold()))
                    self.db.execute(f"INSERT INTO {channel}_fts(ref,terms) VALUES (?,?)", (ref, terms))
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
                        **_avoid(row),
                        **({"target": row["target"]} if row["target"] != "task" else {}),
                        **(dict(times) if times else {}),
                        **({"binding": json.loads(row["binding"])} if row["binding"] else {}),
                        "sources": json.loads(row["sources"]), "active": bool(row["active"])}
        raise InvalidAction(f"Unknown reference {ref}")

    def visible_ref(self, ref, *, memory_target=None, public_only=False):
        """Check an archive/read capability without revealing the text of a rejected record."""
        if not isinstance(ref, str):
            return False
        memory = MEMORY.fullmatch(ref)
        if memory:
            if public_only and self.db.execute("SELECT 1 FROM review_pending WHERE ref=?", (ref,)).fetchone():
                return False
            if public_only and memory_target is None:
                memory_target = "task"
            guard = " AND " + PUBLIC_TASK_SOURCES if public_only and memory_target == "task" else ""
            row = self.db.execute("SELECT target,active FROM memories m WHERE id=? AND version=?" + guard,
                                  memory.groups()).fetchone()
            return bool(row and (memory_target is None or row["target"] == memory_target)
                        and (not (public_only or memory_target) or row["active"]))
        event = EVENT.fullmatch(ref)
        if not event:
            return False
        row = self.db.execute("SELECT role FROM events WHERE id=?", (event[1],)).fetchone()
        return bool(row and (not public_only or (row["role"] in PUBLIC_ROLES and not self.withdrawn(ref))))

    def _index_decision(self, number, body):
        try:
            trace = json.loads(body)
        except ValueError:
            return
        if not isinstance(trace, dict):
            return
        adopted = set(trace.get("policy_adopted", [])) if trace.get("status") == "accepted" else set()
        self.db.executemany("INSERT OR IGNORE INTO policy_uses VALUES (?,?,?)",
                            [(r, number, r in adopted) for r in trace.get("policy_loaded", [])
                             if isinstance(r, str) and MEMORY.fullmatch(r)])
        refs = set()
        if trace.get("status")=="accepted" and trace.get("base_harness")=="scoped_induction_feedback":
            if trace.get("role") == "refine":
                # A batch may create a version solely from older cases. Its writer
                # is this exact decision even if no evidence belongs to this turn.
                self.db.executemany("INSERT OR IGNORE INTO feedback_writers VALUES (?,?)",
                                    [(e["ref"], number) for e in trace.get("edits", [])
                                     if e.get("op") != "delete" and e.get("ref")])
                if "interpret_adopted" in trace:
                    from .feedback_trace import adoption_links
                    self.db.executemany("INSERT OR IGNORE INTO policy_outputs VALUES (?,?,?)", [
                        (policy, origin, edit["ref"]) for edit in trace.get("edits", [])
                        if edit["op"] != "delete" for policy, origin in adoption_links(self, trace, edit)])
            refs.update(trace.get("selection_methods", []))
        for item in trace.get("selected", []):
            if isinstance(item, dict):
                refs.update(r for r in [item.get("ref"), *item.get("sources", [])]
                            if isinstance(r, str) and MEMORY.fullmatch(r))
        for item in trace.get("delivery_lineage", []):
            refs.update(r for r in item.get("memory_refs", []) if isinstance(r, str) and MEMORY.fullmatch(r))
        self.db.executemany("INSERT OR IGNORE INTO delivery_inputs VALUES (?,?)", [(r, number) for r in refs])

    def _delivery_feedback(self, decisions, *, limit=None):
        """Actual feedback to the actual answer produced from this decision's delivered context."""
        if not decisions:
            return []
        # All three links are immutable event references, including which turn of a multi-turn case.
        sql = """
            SELECT f.id AS fid, f.body, a.id AS aid, a.body AS answer, f.request,
                   c.id AS cid, c.reply_to AS decision
            FROM events c JOIN events a ON a.reply_to='e'||c.id AND a.request=c.request
            JOIN events f ON f.reply_to='e'||a.id AND f.request=a.request
            WHERE c.kind='delivered_context' AND c.reply_to IN (SELECT value FROM json_each(?))
              AND a.role='assistant' AND a.kind='answer' AND f.role='user' AND f.kind='feedback'
              AND (json_extract(f.body,'$.text')!='' OR json_array_length(f.body,'$.actions')>0)
            ORDER BY f.id DESC
        """
        params = [compact([f"e{d}" for d in decisions])]
        if limit is not None:
            sql += " LIMIT ?"
            params.append(limit)
        return [dict(row) for row in self.db.execute(sql, params)]

    def feedback_for_memory(self, memory):
        """Cited-case context plus feedback on actual direct and summarized uses of this version."""
        cited_cases, cited = set(), set()
        for source in memory["sources"]:
            match = EVENT.fullmatch(source)
            if match:
                event = self.resolve(f"e{match[1]}")
                if event["role"] == "user" and event["kind"] == "feedback":
                    cited_cases.add(event["request"])
                    cited.add(event["ref"])
        decisions = [r[0] for r in self.db.execute("SELECT decision FROM delivery_inputs WHERE ref=?", (memory["ref"],))]
        used = {r["fid"] for r in self._delivery_feedback(decisions)}
        if not used and not cited_cases:
            return []
        rows = self.db.execute("""
            SELECT f.id AS fid, f.body, a.id AS aid, a.body AS answer,
                   (SELECT body FROM events q WHERE q.request=f.request AND q.role='user'
                    AND q.kind IN ('request','recorded_message') ORDER BY id LIMIT 1) AS task
            FROM events f JOIN events a ON a.id=CAST(substr(f.reply_to,2) AS INTEGER)
            WHERE (f.request IN (SELECT value FROM json_each(?)) OR f.id IN (SELECT value FROM json_each(?)))
              AND f.role='user' AND f.kind='feedback' AND f.reply_to='e'||a.id AND a.request=f.request
              AND a.role='assistant' AND a.kind IN ('answer','recorded_message') ORDER BY f.id
        """, (compact(sorted(cited_cases)), compact(sorted(used))))
        pairs = []
        for row in rows:
            feedback = json.loads(row["body"])
            if feedback.get("text") or feedback.get("actions"):
                ref = f"e{row['fid']}"
                pairs.append(dict(feedback_ref=ref, cited=ref in cited, answer_ref=f"e{row['aid']}",
                                  task=row["task"] or "", answer=row["answer"], text=feedback.get("text") or "",
                                  actions=feedback.get("actions") or []))
        return pairs

    def policy_history(self, ref, limit=4, *, adopted_only=False):
        """Recent observed action/outcome links for one policy version; linkage does not assign causal credit."""
        if not self.visible_ref(ref) or self.resolve(ref).get("target", "task") == "task":
            return []
        rows = self.db.execute("""
            SELECT d.id,d.body,d.kind,u.adopted FROM policy_uses u JOIN events d ON d.id=u.decision
            WHERE u.ref=? AND (?=0 OR u.adopted=1) ORDER BY u.decision DESC LIMIT ?
        """, (ref, adopted_only, limit))
        result = []
        for row in rows:
            trace = json.loads(row["body"])
            alignment = next((a for a in trace.get("policy_alignment", []) if a.get("ref") == ref), {})
            changes = trace.get("changed", [])
            if row["kind"] == "refine" and "interpret_adopted" in trace:
                changes = [r[0] for r in self.db.execute(
                    "SELECT version FROM policy_outputs WHERE policy=? AND feedback=?",
                    (ref, trace["feedback_ref"]))]
            # An updated task version can affect a later answer through a direct quote or a summary.
            # For a changed policy version, only a later declared adoption establishes a use link.
            later = self.db.execute("""
                SELECT decision,ref FROM delivery_inputs WHERE decision>? AND ref IN (SELECT value FROM json_each(?))
                UNION SELECT decision,ref FROM policy_uses WHERE decision>? AND adopted=1
                    AND ref IN (SELECT value FROM json_each(?))
            """, (row["id"], compact(changes), row["id"], compact(changes)))
            via = defaultdict(list)
            for use in later:
                via[use["decision"]].append(use["ref"])
            outcomes = []
            for f in self._delivery_feedback([row["id"], *via], limit=limit) if row["adopted"] else ():
                if self.withdrawn(f"e{f['fid']}"):
                    continue
                decision = int(f["decision"][1:])
                public = json.loads(f["body"])
                outcomes.append(dict(decision=f["decision"], via=via.get(decision, []),
                                     answer_ref=f"e{f['aid']}", feedback_ref=f"e{f['fid']}",
                                     text=public.get("text", ""), actions=public.get("actions", [])))
            result.append(dict(decision=f"e{row['id']}", phase=row["kind"], adopted=bool(row["adopted"]),
                               status=trace.get("status"), trigger_feedback=trace.get("feedback_ref"),
                               alignment=alignment, outcomes=outcomes))
        return result

    def open(self, ref, neighbors=False, *, with_times=False, memory_target=None, public_only=False):
        if (memory_target or public_only) and not self.visible_ref(ref, memory_target=memory_target,
                                                                  public_only=public_only):
            return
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
                allowed = " AND e.role IN ('system','user','assistant','tool','source')" if public_only else ""
                row = self.db.execute(f"SELECT d.ref FROM events e JOIN docs d ON d.event=e.id "
                                      f"WHERE e.request=? AND e.id {op} ?{allowed} "
                                      f"ORDER BY e.id {order},d.lo {order} LIMIT 1", (record["request"], event)).fetchone()
                if row:
                    yield self.resolve(row[0], with_times=with_times)

    def open_case(self, ref, *, before_event=None, with_times=False, public_only=False):
        """Open recorded answer endings and their observed feedback in the anchor's case."""
        event = EVENT.fullmatch(ref)
        if event is None:
            raise InvalidAction("open_case requires an archived event")
        if public_only and not self.visible_ref(ref, public_only=True):
            return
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
        import numpy as np
        vectors = np.asarray(self.embed(texts), dtype=np.float32)
        if vectors.ndim != 2 or len(vectors) != len(texts):
            raise ValueError("Embedding endpoint returned an invalid batch")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if np.any(norms == 0) or not np.all(np.isfinite(norms)):
            raise ValueError("Embedding endpoint returned a zero or non-finite vector")
        return vectors / norms

    @staticmethod
    def _search_scope(target, exclude_events, primary_evidence, memory_target, public_only):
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
        if target == "memory" and (memory_target is not None or public_only):
            memory_target = memory_target or "task"
            if memory_target not in MEMORY_TARGETS:
                raise InvalidAction("Unknown memory view")
            guard = " AND " + PUBLIC_TASK_SOURCES if public_only and memory_target == "task" else ""
            omit += (" AND d.ref IN (SELECT 'm'||m.id||'@'||m.version FROM memories m "
                     "WHERE m.active=1 AND m.target=?" + guard + ")")
            excluded += (memory_target,)
        if target == "source" and public_only:
            omit += " AND d.event IN (SELECT id FROM events WHERE role IN ('system','user','assistant','tool','source'))"
        elif target == "source" and primary_evidence:
            # The serialized delivery envelope repeats already indexed inputs. An aborted
            # manager generation is only an audit record. Both remain accessible via open.
            omit += (" AND d.event NOT IN (SELECT id FROM events WHERE "
                     "(role='runtime' AND kind='delivered_context') OR (role='manager' "
                     "AND kind IN ('prepare','refine') AND CASE WHEN json_valid(body) "
                     "THEN json_extract(body,'$.status')='noop' ELSE 1 END))")
        return omit, excluded

    def has_candidates(self, target, *, exclude_events=(), primary_evidence=False, memory_target=None, public_only=False):
        omit, excluded = self._search_scope(target, exclude_events, primary_evidence, memory_target, public_only)
        return self.db.execute("SELECT 1 FROM docs d WHERE target=?" + omit + " LIMIT 1",
                               (target, *excluded)).fetchone() is not None

    def index_vectors(self, target, *, exclude_events=(), primary_evidence=False, memory_target=None, public_only=False):
        omit, excluded = self._search_scope(target, exclude_events, primary_evidence, memory_target, public_only)
        while True:
            rows = self.db.execute("SELECT ref,text FROM docs d WHERE target=? AND vector IS NULL"
                                   + omit + " ORDER BY ref LIMIT 32", (target, *excluded)).fetchall()
            if not rows:
                break
            vectors = self._vectors([r["text"] for r in rows])
            self.db.executemany("UPDATE docs SET vector=? WHERE ref=?",
                                [(vec.tobytes(), row["ref"]) for vec, row in zip(vectors, rows)])

    def _ranked_hits(self, query, target, *, exclude_events, primary_evidence, memory_target, public_only,
                     archive=False, channel=None, scope_keys=None, allowed_versions=None, pool_size=20):
        if target not in ("source", "memory") or not isinstance(query, str) or not query.strip():
            raise InvalidAction("search requires a query and a source or memory target")
        exclude_events = tuple(exclude_events)
        omit, excluded = self._search_scope(target, exclude_events, primary_evidence, memory_target, public_only)
        if allowed_versions is not None:
            omit += " AND d.ref IN (SELECT value FROM json_each(?))"
            excluded += (compact(sorted(allowed_versions)),)
        if public_only and self.db.execute("SELECT 1 FROM revoked_evidence LIMIT 1").fetchone():
            if target == "memory":
                omit += " AND d.ref NOT IN (SELECT ref FROM review_pending)"
            else:
                omit += " AND NOT EXISTS (SELECT 1 FROM revoked_evidence r WHERE r.event=d.event AND r.lo<d.hi AND r.hi>d.lo)"
        if channel in ("reference", "interaction"):
            op = "IN" if channel == "reference" else "NOT IN"
            omit += f" AND d.event {op} (SELECT id FROM events WHERE kind='corpus')"
        if channel == "interaction":
            omit += """ AND d.event NOT IN (SELECT e.id FROM events e JOIN request_scope s
                         ON s.request=e.request JOIN json_each(s.keys) p
                         WHERE NOT EXISTS (SELECT 1 FROM json_each(?) k
                         WHERE k.key=p.key AND k.value=p.value))"""
            excluded += (compact(scope_keys or {}),)
        if archive:
            # The answer is a historical action shown with its correction, not a retrieval key.
            omit += " AND d.event NOT IN (SELECT answer FROM feedback_cases)"
        args = (target, *excluded)
        if not self.db.execute("SELECT 1 FROM docs d WHERE target=?" + omit + " LIMIT 1", args).fetchone():
            return []
        words = dict.fromkeys(WORDS.findall(query.casefold()))
        sparse = []
        if words:
            expr = " OR ".join('"' + word + '"' for word in words)
            table = (channel if channel in ("reference", "interaction") else target) + "_fts"
            join = " JOIN docs d ON d.ref=f.ref" if omit else ""
            sparse = [row[0] for row in self.db.execute(
                f"SELECT f.ref FROM {table} f{join} WHERE {table} MATCH ?{omit} ORDER BY f.rank,f.ref LIMIT ?",
                (expr, *excluded, pool_size))]
        self.index_vectors(target, exclude_events=exclude_events, primary_evidence=primary_evidence,
                           memory_target=memory_target, public_only=public_only)
        import numpy as np
        query_vector = self._vectors([query])[0]
        dense = []
        cursor = self.db.execute("SELECT ref,vector FROM docs d WHERE target=?" + omit, args)
        while rows := cursor.fetchmany(256):
            vectors = np.stack([np.frombuffer(row["vector"], dtype=np.float32) for row in rows])
            scores = vectors @ query_vector
            dense.extend((float(score), row["ref"]) for score, row in zip(scores, rows))
            dense.sort(key=lambda v: (-v[0], v[1]))
            del dense[pool_size:]
        fusion = defaultdict(float)
        for weight, ranking in ((getattr(self, "sparse_weight", 1.0), sparse), (1., [ref for _, ref in dense])):
            for rank, ref in enumerate(ranking, 1):
                fusion[ref] += weight / (60 + rank)
        return sorted(fusion.items(), key=lambda pair: (-pair[1], pair[0]))

    def search(self, query, target, *, exclude_events=(), primary_evidence=False, memory_target=None,
               public_only=False, with_scores=False, allowed_versions=None, groups=None):
        # When sharing one search across policy purposes, diversify before either
        # ranking can crowd a rarer purpose out of the candidate pool.
        ranked = self._ranked_hits(query, target, exclude_events=exclude_events,
                                   primary_evidence=primary_evidence, memory_target=memory_target,
                                   public_only=public_only, allowed_versions=allowed_versions,
                                   pool_size=max(20, len(groups)) if groups else 20)
        if groups:
            buckets = defaultdict(list)
            for hit in ranked:
                buckets[groups[hit[0]]].append(hit)
            ranked = [hit for row in zip_longest(*buckets.values()) for hit in row if hit]
        hits = []
        for ref, score in ranked[:10]:
            text = self.db.execute("SELECT text FROM docs WHERE ref=?", (ref,)).fetchone()[0]
            hit = {"ref": ref, "preview": self.counter.clip(text, 96)}
            if with_scores:
                hit["score"] = score
            if target == "source":
                record = self.resolve(ref)
                hit.update(role=record["role"], kind=record["kind"])
            hits.append(hit)
        return hits

    def search_references(self, query, *, exclude_events=()):
        hits = self._ranked_hits(query, "source", exclude_events=exclude_events, primary_evidence=True,
                                 memory_target=None, public_only=True, channel="reference")
        return [dict(kind="source", ref=ref, score=score) for ref, score in hits[:10]]

    def search_archive(self, query, *, exclude_events=(), interactions_only=False, scope_keys=None):
        """Rank public source spans and group hits by the precise answer/feedback pair."""
        excluded = {event if isinstance(event, int) else int(EVENT.fullmatch(event)[1])
                    for event in exclude_events}
        ranked = self._ranked_hits(query, "source", exclude_events=excluded, primary_evidence=True,
                                   memory_target=None, public_only=True, archive=True,
                                   channel="interaction" if interactions_only else None, scope_keys=scope_keys)
        best = {}
        for ref, score in ranked:
            number = int(EVENT.fullmatch(ref)[1])
            # A feedback event can also be input to the next turn. Its own outcome
            # has priority. A shared initial prompt can lead to several distinct cases.
            case = self.feedback_case(ref)
            if case:
                feedback_ids = [number]
            else:
                feedback_ids = [r[0] for r in self.db.execute("""
                    SELECT c.feedback FROM answer_inputs i JOIN feedback_cases c ON c.answer=i.answer
                    WHERE i.input=? ORDER BY c.feedback DESC
                """, (number,))]
            if not feedback_ids:
                best[ref] = dict(kind="source", ref=ref, score=score)
            for feedback_id in feedback_ids:
                if feedback_id in best:
                    continue
                related = case or self.feedback_case(f"e{feedback_id}")
                if not self.case_visible(related):
                    continue
                if any(int(r[1:]) in excluded for r in
                       [*related["input_refs"], related["answer_ref"], related["feedback_ref"]]):
                    continue
                best[feedback_id] = dict(related, match_ref=ref, score=score)
            if len(best) >= 10:
                break
        return list(best.values())[:10]

    def _measure(self):
        """Token cost of the active bank under the same serialization used for capacity."""
        records = [{"ref": f"m{row['id']}@{row['version']}", "condition": row["condition"],
                    **_avoid(row),
                    **({"target": row["target"]} if row["target"] != "task" else {}),
                    "content": row["content"], "sources": json.loads(row["sources"]),
                    **({"binding": json.loads(row["binding"])} if row["binding"] else {})}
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

    def patch(self, upserts, retire_ids, known, capacity, *, expand_sources=False, preserve_unchanged_sources=False,
              writable_targets=None, scoped=False):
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
            fields = {"condition", "content", "sources"}
            allowed = [fields, fields | {"ref"}]
            if scoped == "compact":
                allowed += [form | extra for form in allowed
                            for extra in ({"avoid"}, {"avoid", "avoid_sources"})]
            if preserve_unchanged_sources:
                allowed.append({"ref", "withdraw", "sources"})
            prepared = []
            for proposed in upserts:
                extra = {"target", "binding"} if scoped else {"target"}
                if not isinstance(proposed, dict) or set(proposed) - extra not in allowed:
                    raise InvalidAction("Invalid upsert fields")
                item = dict(proposed)
                old_target = None
                if "ref" in item:
                    known(item["ref"])
                    if not isinstance(item["ref"], str) or not MEMORY.fullmatch(item["ref"]):
                        raise InvalidAction("Revision requires a versioned memory")
                    previous = self.resolve(item["ref"])
                    old_target = previous.get("target", "task")
                    if previous.get("binding") != item.get("binding"):
                        raise InvalidAction("A revision must preserve the bound rule identity")
                target = item.get("target", old_target or "task")
                if scoped == "compact":
                    binding = item.get("binding")
                    if (not isinstance(binding, dict) or set(binding) - {"purpose"} != {"scope", "keys"}
                            or binding["scope"] not in ("case", "logical")
                            or not isinstance(binding["keys"], dict)
                            or (binding["scope"] == "case") != bool(binding["keys"].get("task_object"))):
                        raise InvalidAction("Invalid compact identity")
                    if "purpose" in binding and (target != "memory_policy" or binding["scope"] != "logical"
                                                 or binding["purpose"] not in WRITE_POLICIES):
                        raise InvalidAction("Invalid writing policy purpose")
                    if "avoid" in item and (binding["scope"] != "logical" or
                                            not isinstance(item["avoid"], str) or not item["avoid"].strip()):
                        raise InvalidAction("A negative trigger needs a logical rule and a nonempty condition")
                    if "avoid_sources" in item:
                        evidence = item["avoid_sources"]
                        if not isinstance(evidence, list) or not evidence:
                            raise InvalidAction("An exclusion needs original evidence")
                        for source in evidence:
                            if not isinstance(source, str) or not EVENT.fullmatch(source):
                                raise InvalidAction("An exclusion needs an original event or span")
                            known(source)
                            if self.resolve(source)["role"] not in PUBLIC_ROLES:
                                raise InvalidAction("An exclusion needs public evidence")
                        item["avoid_sources"] = list(dict.fromkeys(evidence))
                elif scoped:
                    from .scoped_update import validate_binding
                    validate_binding(item.get("binding"))
                if target not in MEMORY_TARGETS or (old_target is not None and old_target != target):
                    raise InvalidAction("Memory target is unknown or differs from the previous version")
                if writable_targets is not None and target not in writable_targets:
                    raise InvalidAction("This memory target is frozen in the current arm")
                if expand_sources:
                    sources = self.source_refs(item["sources"], known)
                    if writable_targets is not None and target == "task":
                        # An isolated policy can never re-enter a task record via a cited archive or summary.
                        if not all(self.visible_ref(r, memory_target="task", public_only=True)
                                   for r in [*item["sources"], *sources]):
                            raise InvalidAction("Task memory requires public task evidence")
                    item["sources"] = sources
                prepared.append((target, item))
            for target, item in prepared:
                if "withdraw" in item:
                    ref = item["ref"]
                    known(ref)
                    if not isinstance(ref, str) or not MEMORY.fullmatch(ref):
                        raise InvalidAction("Source withdrawal requires a versioned memory")
                    old = self.resolve(ref)
                    item = dict(item, condition=old["condition"], content=old["content"],
                                avoid=old.get("avoid"), avoid_sources=old.get("avoid_sources", []))
                for key in ("condition", "content"):
                    if not isinstance(item[key], str) or not item[key].strip():
                        raise InvalidAction(f"Empty {key}")
                sources = item["sources"]
                exclusions = item.get("avoid_sources", [])
                if not isinstance(sources, list) or not sources:
                    raise InvalidAction("A memory requires source citations")
                for source in sources:
                    if not expand_sources:
                        known(source)
                    if not EVENT.fullmatch(source):
                        raise InvalidAction("Memory citations must point to original events or spans")
                    self.resolve(source)
                    if scoped and self.withdrawn(source):
                        raise InvalidAction("Revoked evidence cannot support a rule")
                if "ref" in item:
                    ref = item["ref"]
                    known(ref)
                    # _retire removes the review flag. Never inherit revoked evidence
                    # from a previous version that was already pending review.
                    pending = self.db.execute("SELECT 1 FROM review_pending WHERE ref=?", (ref,)).fetchone()
                    mid, version = self._retire(ref)
                    retired.add(ref)
                    version += 1
                    if preserve_unchanged_sources:
                        old = self.resolve(ref)
                        unchanged = all(item.get(k) == old.get(k) for k in ("condition", "content", "avoid"))
                        if unchanged and not pending:
                            sources = list(dict.fromkeys(old["sources"] + sources))
                            exclusions = list(dict.fromkeys(old.get("avoid_sources", []) + exclusions))
                        if "withdraw" in item:
                            withdrawal = item["withdraw"]
                            if not unchanged or not isinstance(withdrawal, dict) or set(withdrawal) != {"refs", "reason"}:
                                raise RecoverableAction("Source withdrawal requires an unchanged claim, refs and reason")
                            removed = withdrawal["refs"]
                            if (not isinstance(removed, list) or not removed or
                                    any(r not in old["sources"] and r not in exclusions for r in removed) or
                                    not isinstance(withdrawal["reason"], str) or not withdrawal["reason"].strip()):
                                raise RecoverableAction("Name the prior source citations being withdrawn and explain why")
                            sources = [r for r in sources if r not in removed]
                            exclusions = [r for r in exclusions if r not in removed]
                            if old.get("avoid_sources") and not exclusions:
                                raise RecoverableAction("Revise an unsupported exclusion or retire the method")
                            if not sources:
                                raise RecoverableAction("Keep a supporting source, supply a replacement, or retire the memory")
                else:
                    mid = self.db.execute("SELECT coalesce(max(id),0)+1 FROM memories").fetchone()[0]
                    version = 1
                if any(map(self.withdrawn, exclusions)):
                    raise RecoverableAction("A withdrawn source cannot support an exclusion")
                ref = f"m{mid}@{version}"
                self.db.execute("INSERT INTO memories(id,version,active,condition,content,sources,target,binding,avoid,avoid_sources) "
                                "VALUES (?,?,1,?,?,?,?,?,?,?)",
                                (mid, version, item["condition"], item["content"], compact(sources), target,
                                 compact(item["binding"]) if scoped else None, item.get("avoid"),
                                 compact(exclusions) if exclusions else None))
                self.db.execute("INSERT INTO memory_times VALUES (?,?,?)", (mid, version, time.time()))
                if target == "task":
                    self._index_task_feedback(ref, sources)
                # Negative triggers participate in selection, never in positive retrieval ranking.
                self._index(ref, "memory", item["condition"] + "\n" + item["content"])
                changed.append(ref)
            for ref in retire_ids:
                known(ref)
                if writable_targets is not None and self.resolve(ref).get("target", "task") not in writable_targets:
                    raise InvalidAction("This memory target is frozen in the current arm")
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
        self.db.execute("DELETE FROM review_pending WHERE ref=?", (ref,))
        self.db.execute("DELETE FROM memory_fts WHERE ref=?", (ref,))
        self.db.execute("DELETE FROM task_feedback_sources WHERE memory_ref=?", (ref,))
        self.db.execute("DELETE FROM docs WHERE ref=?", (ref,))
        return mid, version
