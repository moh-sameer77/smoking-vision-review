"""Transactional aggregation and a metadata-only review queue."""
from contextlib import contextmanager
import json
import sqlite3
import time
import uuid

THRESHOLD = 0.85
CLEAR_THRESHOLD = 0.25
REQUIRED = 3
MAX_GAP = 4.0
MIN_SPACING = 0.2
COOLDOWN = 30.0
RETENTION = 24 * 3600
MAX_RETRY_ROWS = 8000
MAX_REVIEW_ROWS = 2500
MAX_INACTIVE_STREAMS = 1000


class ReviewQueue:
    def __init__(self, path):
        self.path = str(path)
        with self.db() as c:
            c.execute("PRAGMA journal_mode=WAL")
            c.executescript("""
                CREATE TABLE IF NOT EXISTS frames (
                    stream TEXT NOT NULL, sample TEXT NOT NULL, at REAL NOT NULL,
                    result TEXT NOT NULL, PRIMARY KEY(stream, sample)
                );
                CREATE TABLE IF NOT EXISTS state (
                    stream TEXT PRIMARY KEY, last REAL NOT NULL,
                    streak INTEGER NOT NULL, alert REAL
                );
                CREATE TABLE IF NOT EXISTS reviews (
                    id TEXT PRIMARY KEY, stream TEXT NOT NULL, at REAL NOT NULL,
                    score REAL NOT NULL, model TEXT NOT NULL, state TEXT NOT NULL,
                    reviewed_at REAL
                );
                CREATE INDEX IF NOT EXISTS reviews_at ON reviews(at);
            """)

    @contextmanager
    def db(self):
        conn = sqlite3.connect(self.path, timeout=3)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _expire(self, c, now):
        for table, timestamp in [("frames", "at"), ("reviews", "at"), ("state", "last")]:
            c.execute(f"DELETE FROM {table} WHERE {timestamp} < ?", (now - RETENTION,))

    def cached(self, stream, sample):
        with self.db() as c:
            row = c.execute("""SELECT result FROM frames
                            WHERE stream=? AND sample=? AND at>=?""",
                            (stream, sample, time.time() - RETENTION)).fetchone()
            return json.loads(row["result"]) if row else None

    def record(self, stream, sample, score, model, now=None):
        if not 0 <= score <= 1:
            raise ValueError("Score outside [0, 1]")
        now = time.time() if now is None else now
        with self.db() as c:
            c.execute("BEGIN IMMEDIATE")
            self._expire(c, now)
            row = c.execute("SELECT result FROM frames WHERE stream=? AND sample=?",
                            (stream, sample)).fetchone()
            if row:
                return json.loads(row["result"])
            state = c.execute("SELECT * FROM state WHERE stream=?", (stream,)).fetchone()
            summary = "candidate" if score >= THRESHOLD else "clear" if score <= CLEAR_THRESHOLD else "uncertain"
            review_id = None
            if state and now - state["last"] < MIN_SPACING:
                summary = "skipped_interval"
            else:
                last_alert = state["alert"] if state else None
                streak = (state["streak"] if state and now - state["last"] <= MAX_GAP else 0)
                streak = streak + 1 if summary == "candidate" else 0
                if streak == REQUIRED and (last_alert is None or now - last_alert >= COOLDOWN):
                    review_id = str(uuid.uuid4())
                    c.execute("INSERT INTO reviews VALUES(?, ?, ?, ?, ?, 'pending', NULL)",
                              (review_id, stream, now, score, model))
                    last_alert = now
                c.execute("""INSERT INTO state VALUES(?, ?, ?, ?)
                             ON CONFLICT(stream) DO UPDATE SET
                             last=excluded.last, streak=excluded.streak, alert=excluded.alert""",
                          (stream, now, streak, last_alert))
            body = {"status": summary, "smoking_score": round(score, 6),
                    "checkpoint_sha256": model, "review_id": review_id}
            c.execute("INSERT INTO frames VALUES(?,?,?,?)", (stream, sample, now, json.dumps(body)))
            for table, key, cap in [("frames", "at", MAX_RETRY_ROWS), ("reviews", "at", MAX_REVIEW_ROWS),
                                    ("state", "last", MAX_INACTIVE_STREAMS)]:
                c.execute(f"""DELETE FROM {table} WHERE rowid IN
                             (SELECT rowid FROM {table} ORDER BY {key} DESC, rowid DESC
                              LIMIT -1 OFFSET ?)""", (cap,))
            return body

    def list(self, limit, now=None):
        with self.db() as c:
            self._expire(c, time.time() if now is None else now)
            rows = c.execute(
                "SELECT * FROM reviews ORDER BY at DESC, id DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(row) for row in rows]

    def decide(self, review_id, state, now=None):
        if state not in {"confirmed", "dismissed"}:
            raise ValueError("Invalid review state")
        now = time.time() if now is None else now
        with self.db() as c:
            self._expire(c, now)
            row = c.execute("SELECT * FROM reviews WHERE id=?", (review_id,)).fetchone()
            if not row:
                return "missing"
            if row["state"] != "pending":
                return "already_reviewed"
            cursor = c.execute("""UPDATE reviews SET state=?, reviewed_at=?
                                  WHERE id=? AND state='pending'""", (state, now, review_id))
            return "updated" if cursor.rowcount == 1 else "already_reviewed"
