"""Durable session state (SQLite): dialogue history per session_id, actions and their statuses,
security events. Everything needed to continue a conversation survives a service restart.

Actions are claimed atomically (`UPDATE ... WHERE status='pending'`), so two confirm requests can never
execute the same action twice, even across processes; an action caught mid-execution by a crash is
marked "interrupted" on startup instead of being re-run.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY, repo TEXT NOT NULL, slug TEXT NOT NULL, provider TEXT, model TEXT, fault TEXT,
    created TEXT, updated TEXT, history TEXT NOT NULL DEFAULT '[]', turns TEXT NOT NULL DEFAULT '[]',
    notes TEXT NOT NULL DEFAULT '[]', client TEXT NOT NULL DEFAULT '');
CREATE TABLE IF NOT EXISTS messages (
    session_id TEXT NOT NULL, n INTEGER NOT NULL, role TEXT NOT NULL, text TEXT NOT NULL,
    steps TEXT NOT NULL DEFAULT '[]', citations TEXT NOT NULL DEFAULT '[]', created TEXT,
    PRIMARY KEY (session_id, n));
CREATE TABLE IF NOT EXISTS actions (
    session_id TEXT NOT NULL, id INTEGER NOT NULL, tool TEXT NOT NULL, args TEXT NOT NULL, preview TEXT,
    status TEXT NOT NULL, result TEXT NOT NULL DEFAULT '', created TEXT, decided TEXT, suspicious INTEGER DEFAULT 0,
    decided_by TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (session_id, id));
CREATE TABLE IF NOT EXISTS security_events (
    session_id TEXT NOT NULL, n INTEGER NOT NULL, time TEXT, kind TEXT, tool TEXT, detail TEXT, excerpt TEXT,
    PRIMARY KEY (session_id, n));
"""

# columns added after the first release: an existing database gets them on startup.
# Sessions from before clients existed keep client='' and are visible to nobody.
MIGRATIONS = {"sessions": {"client": "TEXT NOT NULL DEFAULT ''"},
              "actions": {"suspicious": "INTEGER DEFAULT 0", "decided_by": "TEXT NOT NULL DEFAULT ''"}}


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def block_to_dict(b):
    """One message content block -> JSON-able dict that can be sent to the model again."""
    if isinstance(b, dict):
        return b
    t = getattr(b, "type", None)
    if t == "text":
        return {"type": "text", "text": b.text}
    if t == "tool_use":
        return {"type": "tool_use", "id": b.id, "name": b.name, "input": b.input}
    if t == "thinking":
        d = {"type": "thinking", "thinking": getattr(b, "thinking", "")}
        if getattr(b, "signature", None):
            d["signature"] = b.signature
        return d
    if t == "redacted_thinking":
        return {"type": "redacted_thinking", "data": b.data}
    if hasattr(b, "model_dump"):
        return b.model_dump(exclude_none=True)
    return {k: v for k, v in vars(b).items() if not k.startswith("_")}


def history_to_json(messages: list) -> str:
    out = []
    for m in messages:
        c = m["content"]
        out.append({"role": m["role"], "content": c if isinstance(c, str) else [block_to_dict(b) for b in c]})
    return json.dumps(out, ensure_ascii=False, default=str)


class SessionStore:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._db = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None, timeout=30)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript(SCHEMA)
        for table, columns in MIGRATIONS.items():
            have = {r["name"] for r in self._db.execute(f"PRAGMA table_info({table})")}
            for name, decl in columns.items():
                if name not in have:
                    self._db.execute(f"ALTER TABLE {table} ADD COLUMN {name} {decl}")
        self._lock = threading.Lock()
        # an action that was being executed when the process died: never re-run it automatically
        self._db.execute("UPDATE actions SET status='interrupted', result='Сервис перезапустился во время "
                         "выполнения; результат неизвестен, действие не повторялось.', decided=? "
                         "WHERE status='running'", (_now(),))

    # ------------------------------------------------------------------ sessions
    def create(self, repo: str, slug: str, provider: str, model: str, fault: str = "", *, client: str) -> str:
        sid = uuid.uuid4().hex
        with self._lock:
            self._db.execute("INSERT INTO sessions (id, repo, slug, provider, model, fault, created, updated, client) "
                             "VALUES (?,?,?,?,?,?,?,?,?)",
                             (sid, repo, slug, provider, model, fault, _now(), _now(), client))
        return sid

    def get(self, sid: str, client: str) -> dict | None:
        """The session if it exists AND belongs to the client; otherwise None (the two look the same)."""
        row = self._db.execute("SELECT * FROM sessions WHERE id=? AND client=?", (sid, client)).fetchone()
        if row is None:
            return None
        d = dict(row)
        d["history"], d["turns"], d["notes"] = json.loads(d["history"]), json.loads(d["turns"]), json.loads(d["notes"])
        return d

    def list(self, client: str) -> list[dict]:
        rows = self._db.execute("SELECT id, repo, created, updated FROM sessions WHERE client=? "
                                "ORDER BY created DESC, rowid DESC", (client,)).fetchall()
        return [{"session_id": r["id"], "repo": r["repo"], "created": r["created"], "updated": r["updated"]} for r in rows]

    def save_turn(self, sid: str, history: list, turns: list, user_text: str, answer_text: str,
                  steps: list[dict], citations: list[dict], new_actions: list, new_events: list[dict]) -> None:
        """Persist one completed turn atomically."""
        with self._lock:
            cur = self._db.cursor()
            cur.execute("BEGIN")
            try:
                cur.execute("UPDATE sessions SET history=?, turns=?, updated=? WHERE id=?",
                            (history_to_json(history), json.dumps(turns, ensure_ascii=False), _now(), sid))
                n = cur.execute("SELECT COALESCE(MAX(n), 0) FROM messages WHERE session_id=?", (sid,)).fetchone()[0]
                cur.execute("INSERT INTO messages VALUES (?,?,?,?,?,?,?)", (sid, n + 1, "user", user_text, "[]", "[]", _now()))
                cur.execute("INSERT INTO messages VALUES (?,?,?,?,?,?,?)",
                            (sid, n + 2, "assistant", answer_text, json.dumps(steps, ensure_ascii=False),
                             json.dumps(citations, ensure_ascii=False), _now()))
                for a in new_actions:
                    cur.execute("INSERT OR IGNORE INTO actions (session_id, id, tool, args, preview, status, created, "
                                "suspicious) VALUES (?,?,?,?,?,?,?,?)",
                                (sid, a.id, a.tool, json.dumps(a.args, ensure_ascii=False), a.preview, "pending", _now(),
                                 int(getattr(a, "suspicious", False))))
                k = cur.execute("SELECT COALESCE(MAX(n), 0) FROM security_events WHERE session_id=?", (sid,)).fetchone()[0]
                for i, e in enumerate(new_events, 1):
                    cur.execute("INSERT INTO security_events VALUES (?,?,?,?,?,?,?)",
                                (sid, k + i, e.get("time"), e.get("kind"), e.get("tool"), e.get("detail"), e.get("excerpt")))
                cur.execute("COMMIT")
            except Exception:
                cur.execute("ROLLBACK")
                raise

    # ------------------------------------------------------------------ notes for the model
    def add_note(self, sid: str, note: str) -> None:
        with self._lock:
            notes = json.loads(self._db.execute("SELECT notes FROM sessions WHERE id=?", (sid,)).fetchone()[0])
            notes.append(note)
            self._db.execute("UPDATE sessions SET notes=? WHERE id=?", (json.dumps(notes, ensure_ascii=False), sid))

    def pop_notes(self, sid: str) -> list[str]:
        with self._lock:
            notes = json.loads(self._db.execute("SELECT notes FROM sessions WHERE id=?", (sid,)).fetchone()[0])
            self._db.execute("UPDATE sessions SET notes='[]' WHERE id=?", (sid,))
        return notes

    # ------------------------------------------------------------------ reads
    def messages(self, sid: str) -> list[dict]:
        rows = self._db.execute("SELECT * FROM messages WHERE session_id=? ORDER BY n", (sid,)).fetchall()
        return [{"n": r["n"], "role": r["role"], "text": r["text"], "steps": json.loads(r["steps"]),
                 "citations": json.loads(r["citations"]), "created": r["created"]} for r in rows]

    def actions(self, sid: str) -> list[dict]:
        rows = self._db.execute("SELECT * FROM actions WHERE session_id=? ORDER BY id", (sid,)).fetchall()
        return [self._action(r) for r in rows]

    def action(self, sid: str, aid: int) -> dict | None:
        r = self._db.execute("SELECT * FROM actions WHERE session_id=? AND id=?", (sid, aid)).fetchone()
        return self._action(r) if r else None

    @staticmethod
    def _action(r) -> dict:
        return {"id": r["id"], "tool": r["tool"], "args": json.loads(r["args"]), "preview": r["preview"],
                "status": r["status"], "result": r["result"], "created": r["created"], "decided": r["decided"],
                "suspicious": bool(r["suspicious"]), "decided_by": r["decided_by"]}

    def events(self, sid: str) -> list[dict]:
        rows = self._db.execute("SELECT * FROM security_events WHERE session_id=? ORDER BY n", (sid,)).fetchall()
        return [{k: r[k] for k in ("n", "time", "kind", "tool", "detail", "excerpt")} for r in rows]

    # ------------------------------------------------------------------ action state machine
    def claim(self, sid: str, aid: int, new_status: str, client: str = "") -> bool:
        """pending -> new_status, atomically. False if the action is not pending (already decided)."""
        with self._lock:
            cur = self._db.execute("UPDATE actions SET status=?, decided=?, decided_by=? "
                                   "WHERE session_id=? AND id=? AND status='pending'",
                                   (new_status, _now(), client, sid, aid))
            return cur.rowcount == 1

    def finish(self, sid: str, aid: int, status: str, result: str) -> None:
        with self._lock:
            self._db.execute("UPDATE actions SET status=?, result=?, decided=? WHERE session_id=? AND id=?",
                             (status, result, _now(), sid, aid))
