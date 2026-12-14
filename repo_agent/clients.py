"""API clients: who is calling the service.

Every client has its own token. Only the SHA-256 of a token is stored (tokens are 256-bit random, so a
plain hash is enough); the token itself is shown once, when it is issued. Sessions belong to the client
that created them, see service.py. The table lives next to the sessions and is read on every request, so
adding or revoking a client takes effect without restarting the service.
"""

from __future__ import annotations

import hashlib
import re
import secrets
import sqlite3
import threading
import time
from pathlib import Path

NAME_RE = re.compile(r"[a-z0-9][a-z0-9_-]{0,39}")
SCHEMA = """
CREATE TABLE IF NOT EXISTS clients (
    name TEXT PRIMARY KEY, token_hash TEXT UNIQUE, created TEXT NOT NULL, revoked TEXT);
"""


class ClientError(ValueError):
    pass


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


class ClientStore:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._db = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None, timeout=30)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript(SCHEMA)
        self._lock = threading.Lock()

    def add(self, name: str) -> str:
        """Create a client and return its token (the only time it is visible)."""
        if not NAME_RE.fullmatch(name):
            raise ClientError(f"Недопустимое имя клиента {name!r}: строчные латинские буквы, цифры, «-», «_», до 40 знаков")
        token = secrets.token_urlsafe(32)
        with self._lock:
            try:
                self._db.execute("INSERT INTO clients (name, token_hash, created) VALUES (?,?,?)",
                                 (name, _hash(token), _now()))
            except sqlite3.IntegrityError:
                raise ClientError(f"Клиент {name} уже есть. Новый токен: repo-agent clients rotate {name}") from None
        return token

    def rotate(self, name: str) -> str:
        """Issue a new token for an existing client; the old one stops working, the sessions stay."""
        token = secrets.token_urlsafe(32)
        with self._lock:
            cur = self._db.execute("UPDATE clients SET token_hash=?, revoked=NULL WHERE name=?", (_hash(token), name))
        if not cur.rowcount:
            raise ClientError(f"Клиента {name} нет")
        return token

    def revoke(self, name: str) -> None:
        with self._lock:
            cur = self._db.execute("UPDATE clients SET token_hash=NULL, revoked=? WHERE name=?", (_now(), name))
        if not cur.rowcount:
            raise ClientError(f"Клиента {name} нет")

    def authenticate(self, token: str) -> str | None:
        """Client name for a token, or None."""
        with self._lock:
            row = self._db.execute("SELECT name FROM clients WHERE token_hash=?", (_hash(token),)).fetchone()
        return row["name"] if row else None

    def list(self) -> list[dict]:
        with self._lock:
            return [dict(r) for r in self._db.execute("SELECT name, created, revoked FROM clients ORDER BY name")]
