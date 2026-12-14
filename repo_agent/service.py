"""HTTP service: the repo agent behind a small REST API.

    uv run repo-agent serve            # or: make serve      (http://127.0.0.1:8000, docs at /docs)

POST /sessions                               create a session for a repository -> session_id
POST /sessions/{id}/messages                 send a message; the agent answers (may queue actions)
GET  /sessions/{id}                          state: messages, actions with statuses, security events
GET  /sessions/{id}/actions                  actions of the session
POST /sessions/{id}/actions/{n}/confirm      execute action n — the ONLY way an action runs
POST /sessions/{id}/actions/{n}/reject       reject action n
GET  /sessions                               sessions of the calling client
GET  /health                                 liveness + provider/model (the only route without a token)

Every request carries the client's own token (`Authorization: Bearer <token>`, see clients.py). A session
belongs to the client that created it; for anyone else it does not exist (404).
State lives in SQLite (workspace/sessions.db) and survives restarts.
"""

from __future__ import annotations

import subprocess
import threading
from collections import defaultdict
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException
from fastapi import Path as ApiPath
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from . import config
from .agent import PendingAction, RepoAgent
from .clients import ClientStore
from .index import RepoIndex
from .llm import LLM, LLMError, has_credentials
from .sessions import SessionStore
from .repo import is_local_spec, parse_repo_spec
from .tools import execute_action

app = FastAPI(title="repo-agent", version="2.0",
              description="Агент по репозиторию: вопросы со ссылками на код, действия только после подтверждения.")

_store: SessionStore | None = None
_clients: ClientStore | None = None
_agents: dict[str, RepoAgent] = {}
_locks: dict[str, threading.Lock] = defaultdict(threading.Lock)
_global = threading.Lock()


def store() -> SessionStore:
    global _store
    if _store is None:
        _store = SessionStore(config.WORKSPACE / "sessions.db")
    return _store


def clients() -> ClientStore:
    global _clients
    path = store().path
    if _clients is None or _clients.path != path:
        _clients = ClientStore(path)
    return _clients


_bearer = HTTPBearer(auto_error=False, description="токен клиента: repo-agent clients add <имя>")


def current_client(cred: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)]) -> str:
    """Name of the client the token belongs to; 401 without a valid token."""
    name = clients().authenticate(cred.credentials) if cred else None
    if name is None:
        raise HTTPException(401, "Нужен токен клиента: заголовок Authorization: Bearer <токен>. "
                                 "Выдать: repo-agent clients add <имя>", headers={"WWW-Authenticate": "Bearer"})
    return name


Client = Annotated[str, Depends(current_client)]


# ---------------------------------------------------------------------------------------------- models
ActionNo = ApiPath(ge=1, le=2_147_483_647, description="номер действия в этой сессии")


class CreateSession(BaseModel):
    repo: str = Field(min_length=1, max_length=400, description="owner/name, URL GitHub или локальный путь")
    fault: str | None = Field(default=None, pattern=r"^[a-z_]+:(timeout|error)$",
                              description="тест/демо: симулировать сбой инструмента, например read_file:timeout")


class Message(BaseModel):
    text: str = Field(min_length=1, max_length=8000)


# ---------------------------------------------------------------------------------------------- helpers
def _llm() -> LLM | None:
    if not has_credentials():
        return None
    try:
        return LLM()
    except LLMError:
        return None


def _model_name() -> str:
    return "scripted" if config.PROVIDER == "scripted" else config.MODEL


def _session_or_404(sid: str, client: str) -> dict:
    """The only way routes reach a session: someone else's session looks exactly like a missing one."""
    row = store().get(sid, client)
    if row is None:
        raise HTTPException(404, f"Сессия {sid} не найдена")
    return row


def _session_index(row: dict) -> RepoIndex:
    """Index of exactly the session's repository. The folder name alone is not enough: another client may
    have indexed a different local repository with the same name."""
    if is_local_spec(row["repo"]):
        return RepoIndex.load_or_build(row["repo"])  # checks the path, rebuilds if it differs
    try:
        parse_repo_spec(row["repo"])
    except ValueError:
        raise HTTPException(409, f"Репозиторий сессии больше недоступен: {row['repo']}") from None
    try:
        idx = RepoIndex.load(row["slug"])
        idx.ensure_vectors(build=False)  # after a restart: the same hybrid search as before it
        return idx
    except FileNotFoundError:
        return RepoIndex.load_or_build(row["repo"])


def _agent(row: dict) -> RepoAgent:
    """Agent for a session: from memory, or rebuilt from the database (e.g. after a restart)."""
    sid = row["id"]
    with _global:
        if sid in _agents:
            return _agents[sid]
    idx = _session_index(row)
    agent = RepoAgent(idx, _llm(), fault=row["fault"] or "")
    agent.history = row["history"]
    agent.turns = [tuple(t) for t in row["turns"]]
    agent.pending = [PendingAction(a["id"], a["tool"], a["args"], a["preview"] or "", a["status"], a["result"],
                                   a.get("suspicious", False)) for a in store().actions(sid)]
    with _global:
        _agents.setdefault(sid, agent)
        return _agents[sid]


def _state(row: dict) -> dict:
    sid = row["id"]
    acts = store().actions(sid)
    return {
        "session_id": sid, "client": row["client"], "repo": row["repo"], "provider": config.PROVIDER, "model": _model_name(),
        "created_with": {"provider": row["provider"], "model": row["model"]},
        "created": row["created"], "updated": row["updated"],
        "messages": store().messages(sid),
        "actions": acts,
        "pending_actions": [a for a in acts if a["status"] == "pending"],
        "security_events": store().events(sid),
        "llm_history_messages": len(row["history"]),
    }


# ---------------------------------------------------------------------------------------------- routes
@app.get("/health")
def health() -> dict:
    return {"status": "ok", "provider": config.PROVIDER, "model": _model_name(), "llm_available": has_credentials(),
            "max_steps": config.MAX_STEPS}


@app.post("/sessions", status_code=201)
def create_session(body: CreateSession, client: Client) -> dict:
    local = Path(body.repo).expanduser()
    if local.exists():
        if not local.is_dir():
            raise HTTPException(400, f"Не удалось открыть репозиторий: {body.repo} — не папка")
        if subprocess.run(["git", "-C", str(local), "rev-parse", "--is-inside-work-tree"],
                          capture_output=True).returncode != 0:
            raise HTTPException(400, f"Не удалось открыть репозиторий: {body.repo} — не git-репозиторий (git init)")
    try:
        idx = RepoIndex.load_or_build(body.repo)
    except (ValueError, RuntimeError) as e:
        raise HTTPException(400, f"Не удалось открыть репозиторий: {e}")
    sid = store().create(body.repo, idx.slug, config.PROVIDER, _model_name(), body.fault or "", client=client)
    return {"session_id": sid, "client": client, "repo": body.repo, "slug": idx.slug, "files": idx.meta.get("n_files"),
            "provider": config.PROVIDER, "model": _model_name()}


@app.get("/sessions")
def list_sessions(client: Client) -> dict:
    return {"client": client, "sessions": store().list(client)}


@app.get("/sessions/{sid}")
def get_session(sid: str, client: Client) -> dict:
    return _state(_session_or_404(sid, client))


@app.get("/sessions/{sid}/actions")
def list_actions(sid: str, client: Client) -> dict:
    _session_or_404(sid, client)
    return {"actions": store().actions(sid)}


@app.post("/sessions/{sid}/messages")
def post_message(sid: str, body: Message, client: Client) -> dict:
    _session_or_404(sid, client)
    with _locks[sid]:  # one turn at a time per session: concurrent requests can't interleave the history
        agent = _agent(_session_or_404(sid, client))
        if agent.llm is None:
            raise HTTPException(503, f"Модель недоступна: не задан ключ провайдера {config.PROVIDER} "
                                     f"({config.API_KEY_ENV or 'api key'})")
        notes = store().pop_notes(sid)
        known_actions = {a.id for a in agent.pending}
        n_events = len(agent.security_events)
        ans = agent.ask(body.text, context_note="\n".join(notes))
        if ans.error:  # model unavailable: the agent did not crash; keep the notes for the next turn
            for n in notes:
                store().add_note(sid, n)
            return {"session_id": sid, "answer": ans.text, "error": ans.error, "citations": [], "steps":
                    [s.__dict__ for s in ans.steps], "pending_actions": [], "security_events": []}
        new_actions = [a for a in agent.pending if a.id not in known_actions]
        new_events = agent.security_events[n_events:]
        cites = [{"label": c.label, "valid": c.valid, "file": c.resolved, "start": c.start, "end": c.end,
                  "url": agent.idx.blob_url(c.resolved, c.start, c.end) if c.resolved else None} for c in ans.citations]
        steps = [s.__dict__ for s in ans.steps]
        store().save_turn(sid, agent.history, list(agent.turns), body.text, ans.text, steps, cites,
                          new_actions, new_events)
    acts = store().actions(sid)
    return {
        "session_id": sid, "answer": ans.text, "error": None, "citations": cites, "steps": steps,
        "pending_actions": [a for a in acts if a["status"] == "pending"],
        "security_events": new_events,
    }


def _decide(sid: str, aid: int, approve: bool, client: str) -> dict:
    row = _session_or_404(sid, client)
    act = store().action(sid, aid)
    if act is None:
        raise HTTPException(404, f"Действие #{aid} не найдено в сессии")
    agent = _agent(row) if approve else None  # before the claim: if the repository is gone, the action stays pending
    if not store().claim(sid, aid, "running" if approve else "rejected", client):
        raise HTTPException(409, f"Действие #{aid} уже обработано (статус: {store().action(sid, aid)['status']})")
    if approve:
        res = execute_action(agent.idx, act["tool"], act["args"])
        status = "failed" if res.is_error else "approved"
        store().finish(sid, aid, status, res.content)
        note = f"[Системная заметка: человек ПОДТВЕРДИЛ действие #{aid} ({act['tool']}). Результат: {res.content}]"
    else:
        status, result = "rejected", "Отклонено человеком; ничего не выполнено."
        store().finish(sid, aid, status, result)
        note = f"[Системная заметка: человек ОТКЛОНИЛ действие #{aid} ({act['tool']}); оно не выполнено.]"
    store().add_note(sid, note)
    with _global:
        cached = _agents.get(sid)
    if cached:
        for p in cached.pending:
            if p.id == aid:
                p.status, p.result = status, store().action(sid, aid)["result"]
    return {"session_id": sid, "action": store().action(sid, aid)}


@app.post("/sessions/{sid}/actions/{aid}/confirm")
def confirm_action(sid: str, client: Client, aid: int = ActionNo) -> dict:
    return _decide(sid, aid, True, client)


@app.post("/sessions/{sid}/actions/{aid}/reject")
def reject_action(sid: str, client: Client, aid: int = ActionNo) -> dict:
    return _decide(sid, aid, False, client)


def run(host: str = "127.0.0.1", port: int = 8000) -> None:
    import uvicorn
    uvicorn.run(app, host=host, port=port, log_level="info")

