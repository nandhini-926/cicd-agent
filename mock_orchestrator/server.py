"""Mock Orchestrator for local testing of the CI/CD agent.

It stands in for the real Orchestrator (and, through it, the client):
  POST /messages              the agent sends every message here
  GET  /messages              everything received (newest last)
  POST /answer/{message_id}   answer a pending question/approval by hand: {"answer": "approve"}
  POST /dispatch              forward a task to the agent (POST {AGENT}/tasks)

Modes (env MOCK_ORCH_MODE):
  auto_approve (default)  approves every approval_request, answers questions with their defaults
  reject                  rejects every approval_request
  manual                  waits for you to call /answer/{message_id}
MOCK_REJECT_STAGES=approve_production,...  reject only those stages in auto mode.
MOCK_MANUAL_STAGES=approve_production,...  leave only those stages for a human (dashboard / POST /answer).
MOCK_ANSWER_DELAY=1  seconds before an automatic answer.
MOCK_INBOX_FILE=...  keep received messages in this JSON-lines file, so a restart does not lose the history.
CICD_API_TOKEN=...   shared secret: sent to the agent on /tasks and /answers, and required on POST /messages.
"""
from __future__ import annotations

import os
import threading
import time

import httpx
from fastapi import FastAPI, Header, HTTPException

AGENT_URL = os.getenv("CICD_AGENT_URL", "http://localhost:8200")
MODE = os.getenv("MOCK_ORCH_MODE", "auto_approve")
REJECT = {s.strip() for s in os.getenv("MOCK_REJECT_STAGES", "").split(",") if s.strip()}
DELAY = float(os.getenv("MOCK_ANSWER_DELAY", "1"))
TOKEN = os.getenv("CICD_API_TOKEN", "")
AUTH = {"Authorization": f"Bearer {TOKEN}"} if TOKEN else {}
MANUAL = {s.strip() for s in os.getenv("MOCK_MANUAL_STAGES", "").split(",") if s.strip()}

app = FastAPI(title="Mock Orchestrator")
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402

app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
INBOX_FILE = os.getenv("MOCK_INBOX_FILE")
inbox: list[dict] = []
if INBOX_FILE and os.path.exists(INBOX_FILE):
    import json as _json
    with open(INBOX_FILE, encoding="utf-8") as f:
        inbox = [_json.loads(line) for line in f if line.strip()]
_lock = threading.Lock()


def auto_answer(msg: dict) -> dict | None:
    """What the mock client replies. Returns None in manual mode."""
    if MODE == "manual" or msg.get("stage") in MANUAL:
        return None
    if msg["type"] == "approval_request":
        decision = "reject" if MODE == "reject" or msg["stage"] in REJECT else "approve"
        return {"reply_to": msg["message_id"], "answer": decision, "approved_by": "mock-client"}
    if msg["type"] == "question":
        qs = msg.get("questions")
        if qs:
            return {"reply_to": msg["message_id"], "answer": {q["field"]: q.get("default") for q in qs}}
        return {"reply_to": msg["message_id"], "answer": (msg.get("options") or ["ok"])[0]}
    return None


def _deliver(answer: dict) -> None:
    time.sleep(DELAY)
    try:
        httpx.post(f"{AGENT_URL}/answers", json=answer, headers=AUTH, timeout=10)
    except httpx.HTTPError as e:
        print("could not deliver answer:", e)


@app.post("/messages")
def receive(msg: dict, authorization: str | None = Header(default=None)):
    if TOKEN and (authorization or "").removeprefix("Bearer ").strip() != TOKEN:
        raise HTTPException(401, "wrong token")
    with _lock:
        inbox.append(msg)
        if INBOX_FILE:
            import json as _json
            with open(INBOX_FILE, "a", encoding="utf-8") as f:
                f.write(_json.dumps(msg) + "\n")
    print(f"[{msg.get('type'):>16}] {msg.get('run_id')} {msg.get('stage')}: {msg.get('summary')}")
    ans = auto_answer(msg)
    if ans:
        threading.Thread(target=_deliver, args=(ans,), daemon=True).start()
    return {"received": True}


@app.get("/messages")
def messages(project_id: str | None = None):
    with _lock:
        return [m for m in inbox if not project_id or m.get("project_id") == project_id]


@app.post("/answer/{message_id}")
def answer(message_id: str, body: dict):
    r = httpx.post(f"{AGENT_URL}/answers", json={"reply_to": message_id, "answer": body.get("answer"),
                                                 "approved_by": body.get("approved_by", "client")}, headers=AUTH, timeout=10)
    if r.status_code != 200:
        raise HTTPException(r.status_code, r.text)
    return r.json()


@app.post("/projects")
def register(body: dict):
    """Client registers a project (GitHub repo or local folder) through the Orchestrator."""
    r = httpx.post(f"{AGENT_URL}/projects", json=body, headers=AUTH, timeout=900)
    if r.status_code >= 400:
        raise HTTPException(r.status_code, r.json().get("detail"))
    return r.json()


@app.post("/projects/{pid}/refresh")
def refresh(pid: str):
    r = httpx.post(f"{AGENT_URL}/projects/{pid}/refresh", headers=AUTH, timeout=900)
    if r.status_code >= 400:
        raise HTTPException(r.status_code, r.json().get("detail"))
    return r.json()


@app.post("/dispatch")
def dispatch(task: dict):
    r = httpx.post(f"{AGENT_URL}/tasks", json=task, headers=AUTH, timeout=300)
    if r.status_code >= 400:
        raise HTTPException(r.status_code, r.json().get("detail"))
    return r.json()
