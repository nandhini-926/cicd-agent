"""Messages between the CI/CD agent and the Orchestrator (section 2 and 11 of the prompt).

The agent talks ONLY to the Orchestrator. `question` and `approval_request` messages
block until the Orchestrator posts an answer back (POST /answers on the agent API) or the
timeout passes. A timeout is never treated as approval.

Delivery is reliable: each send is retried with backoff, and a message the Orchestrator
did not accept is kept in a persistent outbox (SQLite) and re-sent later, in order. A
send never crashes the run. Every message carries the run_id (and the Orchestrator's
task_id, if it sent one) so the Orchestrator can match it to the right task.
"""
from __future__ import annotations

import json
import logging
import sqlite3
import threading
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field

from .secrets import redact_obj

log = logging.getLogger("cicd.messages")

MessageType = Literal["notification", "question", "approval_request", "result", "error"]


class Message(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="allow")

    message_id: str = Field(default_factory=lambda: f"msg_{uuid.uuid4().hex[:10]}")
    project_id: str
    version: str
    from_: str = Field("cicd", alias="from")
    to: str = "orchestrator"
    type: MessageType
    status: str
    stage: str
    summary: str
    artifacts: list[str] = []
    run_id: str | None = None                       # the agent's run (one task execution)
    task_id: str | None = None                      # echoed from the Orchestrator's task, if given
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def wire(self) -> dict[str, Any]:
        return redact_obj(self.model_dump(by_alias=True))


class Answer(BaseModel):
    reply_to: str
    answer: Any                                     # "approve" / "reject" / chosen option / free text
    approved_by: str | None = None


class _Pending:
    def __init__(self) -> None:
        self.event = threading.Event()
        self.answer: Answer | None = None


class AnswerBox:
    """Holds pending questions/approvals until the Orchestrator answers."""

    def __init__(self) -> None:
        self._pending: dict[str, _Pending] = {}
        self._lock = threading.Lock()

    def open(self, message_id: str) -> None:
        with self._lock:
            self._pending[message_id] = _Pending()

    def deliver(self, answer: Answer) -> bool:
        with self._lock:
            p = self._pending.get(answer.reply_to)
        if not p:
            return False
        p.answer = answer
        p.event.set()
        return True

    def wait(self, message_id: str, timeout_s: float) -> Answer | None:
        with self._lock:
            p = self._pending[message_id]
        p.event.wait(timeout_s)
        with self._lock:
            self._pending.pop(message_id, None)
        return p.answer

    def pending_ids(self) -> list[str]:
        with self._lock:
            return list(self._pending)


answer_box = AnswerBox()


class Outbox:
    """Messages the Orchestrator has not accepted yet. Survives agent restarts."""

    def __init__(self, path) -> None:
        self.path = str(path)
        self._lock = threading.Lock()
        with self._conn() as c:
            c.execute("CREATE TABLE IF NOT EXISTS outbox (id INTEGER PRIMARY KEY AUTOINCREMENT, message_id TEXT,"
                      " body TEXT NOT NULL, attempts INTEGER DEFAULT 0, last_error TEXT, created_at REAL)")

    def _conn(self):
        c = sqlite3.connect(self.path, timeout=10)
        c.isolation_level = None
        return c

    def add(self, data: dict, error: str = "") -> None:
        with self._lock, self._conn() as c:
            c.execute("INSERT INTO outbox (message_id, body, attempts, last_error, created_at) VALUES (?,?,?,?,?)",
                      (data.get("message_id"), json.dumps(data), 1, error[:300], time.time()))

    def pending(self) -> list[tuple[int, dict]]:
        with self._lock, self._conn() as c:
            return [(i, json.loads(b)) for i, b in c.execute("SELECT id, body FROM outbox ORDER BY id")]

    def done(self, row_id: int) -> None:
        with self._lock, self._conn() as c:
            c.execute("DELETE FROM outbox WHERE id=?", (row_id,))

    def failed(self, row_id: int, error: str) -> None:
        with self._lock, self._conn() as c:
            c.execute("UPDATE outbox SET attempts=attempts+1, last_error=? WHERE id=?", (error[:300], row_id))

    def count(self) -> int:
        with self._lock, self._conn() as c:
            return c.execute("SELECT COUNT(*) FROM outbox").fetchone()[0]


class OrchestratorClient:
    """send_message tool. `transport` can be swapped for tests (in-process orchestrator).

    retry_delays: seconds to wait between attempts before a message goes to the outbox.
    token: sent as `Authorization: Bearer <token>` to the Orchestrator.
    """

    def __init__(self, base_url: str, transport: Callable[[dict], None] | None = None,
                 box: AnswerBox = answer_box, token: str | None = None, outbox: Outbox | None = None,
                 retry_delays: tuple[float, ...] = (1, 2, 4, 8)) -> None:
        self.base_url = base_url.rstrip("/")
        self._transport = transport
        self.box = box
        self.token = token
        self.outbox = outbox
        self.retry_delays = retry_delays
        self.sent: list[dict] = []
        self._flush_lock = threading.Lock()

    def _deliver(self, data: dict) -> None:
        if self._transport:
            self._transport(data)
            return
        headers = {"Authorization": f"Bearer {self.token}"} if self.token else {}
        r = httpx.post(f"{self.base_url}/messages", json=data, headers=headers, timeout=15)
        r.raise_for_status()

    def _try(self, data: dict, delays: tuple[float, ...]) -> str | None:
        """Deliver with retries. Returns None on success, else the last error."""
        err = None
        for wait in (0, *delays):
            if wait:
                time.sleep(wait)
            try:
                self._deliver(data)
                return None
            except Exception as e:            # network down, 5xx, auth error: never crash the run
                err = f"{type(e).__name__}: {e}"
        return err

    def send(self, msg: Message) -> dict:
        data = msg.wire()
        if msg.type in ("question", "approval_request"):
            self.box.open(msg.message_id)        # open BEFORE sending so a fast answer is not lost
        self.sent.append(data)
        if self.outbox and self.outbox.count():
            # earlier messages are still queued: queue this one behind them to keep the order
            self.outbox.add(data, "queued behind undelivered messages")
            self.flush()
            return {**data, "_queued": True}
        err = self._try(data, self.retry_delays)
        if err is None:
            return data
        log.warning("Orchestrator did not accept %s (%s); kept in outbox", data["message_id"], err)
        if self.outbox:
            self.outbox.add(data, err)
        return {**data, "_queued": True}

    def flush(self) -> int:
        """Re-send queued messages in order. Stops at the first one that still fails. Returns how many were sent."""
        if not self.outbox or not self._flush_lock.acquire(blocking=False):
            return 0
        sent = 0
        try:
            for row_id, data in self.outbox.pending():
                err = self._try(data, ())
                if err:
                    self.outbox.failed(row_id, err)
                    break
                self.outbox.done(row_id)
                sent += 1
        finally:
            self._flush_lock.release()
        return sent

    def start_flusher(self, interval_s: float = 10) -> threading.Thread:
        def loop():
            while True:
                time.sleep(interval_s)
                try:
                    self.flush()
                except Exception:
                    log.exception("outbox flush failed")
        t = threading.Thread(target=loop, daemon=True, name="outbox-flusher")
        t.start()
        return t

    def ask(self, msg: Message, timeout_s: float) -> Answer | None:
        """Send a question/approval_request and wait. None = no answer before timeout.
        If the message is queued, the wait still runs: the answer can arrive once the outbox delivers it."""
        assert msg.type in ("question", "approval_request")
        self.send(msg)
        return self.box.wait(msg.message_id, timeout_s)


def is_approved(ans: Answer | None) -> bool:
    if ans is None:
        return False
    return str(ans.answer).strip().lower() in {"approve", "approved", "yes", "y", "ok", "proceed"}
