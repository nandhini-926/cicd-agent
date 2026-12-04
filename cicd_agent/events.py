"""Event log (section 9 of the prompt) and the analytics queries built on it.

Every event has: project_id, agent="cicd", action, status, version, environment,
duration_ms, metadata, timestamp. A run_id column links events of one task run.
The same table is the audit trail and the source for every dashboard chart.
"""
from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from .secrets import redact_obj

EVENT_ACTIONS = {
    "task_received", "code_pulled", "config_loaded", "stack_detected", "files_generated",
    "build_started", "build_passed", "build_failed", "lint_passed", "lint_failed",
    "tests_passed", "tests_failed", "retry", "files_pushed", "approval_requested",
    "approval_received", "provisioned", "image_pushed", "deployed_staging",
    "health_check_passed", "health_check_failed", "deployed_production", "rolled_back",
    "task_completed", "task_failed",
    # autonomous agent (prompt v2)
    "repository_connected", "code_analyzed", "secret_found", "injection_found", "plan_made", "decision",
    "question_asked", "answer_received", "settings_saved", "reports_checked", "cost_estimated",
    "recommendation_made", "image_promoted", "refused", "limit_reached", "report_generated",
}

_SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  run_id TEXT,
  project_id TEXT NOT NULL,
  agent TEXT NOT NULL DEFAULT 'cicd',
  action TEXT NOT NULL,
  status TEXT NOT NULL,
  version TEXT,
  environment TEXT,
  duration_ms INTEGER,
  metadata TEXT,
  timestamp TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_events_project ON events(project_id, timestamp);
CREATE TABLE IF NOT EXISTS runs (
  run_id TEXT PRIMARY KEY,
  project_id TEXT NOT NULL,
  version TEXT,
  provider TEXT,
  status TEXT,
  stage TEXT,
  staging_url TEXT,
  live_url TEXT,
  started_at TEXT,
  finished_at TEXT,
  summary TEXT
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class EventStore:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._lock = threading.Lock()
        with self._conn() as c:
            c.executescript(_SCHEMA)

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(self.path, timeout=10)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    # ---------- writes ----------
    def log_event(self, *, project_id: str, action: str, status: str, version: str | None,
                  environment: str | None = None, duration_ms: int | None = None,
                  metadata: dict | None = None, run_id: str | None = None) -> dict:
        if action not in EVENT_ACTIONS:
            raise ValueError(f"Unknown event action '{action}'")
        meta = redact_obj(json.loads(json.dumps(metadata or {}, default=str)))
        row = dict(run_id=run_id, project_id=project_id, agent="cicd", action=action, status=status,
                   version=version, environment=environment, duration_ms=duration_ms,
                   metadata=json.dumps(meta), timestamp=_now())
        with self._lock, self._conn() as c:
            c.execute("INSERT INTO events (run_id, project_id, agent, action, status, version, environment,"
                      " duration_ms, metadata, timestamp) VALUES (:run_id,:project_id,:agent,:action,:status,"
                      ":version,:environment,:duration_ms,:metadata,:timestamp)", row)
        return row

    def upsert_run(self, run_id: str, **fields) -> None:
        with self._lock, self._conn() as c:
            exists = c.execute("SELECT 1 FROM runs WHERE run_id=?", (run_id,)).fetchone()
            if not exists:
                fields.setdefault("started_at", _now())
                cols = ["run_id", *fields]
                c.execute(f"INSERT INTO runs ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
                          [run_id, *fields.values()])
            elif fields:
                c.execute(f"UPDATE runs SET {','.join(f'{k}=?' for k in fields)} WHERE run_id=?",
                          [*fields.values(), run_id])

    # ---------- reads ----------
    def events(self, project_id: str | None = None, run_id: str | None = None, limit: int = 500) -> list[dict]:
        q, args = "SELECT * FROM events WHERE 1=1", []
        if project_id:
            q += " AND project_id=?"; args.append(project_id)
        if run_id:
            q += " AND run_id=?"; args.append(run_id)
        q += " ORDER BY id DESC LIMIT ?"; args.append(limit)
        with self._conn() as c:
            rows = [dict(r) for r in c.execute(q, args)]
        for r in rows:
            r["metadata"] = json.loads(r["metadata"] or "{}")
        return rows

    def runs(self, project_id: str | None = None, limit: int = 100) -> list[dict]:
        q, args = "SELECT * FROM runs", []
        if project_id:
            q += " WHERE project_id=?"; args.append(project_id)
        q += " ORDER BY started_at DESC LIMIT ?"; args.append(limit)
        with self._conn() as c:
            return [dict(r) for r in c.execute(q, args)]

    def analytics(self, project_id: str | None = None) -> dict:
        where, args = ("WHERE project_id=?", [project_id]) if project_id else ("", [])
        and_ = "AND" if where else "WHERE"
        with self._conn() as c:
            def one(sql, extra=()):
                return c.execute(sql, [*args, *extra]).fetchone()[0] or 0

            runs_total = one(f"SELECT COUNT(*) FROM runs {where}")
            runs_ok = one(f"SELECT COUNT(*) FROM runs {where} {and_} status='success'")
            runs_failed = one(f"SELECT COUNT(*) FROM runs {where} {and_} status='failed'")
            count = lambda action: one(f"SELECT COUNT(*) FROM events {where} {and_} action=?", (action,))
            approvals = c.execute(
                f"SELECT json_extract(metadata,'$.decision') d, COUNT(*) n, AVG(duration_ms) avg_ms "
                f"FROM events {where} {and_} action='approval_received' GROUP BY d", args).fetchall()
            build_trend = [dict(r) for r in c.execute(
                f"SELECT version, duration_ms, timestamp FROM events {where} {and_} action IN "
                f"('build_passed','build_failed') ORDER BY id DESC LIMIT 30", args)]
            rollback_reasons = [dict(r) for r in c.execute(
                f"SELECT environment, json_extract(metadata,'$.reason') reason, timestamp FROM events "
                f"{where} {and_} action='rolled_back' ORDER BY id DESC LIMIT 20", args)]
            per_day = [dict(r) for r in c.execute(
                f"SELECT substr(started_at,1,10) day, COUNT(*) runs, SUM(status='success') ok, "
                f"SUM(status='failed') failed FROM runs {where} GROUP BY day ORDER BY day", args)]
            prod_deploys = count("deployed_production")
            rollbacks = count("rolled_back")
            counts = {a: count(a) for a in ("code_pulled", "deployed_staging", "retry", "approval_requested",
                                            "health_check_passed", "health_check_failed")}
        return {
            "pipeline_runs": {"total": runs_total, "passed": runs_ok, "failed": runs_failed,
                              "success_rate": round(100 * runs_ok / runs_total, 1) if runs_total else None},
            "code_pulls": counts["code_pulled"],
            "deployments": {"staging": counts["deployed_staging"], "production": prod_deploys},
            "retries": counts["retry"],
            "approvals": {"requested": counts["approval_requested"],
                          **{(r["d"] or "unknown"): {"count": r["n"], "avg_response_ms": r["avg_ms"]}
                             for r in approvals}},
            "rollbacks": {"count": rollbacks, "recent": rollback_reasons},
            "health_checks": {"passed": counts["health_check_passed"], "failed": counts["health_check_failed"]},
            "build_duration_trend": build_trend,
            "runs_per_day": per_day,
            "change_failure_rate": round(100 * rollbacks / prod_deploys, 1) if prod_deploys else None,
        }
