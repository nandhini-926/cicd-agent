"""Runs one task with the configured brain, and handles crashes and restarts so no run ends silently."""
from __future__ import annotations

import logging
import time
import uuid

from ..messages import Message
from ..tools.toolkit import Toolkit
from .brains import RuleBrain, make_llm_brain
from .tools import AgentTools, Finished, RunState

log = logging.getLogger("cicd.agent")


class AutonomousAgent:
    def __init__(self, toolkit: Toolkit, registry=None, model=None, brain: str | None = None) -> None:
        self.t = toolkit
        self.registry = registry
        self.model = model                 # a chat model can be injected (tests, custom providers)
        self.brain_kind = brain or ("llm" if model is not None else toolkit.settings.brain())

    def new_brain(self):
        if self.brain_kind == "rules":
            return RuleBrain()
        return make_llm_brain(self.t.settings, self.model)

    def run(self, task: dict) -> dict:
        run_id = task.get("run_id") or f"run_{uuid.uuid4().hex[:10]}"
        task = {**task, "run_id": run_id}
        st = RunState(task=task, run_id=run_id, project_id=task.get("project_id"), version=task.get("version"))
        if st.project_id:
            self.t.store.upsert_run(run_id, project_id=st.project_id, version=st.version, status="running", stage="start")
        brain = self.new_brain()
        tools = AgentTools(self.t, st, self.registry, brain_name=brain.name)
        try:
            brain.run(tools, task)
        except Finished:
            pass
        except Exception as e:          # safety net: a run never ends silently or stays "running"
            return self.fail_unexpected(st, e)
        return {"run_id": run_id, "brain": brain.name, **(st.finished or {})}

    def fail_unexpected(self, st: RunState, e: Exception) -> dict:
        log.exception("run %s crashed", st.run_id)
        stage = st.stage
        summary = (f"Internal error in the CI/CD agent at stage '{stage}' for {st.version}: {type(e).__name__}: "
                   f"{str(e)[:300]}. The run was stopped; nothing more was changed. Resend the task to retry.")
        msg = Message(project_id=st.project_id or "unknown", version=st.version or "unknown", type="error", status="failed",
                      stage=stage, summary=summary, run_id=st.run_id, task_id=st.task.get("task_id"),
                      status_line=f"{st.version} stopped because of an internal error", needs="investigate")
        self.t.send_message(msg)
        if st.project_id:
            self.t.log_event(project_id=st.project_id, action="task_failed", status="failed", version=st.version,
                             run_id=st.run_id, metadata={"stage": stage, "summary": summary, "error": type(e).__name__})
            self.t.store.upsert_run(st.run_id, status="failed", stage=stage, summary=summary,
                                    finished_at=time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime()))
            try:
                from .pdf import build_pdf
                build_pdf(self.t, st.run_id, self.registry)
            except Exception:
                log.exception("report for crashed run failed")
        return {"run_id": st.run_id, "outcome": "failed", "summary": summary}

    def recover_interrupted(self) -> list[str]:
        """On startup: runs still marked 'running' were cut off by a restart. Mark them failed and tell the
        Orchestrator, so nothing waits forever on an approval nobody can deliver."""
        out = []
        for r in self.t.store.runs(limit=10000):
            if r["status"] != "running":
                continue
            created = [e["metadata"].get("created") for e in self.t.store.events(run_id=r["run_id"])
                       if e["action"] == "provisioned" and e["metadata"].get("created")]
            summary = (f"Interrupted: the CI/CD agent restarted while {r['version']} was at stage '{r['stage']}'. "
                       "Nothing more was changed. Any pending approval for this run is void; resend the task to run again.")
            extra = {"resources_created": [x for c in created for x in c]} if created else {}
            self.t.send_message(Message(project_id=r["project_id"], version=r["version"] or "unknown", type="error",
                                        status="failed", stage=r["stage"] or "unknown", summary=summary, run_id=r["run_id"],
                                        status_line="Run interrupted by an agent restart", needs="orchestrator_resend_task", **extra))
            self.t.log_event(project_id=r["project_id"], action="task_failed", status="failed", version=r["version"],
                             run_id=r["run_id"], metadata={"stage": r["stage"], "summary": summary, "reason": "agent_restart"})
            self.t.store.upsert_run(r["run_id"], status="failed", summary=summary,
                                    finished_at=time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime()))
            out.append(r["run_id"])
        return out
