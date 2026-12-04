"""HTTP API of the CI/CD agent.

Orchestrator -> agent:   POST /tasks     (a task: project_id, version, config_ref, repo_path, optional task_id)
                         POST /answers   (answer to a question / approval_request)
                         Both need `Authorization: Bearer <CICD_API_TOKEN>` when the token is set.
Agent -> orchestrator:   POST {ORCHESTRATOR_URL}/messages   (done by OrchestratorClient)
Dashboard (read-only):   /runs, /events, /analytics, /logs, /architecture, /stream
                         POST /chat (questions about the pipeline, answered by Claude; never takes actions)
"""
from __future__ import annotations

import asyncio
import hmac
import json
import logging
import threading
import uuid

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path

from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse, StreamingResponse

from .chat import ChatError, ChatUnavailable, PipelineChat
from .config import settings
from .events import EVENT_ACTIONS, EventStore
from .agent.runner import AutonomousAgent
from .agent.tools import AgentTools
from .messages import Answer, OrchestratorClient, Outbox, answer_box
from .projects import ProjectError, ProjectRegistry, github_branches, github_repos, github_status
from .prompt import SYSTEM_PROMPT
from .reports import render_html, run_report, stage_stats
from .tools.toolkit import Toolkit


def create_app(orchestrator: OrchestratorClient | None = None, model=None, brain: str | None = None,
               chat_client=None, chat_fallback=None, chat_fallback_name: str = "groq") -> FastAPI:
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    store = EventStore(settings.events_db)
    orch = orchestrator or OrchestratorClient(settings.orchestrator_url, token=settings.orchestrator_token or None)
    if orch.outbox is None:
        orch.outbox = Outbox(settings.outbox_db)
    registry = ProjectRegistry(settings.data_dir)
    agent = AutonomousAgent(Toolkit(settings, store, orch), registry, model=model, brain=brain)
    if not settings.api_token:
        logging.getLogger("cicd").warning("CICD_API_TOKEN is not set: /tasks and /answers accept anyone (dev only)")

    # a restart cut off any run that was in progress: fail it, tell the Orchestrator, then flush the outbox
    interrupted = agent.recover_interrupted()
    orch.flush()
    if orchestrator is None:
        orch.start_flusher(settings.outbox_flush_s)
    run_lock = threading.Lock()
    chat = PipelineChat(store, registry, agent.t.get_logs, answer_box.pending_ids, client=chat_client,
                        fallback=chat_fallback, fallback_name=chat_fallback_name)

    def require_token(authorization: str | None = Header(default=None)):
        """Only the Orchestrator (holder of the shared token) may send tasks and answers."""
        if not settings.api_token:
            return
        sent = (authorization or "").removeprefix("Bearer ").strip()
        if not hmac.compare_digest(sent.encode(), settings.api_token.encode()):
            raise HTTPException(401, "Missing or wrong token. Send Authorization: Bearer <CICD_API_TOKEN>.")
    app = FastAPI(title="CI/CD Agent", version="2.0")
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
    app.state.agent, app.state.store, app.state.registry = agent, store, registry

    @app.get("/health")
    def health():
        return {"ok": True, "agent": "cicd", "sandbox": settings.sandbox_mode, "brain": agent.brain_kind, "model": {"claude": settings.claude_model, "groq": settings.groq_model}.get(agent.brain_kind, "built-in planner"),
                "auth": "on" if settings.api_token else "off (dev only)", "allow_local_builds": settings.allow_local_builds, "outbox_queued": orch.outbox.count(),
                "recovered_on_start": interrupted, "chat": chat.status()}

    @app.post("/tasks", status_code=202, dependencies=[Depends(require_token)])
    def submit_task(task: dict):
        """Accepts the task even if fields are missing: workflow step 1 reports that as an `error` message.
        Only one run per project at a time (two runs could deploy over each other)."""
        pid = task.get("project_id")

        def busy_run():
            return next((r for r in store.runs(pid) if r["status"] == "running"), None) if pid else None

        def busy_error(busy):
            return HTTPException(409, {"error": "project_busy", "run_id": busy["run_id"], "version": busy["version"],
                                       "stage": busy["stage"], "detail": f"{pid} already has a run in progress "
                                       f"({busy['version']}, stage {busy['stage']}). Send the task again when it finishes."})
        if busy_run():
            raise busy_error(busy_run())
        # a registered project needs only its project_id: pin the latest commit of its branch (or the given ref)
        if pid and registry.get(pid) and not (task.get("repo_path") and task.get("config_ref")):
            try:
                task = {**registry.task_for(pid, task.get("ref") or task.get("version")), **{k: v for k, v in task.items() if k == "task_id"}}
            except ProjectError as e:
                raise HTTPException(400, f"Could not prepare {pid}: {e}")
        with run_lock:
            busy = busy_run()
            if busy:
                raise HTTPException(409, {"error": "project_busy", "run_id": busy["run_id"], "version": busy["version"],
                                          "stage": busy["stage"],
                                          "detail": f"{pid} already has a run in progress ({busy['version']}, stage "
                                                    f"{busy['stage']}). Send the task again when it finishes."})
            run_id = f"run_{uuid.uuid4().hex[:10]}"
            task = {**task, "run_id": run_id}
            if pid:   # register the run now so a second task in the same moment sees it as busy
                store.upsert_run(run_id, project_id=pid, version=task.get("version"), status="running", stage="queued")
        threading.Thread(target=agent.run, args=(task,), daemon=True, name=run_id).start()
        return {"accepted": True, "run_id": run_id, "task_id": task.get("task_id"),
                "project_id": pid, "version": task.get("version"), "ref": task.get("ref")}

    # ------------------------------------------------------------ projects (register = import + analyse)
    @app.post("/projects", status_code=201, dependencies=[Depends(require_token)])
    def register_project(body: dict):
        try:
            return registry.register(body)
        except (ProjectError, ValueError) as e:
            raise HTTPException(400, str(e))

    def with_config(p: dict) -> dict:
        try:
            return {**p, "config": json.loads(Path(p["config_ref"]).read_text())}
        except (OSError, ValueError, KeyError):
            return p

    @app.get("/projects")
    def projects():
        return [with_config(p) for p in registry.list()]

    @app.get("/projects/{pid}")
    def project(pid: str):
        p = registry.get(pid)
        if not p:
            raise HTTPException(404, "unknown project")
        return with_config(p)

    @app.post("/projects/{pid}/refresh", dependencies=[Depends(require_token)])
    def refresh_project(pid: str):
        try:
            return registry.refresh(pid)
        except ProjectError as e:
            raise HTTPException(400, str(e))

    @app.get("/github/status")
    def gh_status():
        return github_status()

    @app.get("/github/repos")
    def gh_repos(q: str = ""):
        try:
            return github_repos(q)
        except ProjectError as e:
            raise HTTPException(502, str(e))

    @app.get("/github/branches")
    def gh_branches(repo: str):
        try:
            return github_branches(repo)
        except ProjectError as e:
            raise HTTPException(400, str(e))

    # ------------------------------------------------------------ reports
    def _report(run_id: str) -> dict:
        r = next((x for x in store.runs(limit=100000) if x["run_id"] == run_id), None)
        if not r:
            raise HTTPException(404, "run not found")
        return run_report(r, store.events(run_id=run_id, limit=5000))

    @app.get("/runs/{run_id}/report")
    def report(run_id: str):
        return _report(run_id)

    @app.get("/runs/{run_id}/report.html", response_class=HTMLResponse)
    def report_html(run_id: str):
        rep = _report(run_id)
        return HTMLResponse(render_html(rep, registry.get(rep["run"]["project_id"])),
                            headers={"Content-Disposition": f'inline; filename="cicd-report-{run_id}.html"'})

    @app.get("/runs/{run_id}/report.pdf")
    def report_pdf(run_id: str):
        r = next((x for x in store.runs(limit=100000) if x["run_id"] == run_id), None)
        if not r:
            raise HTTPException(404, "run not found")
        path = settings.artifacts / r["project_id"] / "reports" / f"{run_id}.pdf"
        if not path.exists() or r["status"] == "running":
            from .agent.pdf import build_pdf          # build on demand (e.g. a run still in progress)
            path = build_pdf(agent.t, run_id, registry)
        return FileResponse(path, media_type="application/pdf", filename=f"cicd-report-{r['project_id']}-{r['version']}.pdf")

    @app.post("/answers", dependencies=[Depends(require_token)])
    def answer(a: Answer):
        if not answer_box.deliver(a):
            raise HTTPException(404, f"No pending question or approval with id {a.reply_to} (it may have timed out)")
        return {"delivered": True}

    def chat_guard(request: Request, authorization: str | None = Header(default=None)):
        """/chat spends the Claude key, so it is not open like the read-only endpoints. Allowed: the Orchestrator's
        token, or a request from this machine that is not cross-site (no Origin, or the agent's own origin, or one
        listed in CICD_CHAT_ORIGINS). CICD_CHAT_ALLOW_REMOTE=1 lifts the this-machine rule (put auth in front)."""
        sent = (authorization or "").removeprefix("Bearer ").strip()
        if settings.api_token and sent and hmac.compare_digest(sent.encode(), settings.api_token.encode()):
            return
        if settings.chat_allow_remote:          # other machines may call it: then only with the token
            if not settings.api_token:
                raise HTTPException(403, "CICD_CHAT_ALLOW_REMOTE needs CICD_API_TOKEN set; send it as a Bearer token.")
            raise HTTPException(401, "Missing or wrong token. Send Authorization: Bearer <CICD_API_TOKEN>.")
        client_host = request.client.host if request.client else ""
        if client_host not in ("127.0.0.1", "::1", "testclient"):
            raise HTTPException(403, "The chat only answers requests from the agent's own machine.")
        # allowed origins come from fixed names, never from the Host header (DNS rebinding)
        port = request.url.port
        own = {settings.agent_url.rstrip("/"), *settings.chat_origins,
               *(f"http://{h}{f':{port}' if port else ''}" for h in ("localhost", "127.0.0.1", "[::1]", "testserver"))}
        origin = request.headers.get("origin")
        if origin and origin.rstrip("/") not in own:
            raise HTTPException(403, f"Chat requests from {origin} are not allowed. Add it to CICD_CHAT_ORIGINS.")

    @app.post("/chat", dependencies=[Depends(chat_guard)])
    def chat_ask(body: dict):
        """Dashboard chat box: answers from the pipeline data (Claude; Gemini/Groq fallback). Read-only: cannot approve or deploy."""
        try:
            return chat.ask(str(body.get("question") or ""), body.get("project_id") or None,
                            body.get("history") if isinstance(body.get("history"), list) else None)
        except ChatUnavailable as e:
            raise HTTPException(503, str(e))
        except ChatError as e:
            raise HTTPException(e.status, str(e))

    @app.get("/pending")
    def pending():
        return {"pending": answer_box.pending_ids()}

    @app.get("/runs")
    def runs(project_id: str | None = None):
        return store.runs(project_id)

    @app.get("/runs/{run_id}")
    def run(run_id: str):
        r = next((x for x in store.runs() if x["run_id"] == run_id), None)
        if not r:
            raise HTTPException(404, "run not found")
        return {**r, "events": list(reversed(store.events(run_id=run_id)))}

    @app.get("/events")
    def events(project_id: str | None = None, run_id: str | None = None, limit: int = 500):
        return store.events(project_id, run_id, limit)

    @app.get("/analytics")
    def analytics(project_id: str | None = None):
        a = store.analytics(project_id)
        a["stages"] = stage_stats(store.runs(project_id, limit=100000), store.events(project_id, limit=100000))
        return a

    @app.get("/logs/{project_id}/{ref:path}", response_class=PlainTextResponse)
    def logs(project_id: str, ref: str, tail: int = 400):
        try:
            return agent.t.get_logs(project_id, ref, tail)
        except PermissionError:
            raise HTTPException(403, "outside project storage")

    @app.get("/architecture")
    def architecture():
        return {
            "agent": "cicd", "talks_to": ["orchestrator"], "tools": AgentTools.TOOL_NAMES, "brain": agent.brain_kind,
            "message_types": ["notification", "question", "approval_request", "result", "error"],
            "events": sorted(EVENT_ACTIONS), "workflow": "autonomous observe-think-act loop; the safety layer enforces the hard limits inside every tool",
            "providers": ["docker", "azure", "aws", "gcp", "mock"],
            "permissions": {
                "allowed": ["Read the code at the given version", "Create and edit CI/CD files in deploy/ or on a cicd/ branch",
                            "Run builds, lint and tests in the sandbox", "Provision and deploy to staging when settings and approvals allow",
                            "Run health checks, collect logs, roll back a deployment it made", "Generate analytics and the PDF report"],
                "needs_client_approval": ["Deploying to production", "Creating cloud resources (if configured)",
                                          "Changing existing infrastructure", "Deleting resources or data",
                                          "Skipping, deleting or weakening tests", "Pushing to main or overwriting app code"],
            },
        }

    @app.get("/config")
    def config(project_id: str):
        """Latest client config the agent loaded for a project (credentials_ref is a reference, never a secret)."""
        ev = next((e for e in store.events(project_id, limit=2000) if e["action"] == "config_loaded"
                   and e["metadata"].get("config")), None)
        if not ev:
            raise HTTPException(404, "no config loaded yet for this project")
        return ev["metadata"]["config"]

    dash_dir = Path(__file__).resolve().parent.parent / "dashboard"

    @app.get("/dashboard")
    def dashboard():
        return FileResponse(dash_dir / "index.html")

    @app.get("/dashboard/{name}")
    def dashboard_file(name: str):
        if name not in {"index.html", "flow.html", "demo-data.js"}:
            raise HTTPException(404, "not found")
        return FileResponse(dash_dir / name)

    @app.get("/system-prompt", response_class=PlainTextResponse)
    def system_prompt():
        return SYSTEM_PROMPT

    @app.get("/stream")
    async def stream(project_id: str | None = None):
        """Server-sent events: new events as they are logged (live pipeline view)."""
        async def gen():
            last = max((e["id"] for e in store.events(project_id, limit=1)), default=0)
            while True:
                new = [e for e in reversed(store.events(project_id, limit=200)) if e["id"] > last]
                for e in new:
                    last = e["id"]
                    yield f"data: {json.dumps(e)}\n\n"
                await asyncio.sleep(1)
        return StreamingResponse(gen(), media_type="text/event-stream")

    return app


app = create_app()
