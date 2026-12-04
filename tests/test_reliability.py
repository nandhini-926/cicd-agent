"""Communication gaps: auth, reliable delivery, restart recovery, run_id on messages, one run per project."""
import time

import pytest
from fastapi.testclient import TestClient

from cicd_agent import api as api_mod
from cicd_agent.config import settings as global_settings
from cicd_agent.events import EventStore
from cicd_agent.messages import AnswerBox, Message, OrchestratorClient, Outbox


def msg(n=1, type_="notification"):
    return Message(project_id="p", version="v1", type=type_, status="ok", stage="s", summary=f"m{n}", run_id="run_x")


# ---------------------------------------------------------------- run_id on every message
def test_every_message_carries_run_id(env):
    out = env.run()
    assert env.orch.messages and all(m["run_id"] == out["run_id"] for m in env.orch.messages)


def test_task_id_is_echoed(env):
    env.run(task_id="orch-task-42")
    assert all(m["task_id"] == "orch-task-42" for m in env.orch.messages)


# ---------------------------------------------------------------- reliable delivery
class Flaky:
    def __init__(self, fail_times):
        self.fail_times, self.got = fail_times, []

    def __call__(self, data):
        if self.fail_times > 0:
            self.fail_times -= 1
            raise ConnectionError("orchestrator down")
        self.got.append(data)


def test_send_retries_then_delivers(tmp_path):
    t = Flaky(2)
    c = OrchestratorClient("x", transport=t, box=AnswerBox(), outbox=Outbox(tmp_path / "o.db"), retry_delays=(0, 0, 0))
    c.send(msg())
    assert [m["summary"] for m in t.got] == ["m1"] and c.outbox.count() == 0


def test_orchestrator_down_queues_then_flushes_in_order(tmp_path):
    t = Flaky(10_000)
    c = OrchestratorClient("x", transport=t, box=AnswerBox(), outbox=Outbox(tmp_path / "o.db"), retry_delays=(0,))
    r = c.send(msg(1))                       # never raises, even though the Orchestrator is down
    c.send(msg(2)); c.send(msg(3))
    assert r["_queued"] and c.outbox.count() == 3 and t.got == []
    t.fail_times = 0                         # Orchestrator is back
    assert c.flush() == 3
    assert [m["summary"] for m in t.got] == ["m1", "m2", "m3"] and c.outbox.count() == 0


def test_outbox_survives_restart(tmp_path):
    c1 = OrchestratorClient("x", transport=Flaky(10_000), box=AnswerBox(), outbox=Outbox(tmp_path / "o.db"), retry_delays=())
    c1.send(msg(7))
    t = Flaky(0)
    c2 = OrchestratorClient("x", transport=t, box=AnswerBox(), outbox=Outbox(tmp_path / "o.db"), retry_delays=())
    assert c2.flush() == 1 and t.got[0]["summary"] == "m7"


def test_queued_approval_still_gets_its_answer(tmp_path):
    """An approval_request that waits in the outbox is still answered once it is delivered."""
    import threading
    from cicd_agent.messages import Answer
    box = AnswerBox()
    t = Flaky(1)
    c = OrchestratorClient("x", transport=t, box=box, outbox=Outbox(tmp_path / "o.db"), retry_delays=())
    m = msg(1, "approval_request")

    def later():
        time.sleep(0.2); c.flush(); time.sleep(0.1)
        box.deliver(Answer(reply_to=t.got[0]["message_id"], answer="approve"))
    threading.Thread(target=later, daemon=True).start()
    ans = c.ask(m, timeout_s=3)
    assert ans is not None and ans.answer == "approve"


def test_crash_inside_a_step_still_reports(env, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("disk full")
    monkeypatch.setattr(env.agent.t, "detect_stack", boom)
    out = env.run()
    last = env.orch.messages[-1]
    assert last["type"] == "error" and "disk full" in last["summary"] and last["run_id"] == out["run_id"]
    assert env.store.runs()[0]["status"] == "failed"


# ---------------------------------------------------------------- API: auth, lock, restart recovery
@pytest.fixture
def app_env(tmp_path, monkeypatch):
    monkeypatch.setattr(global_settings, "data_dir", tmp_path / "data")
    monkeypatch.setattr(global_settings, "api_token", "s3cret-token")
    sent = []
    orch = OrchestratorClient("x", transport=sent.append, box=AnswerBox(), outbox=Outbox(tmp_path / "o.db"))

    def make():
        return TestClient(api_mod.create_app(orchestrator=orch)), sent
    return make, tmp_path


def test_tasks_and_answers_need_the_token(app_env):
    make, _ = app_env
    client, _ = make()
    task = {"project_id": "p1"}
    assert client.post("/tasks", json=task).status_code == 401
    assert client.post("/tasks", json=task, headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.post("/answers", json={"reply_to": "m", "answer": "approve"}).status_code == 401
    ok = client.post("/tasks", json=task, headers={"Authorization": "Bearer s3cret-token"})
    assert ok.status_code == 202 and ok.json()["run_id"]
    assert client.get("/health").json()["auth"] == "on"


def test_one_run_per_project(app_env):
    make, tmp = app_env
    EventStore(tmp / "data" / "events.db").upsert_run("run_busy", project_id="p1", version="v3", status="running", stage="deploy_staging")
    client, _ = make()
    # the restart check fails run_busy first, so register a fresh running run after start-up
    client.app.state.store.upsert_run("run_busy2", project_id="p1", version="v4", status="running", stage="ci")
    r = client.post("/tasks", json={"project_id": "p1", "version": "v5"}, headers={"Authorization": "Bearer s3cret-token"})
    assert r.status_code == 409 and r.json()["detail"]["run_id"] == "run_busy2"
    other = client.post("/tasks", json={"project_id": "p2"}, headers={"Authorization": "Bearer s3cret-token"})
    assert other.status_code == 202


def test_restart_fails_interrupted_runs_and_tells_orchestrator(app_env):
    make, tmp = app_env
    store = EventStore(tmp / "data" / "events.db")
    store.upsert_run("run_old", project_id="p1", version="v2", status="running", stage="approve_production")
    client, sent = make()
    run = next(r for r in client.app.state.store.runs() if r["run_id"] == "run_old")
    assert run["status"] == "failed" and "restarted" in run["summary"]
    m = next(x for x in sent if x["run_id"] == "run_old")
    assert m["type"] == "error" and m["stage"] == "approve_production" and m["needs"] == "orchestrator_resend_task"
    assert client.get("/health").json()["recovered_on_start"] == ["run_old"]


def test_pdf_report_download(app_env):
    import time as _t
    make, _ = app_env
    client, sent = make()
    r = client.post("/tasks", json={"project_id": "p9", "version": "v1"}, headers={"Authorization": "Bearer s3cret-token"})
    run_id = r.json()["run_id"]
    for _ in range(100):
        if any(m.get("run_id") == run_id and m["type"] in ("error", "result") for m in sent):
            break
        _t.sleep(0.05)
    final = [m for m in sent if m.get("run_id") == run_id][-1]
    assert final["report_url"].endswith(f"/runs/{run_id}/report.pdf")
    pdf = client.get(f"/runs/{run_id}/report.pdf")
    assert pdf.status_code == 200 and pdf.headers["content-type"] == "application/pdf" and pdf.content[:4] == b"%PDF"
    assert client.get("/architecture").json()["brain"] in ("rules", "claude", "groq")
