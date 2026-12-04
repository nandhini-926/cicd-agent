import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cicd_agent.config import Settings  # noqa: E402
from cicd_agent.events import EventStore  # noqa: E402
from cicd_agent.agent.runner import AutonomousAgent  # noqa: E402
from cicd_agent.messages import Answer, AnswerBox, OrchestratorClient  # noqa: E402
from cicd_agent.tools.toolkit import Toolkit  # noqa: E402


class FakeOrchestrator:
    """In-process orchestrator: records messages and answers like a client would."""

    def __init__(self, box: AnswerBox):
        self.box = box
        self.messages: list[dict] = []
        self.reject_stages: set[str] = set()
        self.silent_stages: set[str] = set()      # never answer -> timeout
        self.question_answers: dict = {}
        self.approved_by: str | None = None

    def __call__(self, msg: dict):
        self.messages.append(msg)
        if msg["type"] not in ("question", "approval_request") or msg["stage"] in self.silent_stages:
            return
        if msg["type"] == "approval_request":
            ans = "reject" if msg["stage"] in self.reject_stages else "approve"
        else:
            qs = msg.get("questions")
            ans = {q["field"]: self.question_answers.get(q["field"], q["default"]) for q in qs} if qs \
                else self.question_answers.get(msg["stage"], (msg.get("options") or ["ok"])[0])
        threading.Thread(target=lambda: (time.sleep(0.05), self.box.deliver(Answer(reply_to=msg["message_id"], answer=ans, approved_by=self.approved_by))),
                         daemon=True).start()

    def types(self):
        return [(m["type"], m["stage"]) for m in self.messages]


def make_repo(path: Path, version: str = "v1") -> Path:
    subprocess.run(["sh", str(ROOT / "examples" / "make_sample_repo.sh"), str(path)], check=True, capture_output=True)
    if version != "v1":
        tag(path, version)
    return path


def tag(repo: Path, version: str, edit=None):
    if edit:
        edit(repo)
    (repo / "VERSION").write_text(version + "\n")
    g = ["git", "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run([*g, "add", "-A"], cwd=repo, check=True)
    subprocess.run([*g, "commit", "-qm", version], cwd=repo, check=True)
    subprocess.run(["git", "tag", version], cwd=repo, check=True)


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.delenv("MOCK_FAIL", raising=False)
    settings = Settings(data_dir=tmp_path / "data", sandbox_mode="local", health_retries=1, health_interval_s=0)
    box = AnswerBox()
    orch = FakeOrchestrator(box)
    client = OrchestratorClient("http://unused", transport=orch, box=box)
    store = EventStore(settings.events_db)
    agent = AutonomousAgent(Toolkit(settings, store, client), brain="rules")
    repo = make_repo(tmp_path / "repo")

    def config(**over):
        cfg = {"project_id": "proj_123",
               "hosting": {"provider": "mock", "region": "local", "smoke_paths": ["/", "/hello"]},
               "ci": {"lint": True, "unit_tests": True, "security_scan_check": True, "min_coverage": 60, "block_on": "high"},
               "cd": {"auto_deploy": True, "auto_rollback": True},
               "approvals": ["before_provision", "before_production_deploy"],
               "notifications": "milestones", "max_build_retries": 3, "approval_timeout_s": 2}
        for k, v in over.items():
            if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                cfg[k] = {**cfg[k], **v}
            else:
                cfg[k] = v
        p = tmp_path / "config.json"
        p.write_text(json.dumps(cfg))
        return str(p)

    def run(version="v1", **task):
        t = {"project_id": "proj_123", "version": version, "config_ref": config(), "repo_path": str(repo), **task}
        return agent.run(t)

    class E:
        pass
    e = E()
    e.settings, e.orch, e.store, e.agent, e.repo, e.config, e.run, e.tmp = settings, orch, store, agent, repo, config, run, tmp_path
    return e
