"""Permission, security and generator rules."""
import json
import os
from pathlib import Path

import pytest

from cicd_agent import secrets
from cicd_agent.config import ClientConfig
from cicd_agent.diagnosis import rule_diagnose
from cicd_agent.events import EventStore
from cicd_agent.generators.files import assert_deploy_path, generate_all
from cicd_agent.generators.stack import detect_stack
from cicd_agent.messages import Message
from cicd_agent.prompt import SYSTEM_PROMPT


def test_prompt_is_verbatim():
    src = Path("/mnt/user-data/uploads/024c3b73-attachment.txt")
    if src.exists():
        assert SYSTEM_PROMPT == src.read_text().strip()
    for heading in ("# 1. Your goal", "# 2. How you work", "# 7. Container storage", "# 10. The PDF report", "# 13. Final message"):
        assert heading in SYSTEM_PROMPT
    assert SYSTEM_PROMPT.startswith("You are the CI/CD Agent")


@pytest.mark.parametrize("path", ["main.py", "../deploy/x", "/etc/passwd", "tests/test_app.py", "deployx/a"])
def test_writes_outside_deploy_refused(path):
    with pytest.raises(PermissionError):
        assert_deploy_path(path)


def test_write_inside_deploy_ok():
    assert assert_deploy_path("deploy/Dockerfile") == "deploy/Dockerfile"


def test_push_refuses_modified_app_code(env):
    from cicd_agent.tools.toolkit import Toolkit
    r = env.agent.t.pull_code("proj_123", str(env.repo), "v1", "r1")
    ws = Path(r["workspace"])
    (ws / "main.py").write_text("# tampered\n")
    env.agent.t.write_file(str(ws), "deploy/Dockerfile", "FROM x\n")
    with pytest.raises(PermissionError):
        env.agent.t.push_files(str(ws), "v1", ["deploy/Dockerfile"])


def test_secrets_never_leave_tool_layer(monkeypatch, tmp_path):
    monkeypatch.setenv("CICD_P1_AZURE_CLIENT_SECRET", "super-secret-value-123")
    creds = secrets.resolve("env:CICD_P1")
    assert creds == {"AZURE_CLIENT_SECRET": "super-secret-value-123"}
    m = Message(project_id="p", version="v1", type="error", status="failed", stage="x",
                summary="login failed for super-secret-value-123 password=hunter22")
    wire = json.dumps(m.wire())
    assert "super-secret-value-123" not in wire and "hunter22" not in wire
    store = EventStore(tmp_path / "e.db")
    store.log_event(project_id="p", action="retry", status="x", version="v1", metadata={"log": "token: super-secret-value-123"})
    assert "super-secret-value-123" not in json.dumps(store.events())


def test_unknown_event_rejected(tmp_path):
    with pytest.raises(ValueError):
        EventStore(tmp_path / "e.db").log_event(project_id="p", action="made_up", status="x", version="v1")


@pytest.mark.parametrize("files,lang,port", [
    ({"package.json": json.dumps({"scripts": {"start": "node server.js", "test": "jest"}, "dependencies": {"express": "4"}}),
      "server.js": "app.listen(process.env.PORT || 4000); process.env.DB_URL"}, "node", 4000),
    ({"requirements.txt": "fastapi\nuvicorn\n", "main.py": "import os\nos.getenv('API_KEY')\n"}, "python", 8000),
    ({"requirements.txt": "flask\n", "app.py": "x=1\n"}, "python", 5000),
    ({"package.json": json.dumps({"scripts": {"build": "vite build"}, "devDependencies": {"vite": "5"}})}, "node", 80),
    ({"index.html": "<h1>hi</h1>"}, "static", 80),
    ({"go.mod": "module x"}, "go", 8080),
])
def test_stack_detection_and_files(tmp_path, files, lang, port):
    for n, c in files.items():
        (tmp_path / n).write_text(c)
    st = detect_stack(tmp_path)
    assert st.language == lang and st.port == port
    out = generate_all(st, ClientConfig(project_id="p", hosting={"provider": "azure", "region": "centralindia"}), "v1")
    assert set(out) == {"deploy/Dockerfile", "deploy/Dockerfile.dockerignore", "deploy/pipeline.yml",
                        "deploy/.env.template", "deploy/deploy.json"}
    assert "FROM" in out["deploy/Dockerfile"]
    assert "before_production_deploy" in out["deploy/pipeline.yml"]


def test_env_template_lists_names_only(tmp_path):
    (tmp_path / "requirements.txt").write_text("fastapi\n")
    (tmp_path / "main.py").write_text("import os\nos.environ['DATABASE_URL']\nos.getenv('API_KEY')\n")
    tpl = generate_all(detect_stack(tmp_path), ClientConfig(project_id="p"), "v1")["deploy/.env.template"]
    assert "DATABASE_URL=\n" in tpl and "API_KEY=\n" in tpl


def test_diagnosis_rules(tmp_path):
    (tmp_path / "deploy").mkdir()
    (tmp_path / "deploy" / "Dockerfile").write_text("FROM node:22-slim\nRUN npm ci\nCOPY . .\n")
    d = rule_diagnose("build", "npm ERR! `npm ci` can only install packages when your package.json and package-lock.json are in sync", tmp_path)
    assert d.category == "cicd_config" and "npm install" in d.fixes["deploy/Dockerfile"]
    d = rule_diagnose("build", "Error: Cannot find module 'pg'", tmp_path)
    assert d.category == "app_code" and "pg" in d.cause and d.needs == "coding_agent_fix"
    assert rule_diagnose("tests", "FAILED tests/test_x.py::test_a", tmp_path).category == "app_code"
    assert rule_diagnose("build", "dial tcp: i/o timeout", tmp_path).category == "transient"


def test_missing_required_config_has_defaults():
    m = ClientConfig(project_id="p").missing_required()
    assert m["hosting.provider"]["default"] == "azure"
    m = ClientConfig(project_id="p", hosting={"provider": "aws"}).missing_required()
    assert m["hosting.region"]["default"] == "ap-south-1" and "hosting.credentials_ref" in m
