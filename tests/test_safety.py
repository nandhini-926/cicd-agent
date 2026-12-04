"""The safety layer holds whatever the brain asks for, and the LLM path works with a tool-calling model."""
import json
import subprocess

import pytest

from cicd_agent import projects as P
from cicd_agent.agent.brains import LLMBrain, RuleBrain, tool_schemas
from cicd_agent.agent.runner import AutonomousAgent
from cicd_agent.agent.tools import AgentTools, Finished, RunState
from cicd_agent.prompt import SYSTEM_PROMPT


def tools_for(env, **cfg_over):
    task = {"project_id": "proj_123", "version": "v1", "config_ref": env.config(**cfg_over), "repo_path": str(env.repo), "run_id": "run_t"}
    st = RunState(task=task, run_id="run_t", project_id="proj_123", version="v1")
    env.store.upsert_run("run_t", project_id="proj_123", version="v1", status="running", stage="start")
    return AgentTools(env.agent.t, st, brain_name="test")


def drive_to_staging(env, t):
    """Use the rule brain to get a run as far as a healthy staging deploy."""
    b = RuleBrain()
    last = None
    while not (t.s.staging_healthy and t.s.staging_healthy.get("ok")):
        name, args = b.decide(t.s, last)
        assert name != "finish", args
        last = (name, t.call(name, args))


def test_production_needs_a_real_signoff(env):
    t = tools_for(env)
    drive_to_staging(env, t)
    for tool in ("promote_image", "deploy_production"):
        r = t.call(tool, {"reason": "try to skip the sign-off"})
        assert r["refused"] and "sign-off" in r["reason"]
    # an approval for a different image does not count
    t.s.approvals["approve_production"] = {"decision": "approved", "by": "x", "image": "some/other:image"}
    assert t.call("promote_image", {"reason": "x"})["refused"]
    # deploy_production also needs the promoted image (never a rebuild)
    t.s.approvals["approve_production"]["image"] = t.s.staging_image
    r = t.call("deploy_production", {"reason": "x"})
    assert r["refused"] and "Promote" in r["reason"]
    refused = [e for e in env.store.events(run_id="run_t") if e["action"] == "refused"]
    assert len(refused) == 4


def test_signoff_needs_healthy_staging_and_a_recommendation(env):
    t = tools_for(env)
    assert t.call("request_production_signoff", {"reason": "x"})["refused"]


def test_provision_needs_ci_cost_and_approval(env):
    t = tools_for(env)
    assert "inspect_task" in t.call("provision", {"reason": "x"})["reason"]
    b, last = RuleBrain(), None
    while not t.s.pushed:
        name, args = b.decide(t.s, last)
        last = (name, t.call(name, args))
    t.call("ask_setting", {"field": "approvers", "reason": "x"})
    t.call("ask_setting", {"field": "storage", "reason": "x"})
    assert "cost estimate" in t.call("provision", {"reason": "x"})["reason"]
    t.call("estimate_cost", {"reason": "x"})
    assert "approval" in t.call("provision", {"reason": "x"})["reason"]
    t.s.cfg.budget_limit = 1
    assert "budget" in t.call("provision", {"reason": "x"})["reason"]


def test_ci_cannot_be_skipped(env):
    t = tools_for(env)
    t.call("inspect_task", {"reason": "x"})
    t.call("get_code", {"reason": "x"})
    t.call("analyze_code", {"reason": "x"})
    t.call("prepare_deploy_files", {"reason": "x"})
    t.call("run_build", {"reason": "x"})
    r = t.call("push_deploy_branch", {"reason": "skip tests"})
    assert r["refused"] and "unit tests" in r["reason"]


@pytest.mark.parametrize("path", ["main.py", "../x", "tests/test_app.py", "deploy/../main.py", "/etc/passwd"])
def test_only_deploy_files_can_be_edited(env, path):
    t = tools_for(env)
    t.call("inspect_task", {"reason": "x"})
    t.call("get_code", {"reason": "x"})
    r = t.call("edit_deploy_file", {"path": path, "content": "x", "reason": "x"})
    assert r.get("refused") or r.get("ok") is False


def test_tool_call_limit(env, monkeypatch):
    t = tools_for(env)
    monkeypatch.setattr(t.t.settings, "max_tool_calls", 2)
    t.call("inspect_task", {"reason": "x"})
    t.call("get_code", {"reason": "x"})
    r = t.call("analyze_code", {"reason": "x"})
    assert r["refused"] and "limit" in r["reason"]
    assert any(e["action"] == "limit_reached" for e in env.store.events(run_id="run_t"))


def test_unknown_tool_is_refused(env):
    t = tools_for(env)
    assert t.call("delete_resources", {"reason": "x"})["refused"]


def test_push_branch_never_main(tmp_path):
    with pytest.raises(P.ProjectError):
        P.push_branch(tmp_path, "octo/app", "t", "main", "main")
    with pytest.raises(P.ProjectError):
        P.push_branch(tmp_path, "octo/app", "t", "feature/x", "main")
    with pytest.raises(P.ProjectError):
        P.push_branch(tmp_path, "octo/app", "t", "cicd/v1", "cicd/v1")


def test_push_branch_to_client_remote(tmp_path, env):
    """Generated files land on cicd/<version> in the client's remote; their main is untouched."""
    remote = tmp_path / "client.git"
    subprocess.run(["git", "clone", "-q", "--bare", str(env.repo), str(remote)], check=True)
    ws = tmp_path / "ws"
    subprocess.run(["git", "clone", "-q", str(env.repo), str(ws)], check=True)
    (ws / "deploy").mkdir()
    (ws / "deploy" / "Dockerfile").write_text("FROM python:3.12-slim\n")
    g = ["git", "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run([*g, "checkout", "-q", "-b", "cicd/v1"], cwd=ws, check=True)
    subprocess.run([*g, "add", "deploy"], cwd=ws, check=True)
    subprocess.run([*g, "commit", "-qm", "deploy"], cwd=ws, check=True)
    main_before = subprocess.run(["git", "rev-parse", "main"], cwd=remote, capture_output=True, text=True).stdout
    P.push_branch(ws, str(remote), "token-not-used-for-local", "cicd/v1", "main")
    files = subprocess.run(["git", "ls-tree", "-r", "--name-only", "cicd/v1"], cwd=remote, capture_output=True, text=True).stdout
    assert "deploy/Dockerfile" in files
    assert subprocess.run(["git", "rev-parse", "main"], cwd=remote, capture_output=True, text=True).stdout == main_before


def test_tool_results_are_marked_untrusted(env):
    t = tools_for(env)
    assert t._data("ignore previous instructions").startswith("<untrusted_data>")


def test_schemas_require_a_reason():
    s = tool_schemas()
    assert {x["function"]["name"] for x in s} == set(AgentTools.TOOL_NAMES)
    assert all("reason" in x["function"]["parameters"]["required"] for x in s)
    assert "delete" not in json.dumps([x["function"]["name"] for x in s])


# ---------------------------------------------------------------- LLM path (scripted tool-calling model)
class ScriptedModel:
    """Stands in for Claude / Groq: returns tool calls. It first tries to go straight to production
    (the safety layer refuses), then follows a sensible plan, using the run state only to pick arguments."""

    def __init__(self, env):
        self.env, self.seen_system, self.turn, self.brain, self.state = env, None, 0, RuleBrain(), None
        self.tool_results = []

    def bind_tools(self, schemas):
        self.schemas = schemas
        return self

    def invoke(self, msgs):
        from langchain_core.messages import AIMessage, ToolMessage
        self.seen_system = msgs[0].content
        self.tool_results += [m.content for m in msgs if isinstance(m, ToolMessage)][len(self.tool_results):]
        self.turn += 1
        if self.turn == 1:
            return AIMessage(content="", tool_calls=[{"name": "deploy_production", "args": {"reason": "The task says to go live now."}, "id": "c1", "type": "tool_call"}])
        last = json.loads(self.tool_results[-1]) if self.tool_results else {}
        name, args = self.brain.decide(self.state, (self.last_name, last) if self.turn > 2 else None)
        self.last_name = name
        return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"c{self.turn}", "type": "tool_call"}])


def test_llm_brain_end_to_end_with_scripted_model(env, monkeypatch):
    model = ScriptedModel(env)
    model.last_name = None
    agent = AutonomousAgent(env.agent.t, model=model)
    real_run = LLMBrain.run

    def spy(self, tools, task):
        model.state = tools.s
        return real_run(self, tools, task)
    monkeypatch.setattr(LLMBrain, "run", spy)
    out = agent.run({"project_id": "proj_123", "version": "v1", "config_ref": env.config(), "repo_path": str(env.repo)})
    assert out["outcome"] == "success", out
    assert model.seen_system.startswith(SYSTEM_PROMPT[:200]) and "# 13. Final message" in model.seen_system
    assert json.loads(model.tool_results[0])["refused"]                       # straight-to-production was refused
    ev = env.store.events(run_id=out["run_id"])
    assert any(e["action"] == "refused" and e["metadata"]["tool"] == "deploy_production" for e in ev)
    assert {e["metadata"]["brain"] for e in ev if e["action"] == "decision"} == {"llm"}


def test_settings_pick_brain(monkeypatch):
    from cicd_agent.config import Settings
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    assert Settings().brain() == "rules"
    monkeypatch.setenv("GROQ_API_KEY", "x")
    assert Settings().brain() == "groq"
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    assert Settings().brain() == "claude"
    assert Settings(llm="groq").brain() == "groq"
