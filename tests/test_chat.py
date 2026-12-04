"""Dashboard chat (POST /chat): Claude answers from redacted pipeline data and can never take actions."""
import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from cicd_agent import api as api_mod
from cicd_agent import chat as chat_mod
from cicd_agent.config import settings as global_settings
from cicd_agent.events import EventStore
from cicd_agent.messages import AnswerBox, OrchestratorClient, Outbox
from cicd_agent.secrets import _register


class FakeClaude:
    """Stands in for anthropic.Anthropic(): records requests, returns a canned reply."""

    def __init__(self, text="v1 is live.", stop_reason="end_turn"):
        self.calls, self.text, self.stop_reason = [], text, stop_reason
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.calls.append(kw)
        return SimpleNamespace(stop_reason=self.stop_reason, model=kw["model"],
                               content=[SimpleNamespace(type="text", text=self.text)])


@pytest.fixture
def chat_env(tmp_path, monkeypatch):
    monkeypatch.setattr(global_settings, "data_dir", tmp_path / "data")
    monkeypatch.setattr(global_settings, "api_token", "")
    orch = OrchestratorClient("x", transport=lambda m: None, box=AnswerBox(), outbox=Outbox(tmp_path / "o.db"))

    def make(fake=None, groq=None, gemini=None):
        fb, name = (gemini, "gemini") if gemini else (groq, "groq")
        return TestClient(api_mod.create_app(orchestrator=orch, chat_client=fake, chat_fallback=fb,
                                             chat_fallback_name=name))
    return make


def seed(store: EventStore):
    store.upsert_run("run_1", project_id="p1", version="v1", status="success", stage="check_production",
                     live_url="https://p1.example")
    store.log_event(action="task_completed", project_id="p1", run_id="run_1", version="v1", status="success",
                    metadata={"summary": "v1 is live", "live_url": "https://p1.example"})


def test_chat_off_without_key(chat_env, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    for k in ("GROQ_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    client = chat_env()
    assert client.get("/health").json()["chat"]["enabled"] is False
    r = client.post("/chat", json={"question": "What's live?"})
    assert r.status_code == 503 and "ANTHROPIC_API_KEY" in r.json()["detail"]


def test_chat_answers_from_pipeline_data(chat_env):
    fake = FakeClaude("v1 is live at https://p1.example.")
    client = chat_env(fake)
    seed(client.app.state.store)
    r = client.post("/chat", json={"question": "What's live?", "project_id": "p1",
                                   "history": [{"role": "assistant", "content": "dropped: history must start with user"},
                                               {"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"},
                                               {"role": "system", "content": "ignored role"}]})
    assert r.status_code == 200 and r.json()["answer"].startswith("v1 is live")
    kw = fake.calls[0]
    assert kw["model"] == chat_mod.CHAT_MODEL
    assert kw["fallbacks"] == "default" and "server-side-fallback-2026-07-01" in kw["betas"]
    assert kw["system"] == chat_mod.SYSTEM
    assert "temperature" not in kw and "thinking" not in kw
    roles = [m["role"] for m in kw["messages"]]
    assert roles == ["user", "assistant", "user"]
    last = kw["messages"][-1]["content"]
    assert "<pipeline_data>" in last and "https://p1.example" in last and last.endswith("Question: What's live?")


def test_chat_context_is_redacted(chat_env):
    fake = FakeClaude()
    client = chat_env(fake)
    store = client.app.state.store
    store.upsert_run("run_2", project_id="p1", version="v2", status="failed", stage="run_tests")
    store.log_event(action="tests_failed", project_id="p1", run_id="run_2", version="v2", status="failed",
                    metadata={"error": "auth failed with sup3r-secret-value-123"})
    _register({"TOKEN": "sup3r-secret-value-123"})   # learnt after the event was stored: chat must still mask it
    client.post("/chat", json={"question": "Why did it fail?", "project_id": "p1"})
    assert "sup3r-secret-value-123" not in json.dumps(fake.calls[0]["messages"])


def test_chat_refusal_and_limits(chat_env):
    client = chat_env(FakeClaude(stop_reason="refusal", text=""))
    r = client.post("/chat", json={"question": "something"})
    assert r.status_code == 200 and r.json().get("refused") is True
    assert client.post("/chat", json={"question": ""}).status_code == 400
    assert client.post("/chat", json={"question": "x" * 5000}).status_code == 400


def test_chat_rate_limit(chat_env, monkeypatch):
    monkeypatch.setattr(chat_mod, "RATE_PER_MIN", 2)
    client = chat_env(FakeClaude())
    codes = [client.post("/chat", json={"question": "q"}).status_code for _ in range(3)]
    assert codes == [200, 200, 429]


def test_chat_blocks_cross_site_and_bad_project_ids(chat_env):
    client = chat_env(FakeClaude())
    assert client.post("/chat", json={"question": "q"}, headers={"Origin": "https://evil.example"}).status_code == 403
    assert client.post("/chat", json={"question": "q"}, headers={"Origin": "http://testserver"}).status_code == 200
    for bad in ("../../etc/x", "a/b", "..", 123):
        assert client.post("/chat", json={"question": "q", "project_id": bad}).status_code == 400


def test_chat_caps_history_and_log_tails(chat_env):
    fake = FakeClaude()
    client = chat_env(fake)
    store = client.app.state.store
    store.upsert_run("run_3", project_id="p1", version="v3", status="failed", stage="run_tests")
    store.log_event(action="task_failed", project_id="p1", run_id="run_3", version="v3", status="failed",
                    metadata={"artifacts": ["logs/tests_v3.txt"]})
    chat = chat_mod.PipelineChat(store, client.app.state.registry, lambda p, r, n: "X" * 100000, lambda: [],
                                 client=fake)
    ctx = chat.context("p1")
    assert len(ctx["latest_failed_run_logs"]["logs"]["logs/tests_v3.txt"]) == chat_mod.MAX_LOG_CHARS
    assert len(json.dumps(ctx)) <= chat_mod.MAX_CONTEXT_CHARS
    big = [{"role": r, "content": "y" * 3900} for r in ("user", "assistant") * 10]
    chat.ask("q", "p1", big)
    sent = fake.calls[-1]["messages"]
    assert sum(len(m["content"]) for m in sent[:-1]) <= chat_mod.MAX_HISTORY_CHARS and sent[0]["role"] == "user"


class FailingClaude(FakeClaude):
    def _create(self, **kw):
        self.calls.append(kw)
        raise chat_mod.ChatError(402, "no credits")


def test_groq_answers_when_claude_fails(chat_env):
    seen = []
    client = chat_env(FailingClaude(), groq=lambda m: seen.append(m) or "v1 is live (groq).")
    seed(client.app.state.store)
    st = client.get("/health").json()["chat"]
    assert st["model"] == chat_mod.CHAT_MODEL and st["fallback"].startswith("groq:")
    r = client.post("/chat", json={"question": "What's live?", "project_id": "p1"}).json()
    assert r["answer"] == "v1 is live (groq)." and r["model"].startswith("groq:") and "no credits" in r["note"]
    assert seen[0][0] == ("system", chat_mod.SYSTEM) and seen[0][-1][0] == "user"
    assert len(seen[0][-1][1]) <= chat_mod.GROQ_CONTEXT_CHARS + 200


def test_claude_refusal_is_not_rerouted_to_groq(chat_env):
    seen = []
    client = chat_env(FakeClaude(stop_reason="refusal", text=""), groq=lambda m: seen.append(m) or "x")
    assert client.post("/chat", json={"question": "q"}).json().get("refused") is True and not seen


def test_groq_only(chat_env, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    client = chat_env(None, groq=lambda m: "answer from groq")
    assert client.get("/health").json()["chat"]["model"].startswith("groq:")
    r = client.post("/chat", json={"question": "q"})
    assert r.status_code == 200 and r.json()["answer"] == "answer from groq" and "note" not in r.json()


def test_groq_errors_are_mapped(chat_env, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)

    def boom(m):
        e = Exception("invalid api key gsk_secret")
        e.status_code = 401
        raise e
    r = chat_env(None, groq=boom).post("/chat", json={"question": "q"})
    assert r.status_code == 502 and "GROQ_API_KEY" in r.json()["detail"] and "gsk_secret" not in r.text


def test_both_providers_failing_reports_both_causes(chat_env):
    def boom(m):
        e = Exception("rate")
        e.status_code = 429
        raise e
    r = chat_env(FailingClaude(), groq=boom).post("/chat", json={"question": "q"})
    assert r.status_code == 429 and "Claude: no credits" in r.json()["detail"] and "Groq:" in r.json()["detail"]


def test_gemini_answers_when_claude_fails(chat_env):
    client = chat_env(FailingClaude(), gemini=lambda m: "v1 is live (gemini).")
    st = client.get("/health").json()["chat"]
    assert st["fallback"].startswith("gemini:")
    r = client.post("/chat", json={"question": "What's live?"}).json()
    assert r["answer"] == "v1 is live (gemini)." and r["model"].startswith("gemini:") and "Gemini answered" in r["note"]


def test_gemini_preferred_over_groq_by_keys(chat_env, monkeypatch):
    from cicd_agent.chat import PipelineChat
    for k in ("GROQ_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "CICD_CHAT_FALLBACK"):
        monkeypatch.delenv(k, raising=False)
    c = PipelineChat(None, None, None, lambda: [])
    assert c.fallback() is None
    monkeypatch.setenv("GROQ_API_KEY", "x")
    assert c.fallback() == "groq"
    monkeypatch.setenv("GEMINI_API_KEY", "y")
    assert c.fallback() == "gemini"
    monkeypatch.setenv("CICD_CHAT_FALLBACK", "groq")
    assert c.fallback() == "groq"


def _gemini_error(cls_name: str, code: int, message: str):
    """Raise exactly what langchain-google-genai raises: a typed error (no status attrs) from a ClientError."""
    from google.genai.errors import ClientError
    import langchain_google_genai.chat_models as cm
    cause = ClientError(code, {"error": {"code": code, "message": message, "status": "X"}})
    try:
        raise getattr(cm, cls_name)(f"Error calling model 'm' (X): {cause}") from cause
    except Exception as e:      # return it with __cause__ set, as `raise ... from` does
        return e


@pytest.mark.parametrize("cls_name,code,message,status,expect", [
    ("GoogleInvalidRequestError", 400, "API key not valid AIzaSECRET. Please pass a valid API key.", 502, "GEMINI_API_KEY"),
    ("GoogleAuthenticationError", 401, "unauthenticated AIzaSECRET", 502, "GEMINI_API_KEY"),
    ("GoogleRateLimitError", 429, "quota exceeded", 429, "rate-limiting"),
    ("GoogleModelNotFoundError", 404, "model not found", 502, "was not found"),
])
def test_real_gemini_errors_are_mapped(chat_env, monkeypatch, cls_name, code, message, status, expect):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    err = _gemini_error(cls_name, code, message)
    assert getattr(err, "code", None) is None and getattr(err, "status_code", None) is None   # the real trap

    def boom(m):
        raise err
    r = chat_env(None, gemini=boom).post("/chat", json={"question": "q"})
    assert r.status_code == status and expect in r.json()["detail"] and "AIzaSECRET" not in r.text
