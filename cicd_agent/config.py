"""Client configuration (the client's saved choices) and agent settings.

The client config is loaded from `config_ref`. Section 6 of the prompt lists what it holds.
Missing values are asked for ONE question at a time, each with a recommended default, and
the answers are saved back to config_ref.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

Provider = Literal["docker", "azure", "aws", "gcp", "mock", "other"]
BlockOn = Literal["any", "high", "never"]          # any failure / high-critical only / never
NotifyLevel = Literal["all", "milestones", "failures"]


class Hosting(BaseModel):
    provider: Provider | None = None
    region: str | None = None
    service: str | None = None                      # e.g. container_apps, app_runner, cloud_run, docker
    environments: list[Literal["staging", "production"]] = ["staging", "production"]
    credentials_ref: str | None = None              # reference into the secrets manager, never the secret
    port: int | None = None                         # app port; detected from the stack if empty
    health_path: str = "/"
    smoke_paths: list[str] = ["/"]


class CI(BaseModel):
    lint: bool = True
    unit_tests: bool = True
    security_scan_check: bool = True
    min_coverage: int | None = None                 # percent, None = no threshold
    block_on: BlockOn = "high"
    # reports not provided by the Security/Testing agents: "block" (platform default) or "warn" (demo / repos without them)
    missing_reports: Literal["block", "warn"] = "block"


class CD(BaseModel):
    auto_deploy: bool = False                       # False = ask before deploying to staging
    strategy: Literal["revision_based", "blue_green"] = "revision_based"
    auto_rollback: bool = True
    scaling: dict = Field(default_factory=lambda: {"min": 1, "max": 3})


class Storage(BaseModel):
    """Section 7: where container images live."""
    mode: Literal["platform", "own"] = "platform"   # platform-managed registries, or the client's own
    staging_registry: str | None = None             # own registry for staging/test images (e.g. myacr.azurecr.io)
    production_registry: str | None = None          # separate, stricter registry for production images
    staging_retention_days: int = 14                # staging images are cleaned up after this many days


class ClientConfig(BaseModel):
    project_id: str
    hosting: Hosting = Hosting()
    ci: CI = CI()
    cd: CD = CD()
    # steps that need client approval. Production deploy ALWAYS needs approval (section 4)
    approvals: list[str] = ["before_provision", "before_production_deploy"]
    notifications: NotifyLevel = "milestones"
    max_build_retries: int = 3
    budget_limit: float | None = None               # USD / month
    approval_timeout_s: int = 1800
    storage: Storage | None = None                  # None = not chosen yet: asked after CI passes
    approvers: list[str] | None = None              # who may approve; None = not chosen yet, [] = anyone via Orchestrator
    soak_minutes: int = 0                           # how long staging must stay healthy before asking for sign-off

    def missing_required(self) -> dict[str, dict]:
        """Required values that are missing -> {field: {question, options, default}}, in the order to ask them."""
        missing: dict[str, dict] = {}
        if not self.hosting.provider:
            missing["hosting.provider"] = {
                "question": "Where would you like to host the application?",
                "options": ["azure", "aws", "gcp", "docker", "other"],
                "default": "azure",
            }
        if self.hosting.provider in ("azure", "aws", "gcp") and not self.hosting.region:
            default = {"azure": "centralindia", "aws": "ap-south-1", "gcp": "asia-south1"}[self.hosting.provider]
            missing["hosting.region"] = {
                "question": f"Which {self.hosting.provider} region should we deploy to?",
                "options": [default],
                "default": default,
            }
        if self.hosting.provider in ("azure", "aws", "gcp") and not self.hosting.credentials_ref:
            missing["hosting.credentials_ref"] = {
                "question": ("Cloud credentials are not connected for this project. Please add them in the "
                             "platform's secrets settings (never in chat) and confirm when done."),
                "options": ["done"],
                "default": None,
            }
        if self.approvers is None:
            missing["approvers"] = {
                "question": "Who may approve going live? Give names or emails, or keep the default: anyone the Orchestrator "
                            "verifies as an approver for this project.",
                "options": ["anyone verified by the Orchestrator"],
                "default": [],
            }
        return missing

    @staticmethod
    def storage_question() -> dict:
        return {"field": "storage",
                "question": ("Where should the app's container images be stored? Test and staging images go in a "
                             "short-lived staging repository that cleans itself up; production images go in a separate, "
                             "stricter repository and are kept so we can always roll back."),
                "options": ["platform-managed registries, delete staging images after 14 days",
                            "platform-managed registries, delete staging images after 30 days",
                            "my own registries (tell us their addresses)"],
                "default": "platform-managed registries, delete staging images after 14 days"}

    def apply_answer(self, dotted: str, value) -> None:
        obj = self
        *parents, leaf = dotted.split(".")
        for p in parents:
            obj = getattr(obj, p)
        setattr(obj, leaf, value)


def load_client_config(config_ref: str, project_id: str) -> ClientConfig:
    """config_ref is a path to a JSON file (or 'inline:{json}')."""
    if config_ref.startswith("inline:"):
        data = json.loads(config_ref[len("inline:"):])
    else:
        data = json.loads(Path(config_ref).read_text())
    data.setdefault("project_id", project_id)
    return ClientConfig.model_validate(data)


def save_client_config(cfg: ClientConfig, config_ref: str) -> None:
    if not config_ref.startswith("inline:"):
        Path(config_ref).write_text(cfg.model_dump_json(indent=2))


class Settings(BaseModel):
    """Agent runtime settings (environment variables)."""
    orchestrator_url: str = os.getenv("ORCHESTRATOR_URL", "http://localhost:8100")
    agent_url: str = os.getenv("CICD_AGENT_URL", "http://localhost:8200")
    data_dir: Path = Path(os.getenv("CICD_DATA_DIR", "./.cicd_data")).resolve()
    sandbox_mode: Literal["docker", "local"] = os.getenv("CICD_SANDBOX", "docker")  # type: ignore
    llm_model: str | None = os.getenv("CICD_LLM_MODEL")       # e.g. "ollama:gemma3", "openai:gpt-4o-mini"
    health_retries: int = int(os.getenv("CICD_HEALTH_RETRIES", "10"))
    health_interval_s: float = float(os.getenv("CICD_HEALTH_INTERVAL", "3"))
    # shared secret the Orchestrator must send on POST /tasks and POST /answers (empty = auth off, dev only)
    api_token: str = os.getenv("CICD_API_TOKEN", "")
    # token the agent sends to the Orchestrator (defaults to the same shared secret)
    orchestrator_token: str = os.getenv("ORCHESTRATOR_TOKEN", os.getenv("CICD_API_TOKEN", ""))
    # building code from GitHub without the Docker sandbox runs the repo's scripts on this machine: off unless allowed
    allow_local_builds: bool = os.getenv("CICD_ALLOW_LOCAL_BUILDS", "") in ("1", "true", "yes")
    outbox_flush_s: float = float(os.getenv("CICD_OUTBOX_FLUSH", "10"))
    # dashboard chat (POST /chat): extra browser origins allowed, and whether other machines may call it
    chat_origins: tuple = tuple(o.strip().rstrip("/") for o in os.getenv("CICD_CHAT_ORIGINS", "").split(",") if o.strip())
    chat_allow_remote: bool = os.getenv("CICD_CHAT_ALLOW_REMOTE", "") in ("1", "true", "yes")
    # who does the agent's thinking: "claude", "groq" or "rules" (built-in planner, no API needed)
    llm: str = os.getenv("CICD_LLM", "auto")        # auto = claude if ANTHROPIC_API_KEY, else groq if GROQ_API_KEY, else rules
    claude_model: str = os.getenv("CICD_CLAUDE_MODEL", "claude-sonnet-5-5")
    groq_model: str = os.getenv("CICD_GROQ_MODEL", "llama-3.3-70b-versatile")
    # run limits (section 3): stop and ask when any is reached
    max_tool_calls: int = int(os.getenv("CICD_MAX_TOOL_CALLS", "80"))
    max_run_minutes: float = float(os.getenv("CICD_MAX_RUN_MINUTES", "90"))

    def brain(self) -> str:
        if self.llm in ("claude", "groq", "rules"):
            return self.llm
        if os.getenv("ANTHROPIC_API_KEY"):
            return "claude"
        if os.getenv("GROQ_API_KEY"):
            return "groq"
        return "rules"

    @property
    def events_db(self) -> Path:
        return self.data_dir / "events.db"

    @property
    def outbox_db(self) -> Path:
        return self.data_dir / "outbox.db"

    @property
    def workspaces(self) -> Path:
        return self.data_dir / "workspaces"

    @property
    def artifacts(self) -> Path:
        return self.data_dir / "artifacts"

    @property
    def public_url(self) -> str:
        return self.agent_url.rstrip("/")


settings = Settings()
