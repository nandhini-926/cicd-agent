"""Hosting adapter interface (section 6). Every deployer supports the same actions:
provision, deploy, health_check, rollback, destroy. Plus two helpers the workflow
needs: estimate_cost (for the approval request) and push_image (step 11).

Deploys are revision-based: a new revision is created next to the old one and the old
one keeps serving until the new one is ready. Each deployer keeps a revision history per
environment so rollback goes to the previous healthy revision.
"""
from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import httpx

from ..config import ClientConfig
from ..generators.stack import Stack


class DeployError(RuntimeError):
    """Cloud/deploy failure. `client_action` says what the client must do, if anything."""

    def __init__(self, message: str, log_path: str | None = None, client_action: str | None = None):
        super().__init__(message)
        self.log_path = log_path
        self.client_action = client_action


@dataclass
class DeployContext:
    project_id: str
    version: str
    cfg: ClientConfig
    stack: Stack
    workspace: Path
    log_dir: Path
    state_dir: Path
    creds: dict = field(default_factory=dict, repr=False)   # from the secrets manager; never logged
    commit: str = ""                                          # exact commit the image is built from

    def __post_init__(self) -> None:
        from ..secrets import _register
        _register(self.creds)          # any credential value is masked wherever it would be logged

    @property
    def port(self) -> int:
        return self.cfg.hosting.port or self.stack.port

    @property
    def slug(self) -> str:
        return "".join(c if c.isalnum() else "-" for c in self.project_id.lower()).strip("-")[:40]

    @property
    def tags(self) -> dict[str, str]:
        return {"project_id": self.project_id, "managed_by": "cicd-agent"}

    @property
    def image_tag(self) -> str:
        """Section 7: every image is tagged with project (repo name), version and commit. One tag = one image."""
        c = (self.commit or "")[:7]
        return self.version if not c or self.version.startswith(c) else f"{self.version}-{c}"

    @property
    def retention_days(self) -> int:
        st = self.cfg.storage
        return st.staging_retention_days if st else 14


@dataclass
class ProvisionResult:
    resources: list[dict]            # everything the project uses
    created: list[dict]              # only what this run created (for clean-up listing)


@dataclass
class DeployResult:
    environment: str
    url: str
    revision: str
    image: str


@dataclass
class HealthResult:
    healthy: bool
    status_code: int | None
    detail: str
    smoke: list[dict] = field(default_factory=list)


class Deployer(ABC):
    name = "base"

    # ---- required actions ----
    @abstractmethod
    def provision(self, ctx: DeployContext) -> ProvisionResult: ...

    @abstractmethod
    def push_image(self, ctx: DeployContext, local_tag: str) -> str:
        """Build/push the container image to the provider registry. Returns the image ref."""

    @abstractmethod
    def deploy(self, ctx: DeployContext, image: str, environment: str) -> DeployResult: ...

    @abstractmethod
    def _activate(self, ctx: DeployContext, environment: str, revision: dict) -> str:
        """Point traffic back at a previous revision. Returns its URL."""

    @abstractmethod
    def destroy(self, ctx: DeployContext) -> list[dict]:
        """Delete the project's resources. Only called after explicit client approval."""

    def promote_image(self, ctx: DeployContext, staging_image: str) -> str:
        """Copy the exact image that passed staging into the production repository (never a rebuild).
        Default for deployers without separate repositories: the same image reference."""
        return staging_image

    def storage_info(self, ctx: DeployContext) -> dict:
        """Which repositories hold staging and production images (recorded in the report)."""
        return {"staging": "local images", "production": "local images", "staging_retention_days": ctx.retention_days}

    def estimate_cost(self, cfg: ClientConfig) -> dict:
        return {"monthly_usd": 0.0, "note": "no cloud cost"}

    def resources_plan(self, ctx: DeployContext) -> list[dict]:
        """Resources that provisioning will create or reuse (shown in the approval request)."""
        return []

    # ---- shared ----
    def health_check(self, url: str, path: str = "/", smoke_paths: list[str] | None = None,
                     retries: int = 10, interval_s: float = 3.0) -> HealthResult:
        target = url.rstrip("/") + (path if path.startswith("/") else "/" + path)
        last, code = "", None
        for _ in range(max(1, retries)):
            try:
                r = httpx.get(target, timeout=10, follow_redirects=True)
                code = r.status_code
                if 200 <= r.status_code < 400:
                    break
                last = f"HTTP {r.status_code}"
            except httpx.HTTPError as e:
                last = f"{type(e).__name__}: {e}"
            time.sleep(interval_s)
        else:
            return HealthResult(False, code, f"{target} unhealthy after {retries} tries: {last}")
        smoke = []
        for sp in smoke_paths or []:
            u = url.rstrip("/") + (sp if sp.startswith("/") else "/" + sp)
            try:
                sc = httpx.get(u, timeout=10, follow_redirects=True).status_code
                smoke.append({"path": sp, "status": sc, "ok": sc < 500})
            except httpx.HTTPError as e:
                smoke.append({"path": sp, "status": None, "ok": False, "error": type(e).__name__})
        ok = all(s["ok"] for s in smoke)
        return HealthResult(ok, code, "healthy" if ok else "smoke test failed", smoke)

    def rollback(self, ctx: DeployContext, environment: str) -> dict | None:
        """Switch back to the previous revision. Returns it, or None if there is none."""
        hist = self.history(ctx, environment)
        if len(hist) < 2:
            self._deactivate_current(ctx, environment, hist[-1] if hist else None)
            return None
        failed, previous = hist[-1], hist[-2]
        url = self._activate(ctx, environment, previous)
        previous = {**previous, "url": url}
        self._save_history(ctx, environment, hist[:-2] + [previous])
        self._record_failed(ctx, environment, failed)
        return previous

    def _deactivate_current(self, ctx: DeployContext, environment: str, rev: dict | None) -> None:
        """First deploy failed and there is nothing to go back to. Default: leave it, it gets listed."""

    # ---- revision history (per project/environment) ----
    def _hist_path(self, ctx: DeployContext, environment: str) -> Path:
        p = ctx.state_dir / self.name / ctx.slug / f"{environment}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def history(self, ctx: DeployContext, environment: str) -> list[dict]:
        p = self._hist_path(ctx, environment)
        return json.loads(p.read_text()).get("revisions", []) if p.exists() else []

    def _save_history(self, ctx: DeployContext, environment: str, revisions: list[dict]) -> None:
        p = self._hist_path(ctx, environment)
        data = json.loads(p.read_text()) if p.exists() else {}
        data["revisions"] = revisions[-20:]
        p.write_text(json.dumps(data, indent=2))

    def _record(self, ctx: DeployContext, environment: str, rev: dict) -> None:
        rev = {**rev, "deployed_at": datetime.now(timezone.utc).isoformat(), "version": ctx.version}
        self._save_history(ctx, environment, self.history(ctx, environment) + [rev])

    def _record_failed(self, ctx: DeployContext, environment: str, rev: dict) -> None:
        p = self._hist_path(ctx, environment)
        data = json.loads(p.read_text())
        data.setdefault("failed", []).append(rev)
        p.write_text(json.dumps(data, indent=2))
