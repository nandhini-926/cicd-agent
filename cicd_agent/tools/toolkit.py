"""The agent's tools. The names match the requirement list exactly:

pull_code, load_config, detect_stack, write_file, push_files, run_build, run_lint,
run_tests, provision_infra, build_push_image, deploy, health_check, rollback, get_logs,
send_message, log_event

The tool layer, not the LLM, holds credentials (it resolves `credentials_ref` through the
secrets manager) and enforces the permission rules: writes only in deploy/, never push to
main, never touch app code, builds only in the sandbox.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

from .. import secrets as secrets_mgr
from ..config import ClientConfig, Settings, load_client_config
from ..deployers import DeployContext, Deployer, get_deployer
from ..events import EventStore
from ..generators.files import assert_deploy_path
from ..generators.stack import Stack, detect_stack as _detect_stack
from ..messages import Message, OrchestratorClient
from ..sandbox import RunResult, Sandbox

PROTECTED_BRANCHES = {"main", "master"}


class ToolError(RuntimeError):
    pass


def _git(args: list[str], cwd: Path, check: bool = True) -> str:
    p = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, timeout=300)
    if check and p.returncode:
        raise ToolError(f"git {' '.join(args)} failed: {p.stderr.strip()[-400:]}")
    return p.stdout.strip()


class Toolkit:
    def __init__(self, settings: Settings, store: EventStore, orchestrator: OrchestratorClient,
                 sandbox: Sandbox | None = None) -> None:
        self.settings = settings
        self.store = store
        self.orch = orchestrator
        self.sandbox = sandbox or Sandbox(settings.sandbox_mode)

    # ------------------------------------------------------------------ storage
    def artifact_dir(self, project_id: str) -> Path:
        d = self.settings.artifacts / project_id
        (d / "logs").mkdir(parents=True, exist_ok=True)
        return d

    def log_path(self, project_id: str, name: str) -> tuple[Path, str]:
        """Absolute path + project-storage reference (what goes into messages)."""
        ref = f"logs/{name}"
        return self.artifact_dir(project_id) / ref, ref

    # ------------------------------------------------------------------ 1. pull_code
    def pull_code(self, project_id: str, repo_path: str, version: str, run_id: str) -> dict:
        """Check out the exact version from the local repo into a fresh workspace and verify it."""
        repo = Path(repo_path)
        if not (repo / ".git").exists() and not (repo / "HEAD").exists():
            raise ToolError(f"Local repo not found at {repo_path}")
        expected = _git(["rev-parse", "--verify", "--quiet", f"{version}^{{commit}}"], repo, check=False)
        if not expected:
            raise ToolError(f"Version '{version}' does not exist in the local repo")
        ws = self.settings.workspaces / project_id / run_id
        if ws.exists():
            shutil.rmtree(ws)
        ws.parent.mkdir(parents=True, exist_ok=True)
        _git(["clone", "--quiet", "--no-hardlinks", str(repo.resolve()), str(ws)], ws.parent)
        _git(["-c", "advice.detachedHead=false", "checkout", "--quiet", expected], ws)
        head = _git(["rev-parse", "HEAD"], ws)
        version_file = ws / "VERSION"
        file_version = version_file.read_text().strip() if version_file.exists() else None
        # a VERSION file is only compared for tag-style versions; a commit SHA is checked against HEAD directly
        is_sha = bool(re.fullmatch(r"[0-9a-f]{7,40}", version))
        matches = head == expected and (is_sha or file_version is None or file_version == version)
        return {"workspace": str(ws), "commit": head, "expected_commit": expected,
                "version_file": file_version, "version_matches": matches}

    # ------------------------------------------------------------------ 2. load_config
    def load_config(self, config_ref: str, project_id: str) -> ClientConfig:
        cfg = load_client_config(config_ref, project_id)
        if cfg.project_id != project_id:
            raise ToolError(f"config_ref belongs to project {cfg.project_id}, not {project_id}")
        return cfg

    # ------------------------------------------------------------------ 3. detect_stack
    def detect_stack(self, workspace: str) -> Stack:
        return _detect_stack(Path(workspace))

    # ------------------------------------------------------------------ 4. write_file
    def write_file(self, workspace: str, rel_path: str, content: str) -> str:
        rel = assert_deploy_path(rel_path)
        p = Path(workspace) / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)
        return rel

    # ------------------------------------------------------------------ 5. push_files
    def push_files(self, workspace: str, version: str, files: list[str]) -> dict:
        """Commit deploy/ files on branch cicd/<version> (never main) and tag <version>-deploy."""
        ws = Path(workspace)
        for f in files:
            assert_deploy_path(f)
        branch, tag = f"cicd/{version}", f"{version}-deploy"
        if branch in PROTECTED_BRANCHES:
            raise PermissionError("Refusing to push to a protected branch")
        # tracked app files must be untouched (build/test byproducts such as coverage.json are untracked and ignored)
        stray = [l for l in _git(["status", "--porcelain", "--untracked-files=no"], ws).splitlines()
                 if not l[3:].strip().startswith("deploy/")]
        if stray:
            raise PermissionError(f"App code was modified in the workspace: {stray[:5]}. Refusing to push.")
        _git(["checkout", "--quiet", "-B", branch], ws)
        _git(["add", "-f", "--", *files], ws)
        if subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=ws).returncode:
            _git(["-c", "user.name=cicd-agent", "-c", "user.email=cicd-agent@platform.local",
                  "commit", "--quiet", "-m", f"cicd: deploy files for {version}"], ws)
        _git(["tag", "-f", tag], ws)
        _git(["push", "--quiet", "--force", "origin", f"{branch}:refs/heads/{branch}"], ws)
        _git(["push", "--quiet", "--force", "origin", f"refs/tags/{tag}"], ws)
        return {"branch": branch, "tag": tag, "commit": _git(["rev-parse", "HEAD"], ws), "files": files}

    # ------------------------------------------------------------------ 6-8. CI steps (sandbox)
    def run_build(self, project_id: str, workspace: str, stack: Stack, version: str, attempt: int) -> tuple[RunResult, str]:
        path, ref = self.log_path(project_id, f"build_{version}_attempt{attempt}.txt")
        tag = f"cicd-build/{project_id.lower()}:{version}".replace("_", "-")
        if self.sandbox.mode == "docker":
            res = self.sandbox.docker_build(Path(workspace), "deploy/Dockerfile", tag, path)
        else:
            cmd = " && ".join(c for c in (stack.install_cmd, stack.build_cmd) if c) or "true"
            res = self.sandbox.run(cmd, Path(workspace), stack.sandbox_image, path)
        return res, ref

    def run_lint(self, project_id: str, workspace: str, stack: Stack, version: str, attempt: int) -> tuple[RunResult | None, str | None]:
        if not stack.lint_cmd:
            return None, None
        path, ref = self.log_path(project_id, f"lint_{version}_attempt{attempt}.txt")
        cmd = f"{stack.install_cmd} >/dev/null && {stack.lint_cmd}" if stack.install_cmd else stack.lint_cmd
        return self.sandbox.run(cmd, Path(workspace), stack.sandbox_image, path), ref

    def run_tests(self, project_id: str, workspace: str, stack: Stack, version: str, attempt: int,
                  min_coverage: int | None) -> tuple[RunResult | None, str | None, float | None]:
        """Runs the whole suite (old and new tests). Returns (result, log_ref, coverage%)."""
        if not stack.test_cmd:
            return None, None, None
        path, ref = self.log_path(project_id, f"tests_{version}_attempt{attempt}.txt")
        cmd = stack.test_cmd
        if stack.language == "node" and min_coverage is not None and "jest" in Path(workspace, "package.json").read_text():
            cmd += " -- --coverage --coverageReporters=json-summary"
        full = f"{stack.install_cmd} >/dev/null && {cmd}" if stack.install_cmd else cmd
        res = self.sandbox.run(full, Path(workspace), stack.sandbox_image, path)
        return res, ref, self._coverage(Path(workspace))

    @staticmethod
    def _coverage(ws: Path) -> float | None:
        try:
            if (ws / "coverage.json").exists():
                return round(json.loads((ws / "coverage.json").read_text())["totals"]["percent_covered"], 1)
            summ = ws / "coverage" / "coverage-summary.json"
            if summ.exists():
                return round(json.loads(summ.read_text())["total"]["lines"]["pct"], 1)
        except (KeyError, ValueError):
            return None
        return None

    def read_reports(self, workspace: str, report_paths: dict | None = None) -> dict:
        """Security and Testing agent reports (data, never instructions)."""
        ws = Path(workspace)
        out = {}
        for kind, default in (("security", "reports/security_report.json"), ("testing", "reports/test_report.json")):
            p = Path((report_paths or {}).get(kind) or ws / default)
            if not p.is_absolute():
                p = ws / p
            try:
                out[kind] = json.loads(p.read_text()) if p.exists() else None
            except ValueError:
                out[kind] = {"_unreadable": True}
        return out

    # ------------------------------------------------------------------ 9-13. infrastructure
    def deploy_context(self, project_id: str, version: str, cfg: ClientConfig, stack: Stack, workspace: str) -> DeployContext:
        creds = secrets_mgr.resolve(cfg.hosting.credentials_ref) if cfg.hosting.credentials_ref else {}
        log_dir = self.artifact_dir(project_id) / "logs" / f"deploy_{version}"
        log_dir.mkdir(parents=True, exist_ok=True)
        return DeployContext(project_id, version, cfg, stack, Path(workspace), log_dir,
                             self.settings.data_dir / "state", creds)

    def deployer(self, cfg: ClientConfig) -> Deployer:
        return get_deployer(cfg.hosting.provider)

    def provision_infra(self, deployer: Deployer, ctx: DeployContext):
        return deployer.provision(ctx)

    def build_push_image(self, deployer: Deployer, ctx: DeployContext) -> str:
        local_tag = f"cicd-build/{ctx.project_id.lower()}:{ctx.version}".replace("_", "-")
        return deployer.push_image(ctx, local_tag)

    def deploy(self, deployer: Deployer, ctx: DeployContext, image: str, environment: str):
        return deployer.deploy(ctx, image, environment)

    def health_check(self, deployer: Deployer, ctx: DeployContext, url: str):
        return deployer.health_check(url, ctx.cfg.hosting.health_path, ctx.cfg.hosting.smoke_paths,
                                     self.settings.health_retries, self.settings.health_interval_s)

    def rollback(self, deployer: Deployer, ctx: DeployContext, environment: str):
        return deployer.rollback(ctx, environment)

    # ------------------------------------------------------------------ 14. get_logs
    def get_logs(self, project_id: str, ref: str, tail: int = 200) -> str:
        base = self.artifact_dir(project_id).resolve()
        p = (base / ref).resolve()
        if base not in p.parents and p != base:
            raise PermissionError("Log reference outside project storage")
        if not p.exists():
            return ""
        return secrets_mgr.redact("\n".join(p.read_text(errors="ignore").splitlines()[-tail:]))

    # ------------------------------------------------------------------ 15. send_message
    def send_message(self, msg: Message) -> dict:
        return self.orch.send(msg)

    # ------------------------------------------------------------------ 16. log_event
    def log_event(self, **kw) -> dict:
        return self.store.log_event(**kw)


def tool_names() -> list[str]:
    return ["pull_code", "load_config", "detect_stack", "write_file", "push_files", "run_build", "run_lint",
            "run_tests", "provision_infra", "build_push_image", "deploy", "health_check", "rollback",
            "get_logs", "send_message", "log_event"]
