"""GCP deployer: Cloud Run + Artifact Registry.

Needs in the secrets manager (credentials_ref): GCP_PROJECT and GCP_SA_KEY_JSON (a service
account key). Minimum roles: Cloud Run Admin, Artifact Registry Writer, Service Account
User. gcloud runs with a private config dir per run; the key file is deleted afterwards.
Cloud Run keeps every revision, so rollback moves 100% traffic to the previous one.
"""
from __future__ import annotations

import atexit
import json
import os
import shutil
import tempfile
from pathlib import Path

from ..sandbox import run_raw
from .base import DeployContext, DeployError, DeployResult, Deployer, ProvisionResult

_CLIENT_ACTIONS = {
    "PERMISSION_DENIED": "Grant the service account Cloud Run Admin, Artifact Registry Writer and Service Account User.",
    "SERVICE_DISABLED": "Enable the Cloud Run and Artifact Registry APIs on the GCP project.",
    "has not been used in project": "Enable the Cloud Run and Artifact Registry APIs on the GCP project.",
    "invalid_grant": "The service account key is invalid or revoked; update it in the secrets manager.",
    "Quota exceeded": "Request a Cloud Run quota increase or choose another region.",
}


class GCPDeployer(Deployer):
    name = "gcp"

    def __init__(self) -> None:
        self._cfg_dir: str | None = None

    def _login(self, ctx: DeployContext) -> None:
        if self._cfg_dir:
            return
        if not ctx.creds.get("GCP_SA_KEY_JSON") or not ctx.creds.get("GCP_PROJECT"):
            raise DeployError("GCP credentials incomplete: need GCP_PROJECT and GCP_SA_KEY_JSON",
                              client_action="Add the service account key to the secrets manager.")
        self._cfg_dir = tempfile.mkdtemp(prefix="gcloud-")
        atexit.register(shutil.rmtree, self._cfg_dir, True)
        key = Path(self._cfg_dir) / "key.json"
        key.write_text(ctx.creds["GCP_SA_KEY_JSON"])
        key.chmod(0o600)
        self._g(ctx, ["auth", "activate-service-account", "--key-file", str(key)], "auth.log")
        key.unlink()
        self._g(ctx, ["config", "set", "project", ctx.creds["GCP_PROJECT"]], "auth.log")

    def _g(self, ctx, args: list[str], log: str, check: bool = True):
        env = {**os.environ, "CLOUDSDK_CONFIG": self._cfg_dir or "", "CLOUDSDK_CORE_DISABLE_PROMPTS": "1"}
        res = run_raw(["gcloud", *args, "--quiet"], ctx.workspace, ctx.log_dir / log, 1800, env)
        if check and not res.ok:
            action = next((a for k, a in _CLIENT_ACTIONS.items() if k in res.tail), None)
            raise DeployError(f"gcloud {' '.join(args[:2])} failed: {res.tail[-500:]}", res.log_path, action)
        return res

    def _repo(self, ctx, purpose: str = "staging") -> str:
        return f"{ctx.cfg.hosting.region}-docker.pkg.dev/{ctx.creds['GCP_PROJECT']}/cicd-{ctx.slug}-{purpose}"

    def _labels(self, ctx, extra: dict | None = None) -> str:
        d = {k: v.replace("_", "-").lower() for k, v in {**ctx.tags, **(extra or {})}.items()}
        return ",".join(f"{k}={v}" for k, v in d.items())

    def estimate_cost(self, cfg) -> dict:
        envs = len(cfg.hosting.environments)
        mn = cfg.cd.scaling.get("min", 1)
        return {"monthly_usd": round(1 + envs * (3 + 15 * mn), 2),
                "breakdown": {"artifact_registry": 1, "cloud_run_per_env_min_instances": f"~{3 + 15 * mn}"},
                "note": "Rough estimate; min instances 0 makes idle cost close to zero."}

    def resources_plan(self, ctx: DeployContext) -> list[dict]:
        return [{"type": "artifact_registry_repo", "name": f"cicd-{ctx.slug}-staging", "region": ctx.cfg.hosting.region, "purpose": "staging images"},
                {"type": "artifact_registry_repo", "name": f"cicd-{ctx.slug}-production", "region": ctx.cfg.hosting.region, "purpose": "production images"},
                *({"type": "cloud_run_service", "name": f"{ctx.slug}-{e}"} for e in ctx.cfg.hosting.environments)]

    def provision(self, ctx: DeployContext) -> ProvisionResult:
        self._login(ctx)
        region, created = ctx.cfg.hosting.region, []
        for purpose in ("staging", "production"):
            repo = f"cicd-{ctx.slug}-{purpose}"
            if not self._g(ctx, ["artifacts", "repositories", "describe", repo, "--location", region], "provision.log", check=False).ok:
                self._g(ctx, ["artifacts", "repositories", "create", repo, "--repository-format", "docker",
                              "--location", region, "--labels", self._labels(ctx, {"purpose": purpose})], "provision.log")
                created.append({"type": "artifact_registry_repo", "name": repo, "purpose": purpose})
        # staging images are deleted after the retention period; production has no clean-up policy
        policy = json.dumps([{"name": "delete-old-staging", "action": {"type": "Delete"},
                              "condition": {"olderThan": f"{ctx.retention_days}d"}}])
        pf = ctx.log_dir / "cleanup-policy.json"
        pf.write_text(policy)
        self._g(ctx, ["artifacts", "repositories", "set-cleanup-policies", f"cicd-{ctx.slug}-staging", "--location", region,
                      "--policy", str(pf), "--no-dry-run"], "provision.log")
        return ProvisionResult(self.resources_plan(ctx)[:2], created)

    def storage_info(self, ctx) -> dict:
        r = ctx.cfg.hosting.region
        return {"staging": f"{r}-docker.pkg.dev/<project>/cicd-{ctx.slug}-staging",
                "production": f"{r}-docker.pkg.dev/<project>/cicd-{ctx.slug}-production", "staging_retention_days": ctx.retention_days}

    def promote_image(self, ctx, staging_image: str) -> str:
        """Pull the exact staging image and push it unchanged (same digest) into the production repository."""
        self._login(ctx)
        prod = f"{self._repo(ctx, 'production')}/{ctx.slug}:{ctx.image_tag}"
        env = {**os.environ, "CLOUDSDK_CONFIG": self._cfg_dir}
        for argv in (["docker", "pull", staging_image], ["docker", "tag", staging_image, prod], ["docker", "push", prod]):
            r = run_raw(argv, ctx.workspace, ctx.log_dir / "image_promote.log", env=env)
            if not r.ok:
                raise DeployError(f"{argv[1]} failed: {r.tail[-300:]}", r.log_path)
        return prod

    def push_image(self, ctx: DeployContext, local_tag: str) -> str:
        self._login(ctx)
        image = f"{self._repo(ctx, 'staging')}/{ctx.slug}:{ctx.image_tag}"
        self._g(ctx, ["auth", "configure-docker", f"{ctx.cfg.hosting.region}-docker.pkg.dev"], "image_push.log")
        env = {**os.environ, "CLOUDSDK_CONFIG": self._cfg_dir}
        for argv in (["docker", "tag", local_tag, image], ["docker", "push", image]):
            r = run_raw(argv, ctx.workspace, ctx.log_dir / "image_push.log", env=env)
            if not r.ok:
                raise DeployError(f"{argv[1]} failed: {r.tail[-300:]}", r.log_path)
        return image

    def deploy(self, ctx: DeployContext, image: str, environment: str) -> DeployResult:
        self._login(ctx)
        svc = f"{ctx.slug}-{environment}"[:49]
        suffix = ctx.version.lower().replace(".", "-")[:10] + "-" + os.urandom(2).hex()
        scale = ctx.cfg.cd.scaling
        args = ["run", "deploy", svc, "--image", image, "--region", ctx.cfg.hosting.region,
                "--port", str(ctx.port), "--min-instances", str(scale.get("min", 0)),
                "--max-instances", str(scale.get("max", 3)), "--revision-suffix", suffix,
                "--labels", self._labels(ctx, {"environment": environment}), "--allow-unauthenticated"]
        env_vars = [f"{k[8:]}={v}" for k, v in ctx.creds.items() if k.startswith("APP_ENV_")]
        if env_vars:
            args += ["--update-env-vars", ",".join(env_vars)]
        # Cloud Run only shifts traffic to the new revision once it is ready; the old one keeps serving until then
        self._g(ctx, args, f"deploy_{environment}.log")
        url = self._g(ctx, ["run", "services", "describe", svc, "--region", ctx.cfg.hosting.region,
                            "--format", "value(status.url)"], f"deploy_{environment}.log").tail.strip().splitlines()[-1]
        rev = {"revision": f"{svc}-{suffix}", "image": image, "url": url, "service": svc}
        self._record(ctx, environment, rev)
        return DeployResult(environment, url, rev["revision"], image)

    def _activate(self, ctx: DeployContext, environment: str, revision: dict) -> str:
        self._login(ctx)
        self._g(ctx, ["run", "services", "update-traffic", revision["service"], "--region", ctx.cfg.hosting.region,
                      "--to-revisions", f"{revision['revision']}=100"], f"rollback_{environment}.log")
        return revision["url"]

    def destroy(self, ctx: DeployContext) -> list[dict]:
        self._login(ctx)
        removed = []
        for env in ctx.cfg.hosting.environments:
            svc = f"{ctx.slug}-{env}"[:49]
            if self._g(ctx, ["run", "services", "delete", svc, "--region", ctx.cfg.hosting.region], "destroy.log", check=False).ok:
                removed.append({"type": "cloud_run_service", "name": svc})
        # production images are never deleted by the agent (section 7); only the staging repository is removed
        self._g(ctx, ["artifacts", "repositories", "delete", f"cicd-{ctx.slug}-staging", "--location", ctx.cfg.hosting.region],
                "destroy.log", check=False)
        return removed + [{"type": "artifact_registry_repo", "name": f"cicd-{ctx.slug}-staging"}]
