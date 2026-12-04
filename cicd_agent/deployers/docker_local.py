"""Docker deployer: runs the app as containers on a Docker host (the client chose "docker").

Revision-based: the new version starts in its own container next to the old one. The old
container is stopped only after the new one is reachable, and it is kept (stopped) so
rollback is a restart. Resources carry the label project_id=<id>.
"""
from __future__ import annotations

import os
import socket
import time

import httpx

from ..sandbox import run_raw
from .base import DeployContext, DeployError, DeployResult, Deployer, ProvisionResult


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("", 0))
        return s.getsockname()[1]


class DockerDeployer(Deployer):
    name = "docker"

    def __init__(self) -> None:
        self.host = os.getenv("DOCKER_PUBLIC_HOST", "localhost")

    def _run(self, ctx: DeployContext, argv: list[str], log: str, check: bool = True):
        res = run_raw(argv, ctx.workspace, ctx.log_dir / log, timeout_s=900)
        if check and not res.ok:
            raise DeployError(f"{' '.join(argv[:3])} failed: {res.tail[-400:]}", res.log_path)
        return res

    def _label(self, ctx: DeployContext) -> list[str]:
        return [x for k, v in ctx.tags.items() for x in ("--label", f"{k}={v}")]

    def resources_plan(self, ctx: DeployContext) -> list[dict]:
        return [{"type": "docker_network", "name": f"cicd-{ctx.slug}"},
                *({"type": "container", "name": f"{ctx.slug}-{env}"} for env in ctx.cfg.hosting.environments)]

    def provision(self, ctx: DeployContext) -> ProvisionResult:
        net = f"cicd-{ctx.slug}"
        created = []
        if not self._run(ctx, ["docker", "network", "inspect", net], "provision.log", check=False).ok:
            self._run(ctx, ["docker", "network", "create", *self._label(ctx), net], "provision.log")
            created.append({"type": "docker_network", "name": net})
        return ProvisionResult([{"type": "docker_network", "name": net}], created)

    def push_image(self, ctx: DeployContext, local_tag: str) -> str:
        st = ctx.cfg.storage
        registry = (st.staging_registry if st and st.mode == "own" else None) or ctx.creds.get("DOCKER_REGISTRY") or os.getenv("DOCKER_REGISTRY")
        image = f"{registry + '/' if registry else 'cicd-staging/'}{ctx.slug}:{ctx.image_tag}"
        if not self._run(ctx, ["docker", "image", "inspect", local_tag], "image_push.log", check=False).ok:
            # CI ran without a Docker sandbox, so build the image now from the same deploy/Dockerfile
            self._run(ctx, ["docker", "build", "-f", "deploy/Dockerfile", "-t", local_tag, "."], "image_build.log")
        self._run(ctx, ["docker", "tag", local_tag, image], "image_push.log")
        if registry:
            self._run(ctx, ["docker", "push", image], "image_push.log")
        return image

    def promote_image(self, ctx: DeployContext, staging_image: str) -> str:
        """Same image ID under the production name: a copy, not a rebuild."""
        st = ctx.cfg.storage
        registry = st.production_registry if st and st.mode == "own" else None
        prod = f"{registry + '/' if registry else 'cicd-prod/'}{ctx.slug}:{ctx.image_tag}"
        self._run(ctx, ["docker", "tag", staging_image, prod], "image_promote.log")
        if registry:
            self._run(ctx, ["docker", "push", prod], "image_promote.log")
        return prod

    def storage_info(self, ctx: DeployContext) -> dict:
        st = ctx.cfg.storage
        own = st and st.mode == "own"
        return {"staging": f"{st.staging_registry if own and st.staging_registry else 'cicd-staging'}/{ctx.slug}",
                "production": f"{st.production_registry if own and st.production_registry else 'cicd-prod'}/{ctx.slug}",
                "staging_retention_days": ctx.retention_days}

    def deploy(self, ctx: DeployContext, image: str, environment: str) -> DeployResult:
        name = f"{ctx.slug}-{environment}-{ctx.version}-{int(time.time())}".lower()
        port = _free_port()
        env_args = [x for k, v in ctx.creds.items() if k.startswith("APP_ENV_")
                    for x in ("-e", f"{k[len('APP_ENV_'):]}={v}")]
        self._run(ctx, ["docker", "run", "-d", "--name", name, "--network", f"cicd-{ctx.slug}",
                        *self._label(ctx), "--label", f"environment={environment}",
                        "--restart", "unless-stopped", "-e", f"PORT={ctx.port}", *env_args,
                        "-p", f"{port}:{ctx.port}", image], f"deploy_{environment}.log")
        url = f"http://{self.host}:{port}"
        if not self._wait_ready(url, ctx.cfg.hosting.health_path):
            logs = self._run(ctx, ["docker", "logs", "--tail", "100", name], f"deploy_{environment}_container.log", check=False)
            self._run(ctx, ["docker", "rm", "-f", name], f"deploy_{environment}.log", check=False)
            raise DeployError(f"New revision {name} did not become ready; previous revision left serving.",
                              logs.log_path)
        prev = self.history(ctx, environment)
        if prev:   # old version stays live until the new one is ready, then it is stopped (kept for rollback)
            self._run(ctx, ["docker", "stop", prev[-1]["revision"]], f"deploy_{environment}.log", check=False)
        rev = {"revision": name, "image": image, "url": url}
        self._record(ctx, environment, rev)
        return DeployResult(environment, url, name, image)

    def _wait_ready(self, url: str, path: str, timeout_s: int = 90) -> bool:
        end = time.time() + timeout_s
        while time.time() < end:
            try:
                if httpx.get(url.rstrip("/") + path, timeout=5).status_code < 500:
                    return True
            except httpx.HTTPError:
                pass
            time.sleep(2)
        return False

    def _activate(self, ctx: DeployContext, environment: str, revision: dict) -> str:
        current = self.history(ctx, environment)[-1]
        self._run(ctx, ["docker", "start", revision["revision"]], f"rollback_{environment}.log")
        self._run(ctx, ["docker", "stop", current["revision"]], f"rollback_{environment}.log", check=False)
        return revision["url"]

    def _deactivate_current(self, ctx, environment, rev):
        if rev:
            self._run(ctx, ["docker", "stop", rev["revision"]], f"rollback_{environment}.log", check=False)

    def destroy(self, ctx: DeployContext) -> list[dict]:
        out = run_raw(["docker", "ps", "-aq", "--filter", f"label=project_id={ctx.project_id}"],
                      ctx.workspace, ctx.log_dir / "destroy.log")
        ids = out.tail.split()
        if ids:
            self._run(ctx, ["docker", "rm", "-f", *ids], "destroy.log", check=False)
        self._run(ctx, ["docker", "network", "rm", f"cicd-{ctx.slug}"], "destroy.log", check=False)
        return [{"type": "container", "id": i} for i in ids] + [{"type": "docker_network", "name": f"cicd-{ctx.slug}"}]
