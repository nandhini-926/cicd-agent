"""Mock deployer for demos and tests: same interface, no real infrastructure.

Failures can be simulated with MOCK_FAIL (comma separated): provision, push,
deploy_staging, deploy_production, health_staging, health_production.
"""
from __future__ import annotations

import os

from .base import DeployContext, DeployError, DeployResult, Deployer, HealthResult, ProvisionResult


def _fails(what: str) -> bool:
    return what in {x.strip() for x in os.getenv("MOCK_FAIL", "").split(",") if x.strip()}


class MockDeployer(Deployer):
    name = "mock"

    def estimate_cost(self, cfg) -> dict:
        return {"monthly_usd": 12.0 * len(cfg.hosting.environments) / 2, "note": "simulated estimate"}

    def resources_plan(self, ctx: DeployContext) -> list[dict]:
        return [{"type": "mock_registry", "name": f"reg-{ctx.slug}"},
                *({"type": "mock_app", "name": f"{ctx.slug}-{e}"} for e in ctx.cfg.hosting.environments)]

    def provision(self, ctx: DeployContext) -> ProvisionResult:
        if _fails("provision"):
            raise DeployError("Simulated quota error: region unavailable",
                              client_action="Choose another region or request a quota increase.")
        marker = ctx.state_dir / "mock" / ctx.slug / "provisioned"
        created = [] if marker.exists() else self.resources_plan(ctx)[:1]
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.touch()
        return ProvisionResult(self.resources_plan(ctx)[:1], created)

    def push_image(self, ctx: DeployContext, local_tag: str) -> str:
        if _fails("push"):
            raise DeployError("Simulated registry push failure")
        return f"staging.mock-registry/{ctx.slug}:{ctx.image_tag}"

    def promote_image(self, ctx: DeployContext, staging_image: str) -> str:
        if _fails("promote"):
            raise DeployError("Simulated promotion failure")
        return staging_image.replace("staging.mock-registry/", "production.mock-registry/")

    def storage_info(self, ctx: DeployContext) -> dict:
        return {"staging": f"staging.mock-registry/{ctx.slug}", "production": f"production.mock-registry/{ctx.slug}",
                "staging_retention_days": ctx.retention_days}

    def deploy(self, ctx: DeployContext, image: str, environment: str) -> DeployResult:
        if _fails(f"deploy_{environment}"):
            raise DeployError(f"Simulated {environment} deploy failure")
        n = len(self.history(ctx, environment)) + 1
        rev = {"revision": f"{ctx.slug}-{environment}--r{n}", "image": image,
               "url": f"https://{ctx.slug}-{environment}.mock.local"}
        self._record(ctx, environment, rev)
        return DeployResult(environment, rev["url"], rev["revision"], image)

    def health_check(self, url: str, path: str = "/", smoke_paths=None, retries: int = 1, interval_s: float = 0) -> HealthResult:
        env = "production" if "-production." in url else "staging"
        if _fails(f"health_{env}"):
            return HealthResult(False, 503, f"{url}{path} returned HTTP 503 (simulated)")
        return HealthResult(True, 200, "healthy (simulated)",
                            [{"path": p, "status": 200, "ok": True} for p in (smoke_paths or [])])

    def _activate(self, ctx: DeployContext, environment: str, revision: dict) -> str:
        return revision["url"]

    def destroy(self, ctx: DeployContext) -> list[dict]:
        return self.resources_plan(ctx)
