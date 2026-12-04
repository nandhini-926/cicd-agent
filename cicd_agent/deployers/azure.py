"""Azure deployer: Azure Container Apps + Azure Container Registry (the default target).

Needs a service principal in the secrets manager (credentials_ref) with keys:
  AZURE_CLIENT_ID, AZURE_CLIENT_SECRET, AZURE_TENANT_ID, AZURE_SUBSCRIPTION_ID
Minimum permission: Contributor on the project's resource group (subscription scope only if
the agent must create the group) plus "Role Based Access Control Administrator" on that
group, so the app's managed identity can be given AcrPull on first deploy. Uses the `az`
CLI with a private config dir per run.
"""
from __future__ import annotations

import os
import tempfile

from ..sandbox import run_raw
from .base import DeployContext, DeployError, DeployResult, Deployer, ProvisionResult

_CLIENT_ACTIONS = {
    "AuthorizationFailed": "Grant the service principal Contributor on the resource group (and AcrPush on the registry).",
    "QuotaExceeded": "Request a quota increase for Container Apps in this region, or choose another region.",
    "LocationNotAvailableForResourceType": "Container Apps is not available in this region; choose another region.",
    "AADSTS": "The service principal credentials are invalid or expired; update them in the secrets manager.",
    "MissingSubscriptionRegistration": "Register the Microsoft.App and Microsoft.ContainerRegistry providers on the subscription.",
}


class AzureDeployer(Deployer):
    name = "azure"

    def __init__(self) -> None:
        self._cfg_dir: str | None = None

    # ---------- helpers ----------
    def _names(self, ctx: DeployContext) -> dict:
        s = ctx.slug
        acr = ("acr" + s.replace("-", ""))[:46]
        st = ctx.cfg.storage
        own = st and st.mode == "own"
        # staging and production images live in separate registries; production has stricter access
        return {"rg": f"rg-{s}", "acr": (st.staging_registry.split(".")[0] if own and st.staging_registry else acr),
                "acr_prod": (st.production_registry.split(".")[0] if own and st.production_registry else acr + "prod"),
                "env": f"cae-{s}"}

    def _login(self, ctx: DeployContext) -> None:
        if self._cfg_dir:
            return
        need = ("AZURE_CLIENT_ID", "AZURE_CLIENT_SECRET", "AZURE_TENANT_ID", "AZURE_SUBSCRIPTION_ID")
        missing = [k for k in need if not ctx.creds.get(k)]
        if missing:
            raise DeployError(f"Azure credentials incomplete: missing {', '.join(missing)}",
                              client_action="Add the service principal values to the secrets manager.")
        self._cfg_dir = tempfile.mkdtemp(prefix="az-")
        self._az(ctx, ["login", "--service-principal", "-u", ctx.creds["AZURE_CLIENT_ID"],
                       "-p", ctx.creds["AZURE_CLIENT_SECRET"], "--tenant", ctx.creds["AZURE_TENANT_ID"]], "auth.log")
        self._az(ctx, ["account", "set", "--subscription", ctx.creds["AZURE_SUBSCRIPTION_ID"]], "auth.log")

    def _az(self, ctx: DeployContext, args: list[str], log: str, check: bool = True):
        env = {**os.environ, "AZURE_CONFIG_DIR": self._cfg_dir or "", "AZURE_CORE_ONLY_SHOW_ERRORS": "1"}
        res = run_raw(["az", *args, "--only-show-errors"], ctx.workspace, ctx.log_dir / log, 1800, env)
        if check and not res.ok:
            action = next((a for k, a in _CLIENT_ACTIONS.items() if k in res.tail), None)
            raise DeployError(f"az {' '.join(args[:2])} failed: {res.tail[-500:]}", res.log_path, action)
        return res

    def _exists(self, ctx, args, log) -> bool:
        return self._az(ctx, args, log, check=False).ok

    def _tags(self, ctx) -> list[str]:
        return [f"{k}={v}" for k, v in ctx.tags.items()]

    # ---------- interface ----------
    def estimate_cost(self, cfg) -> dict:
        mx = cfg.cd.scaling.get("max", 3)
        envs = len(cfg.hosting.environments)
        return {"monthly_usd": round(10 + envs * (8 + 4 * mx), 2),
                "breakdown": {"container_registries_basic_x2": 10, "container_apps_per_env": f"~{8 + 4 * mx}"},
                "note": "Rough estimate; Container Apps bills per vCPU-second and request beyond the free grant."}

    def resources_plan(self, ctx: DeployContext) -> list[dict]:
        n = self._names(ctx)
        r = ctx.cfg.hosting.region
        return [{"type": "resource_group", "name": n["rg"], "region": r},
                {"type": "container_registry", "name": n["acr"], "sku": "Basic", "purpose": "staging images"},
                {"type": "container_registry", "name": n["acr_prod"], "sku": "Basic", "purpose": "production images"},
                {"type": "container_apps_environment", "name": n["env"]},
                *({"type": "container_app", "name": f"{ctx.slug}-{e}"} for e in ctx.cfg.hosting.environments)]

    def provision(self, ctx: DeployContext) -> ProvisionResult:
        self._login(ctx)
        n, region, created = self._names(ctx), ctx.cfg.hosting.region, []
        if not self._exists(ctx, ["group", "show", "-n", n["rg"]], "provision.log"):
            self._az(ctx, ["group", "create", "-n", n["rg"], "-l", region, "--tags", *self._tags(ctx)], "provision.log")
            created.append({"type": "resource_group", "name": n["rg"]})
        for key, purpose in (("acr", "staging"), ("acr_prod", "production")):
            if not self._exists(ctx, ["acr", "show", "-n", n[key]], "provision.log"):
                self._az(ctx, ["acr", "create", "-n", n[key], "-g", n["rg"], "--sku", "Basic", "--admin-enabled", "false",
                               "--tags", *self._tags(ctx), f"purpose={purpose}"], "provision.log")
                created.append({"type": "container_registry", "name": n[key], "purpose": purpose})
        # staging clean-up: a scheduled purge of staging images older than the retention period (never production)
        if not self._exists(ctx, ["acr", "task", "show", "-n", "purge-staging", "-r", n["acr"]], "provision.log"):
            self._az(ctx, ["acr", "task", "create", "-n", "purge-staging", "-r", n["acr"], "--schedule", "0 2 * * *",
                           "--context", "/dev/null", "--cmd",
                           f"acr purge --filter 'staging/{ctx.slug}:.*' --ago {ctx.retention_days}d --untagged"], "provision.log")
            created.append({"type": "acr_purge_task", "name": "purge-staging", "retention_days": ctx.retention_days})
        if not self._exists(ctx, ["containerapp", "env", "show", "-n", n["env"], "-g", n["rg"]], "provision.log"):
            self._az(ctx, ["containerapp", "env", "create", "-n", n["env"], "-g", n["rg"], "-l", region,
                           "--tags", *self._tags(ctx)], "provision.log")
            created.append({"type": "container_apps_environment", "name": n["env"]})
        return ProvisionResult(self.resources_plan(ctx)[:4], created)

    def push_image(self, ctx: DeployContext, local_tag: str) -> str:
        self._login(ctx)
        n = self._names(ctx)
        image = f"{n['acr']}.azurecr.io/staging/{ctx.slug}:{ctx.image_tag}"
        # build in the staging ACR from the same deploy/Dockerfile that passed CI (no local docker needed)
        self._az(ctx, ["acr", "build", "-r", n["acr"], "-t", f"staging/{ctx.slug}:{ctx.image_tag}",
                       "-f", "deploy/Dockerfile", "."], "image_push.log")
        return image

    def promote_image(self, ctx: DeployContext, staging_image: str) -> str:
        """az acr import copies the exact image (same digest) into the production registry: no rebuild."""
        self._login(ctx)
        n = self._names(ctx)
        self._az(ctx, ["acr", "import", "-n", n["acr_prod"], "--source", staging_image,
                       "--image", f"{ctx.slug}:{ctx.image_tag}"], "image_promote.log")
        return f"{n['acr_prod']}.azurecr.io/{ctx.slug}:{ctx.image_tag}"

    def storage_info(self, ctx: DeployContext) -> dict:
        n = self._names(ctx)
        return {"staging": f"{n['acr']}.azurecr.io/staging/{ctx.slug}", "production": f"{n['acr_prod']}.azurecr.io/{ctx.slug}",
                "staging_retention_days": ctx.retention_days}

    def deploy(self, ctx: DeployContext, image: str, environment: str) -> DeployResult:
        self._login(ctx)
        n = self._names(ctx)
        app = f"{ctx.slug}-{environment}"[:32].rstrip("-")
        suffix = f"{ctx.version}".lower().replace(".", "-")[:10] + f"-{os.urandom(2).hex()}"
        scale = ctx.cfg.cd.scaling
        env_vars = [f"{k[8:]}={v}" for k, v in ctx.creds.items() if k.startswith("APP_ENV_")]
        if self._exists(ctx, ["containerapp", "show", "-n", app, "-g", n["rg"]], f"deploy_{environment}.log"):
            args = ["containerapp", "update", "-n", app, "-g", n["rg"], "--image", image,
                    "--revision-suffix", suffix, "--min-replicas", str(scale.get("min", 1)),
                    "--max-replicas", str(scale.get("max", 3))]
        else:
            # first deploy: the identity pulls from ACR; ingress is external on the app port
            args = ["containerapp", "create", "-n", app, "-g", n["rg"], "--environment", n["env"],
                    "--image", image, "--registry-server", image.split("/")[0], "--registry-identity", "system",
                    "--ingress", "external", "--target-port", str(ctx.port), "--revision-suffix", suffix,
                    "--min-replicas", str(scale.get("min", 1)), "--max-replicas", str(scale.get("max", 3)),
                    "--tags", *self._tags(ctx), f"environment={environment}"]
        if env_vars:
            args += ["--env-vars", *env_vars]
        self._az(ctx, args, f"deploy_{environment}.log")
        fqdn = self._az(ctx, ["containerapp", "show", "-n", app, "-g", n["rg"], "--query",
                              "properties.configuration.ingress.fqdn", "-o", "tsv"], f"deploy_{environment}.log").tail.strip()
        rev = {"revision": f"{app}--{suffix}", "image": image, "url": f"https://{fqdn.splitlines()[-1]}", "app": app}
        self._record(ctx, environment, rev)
        return DeployResult(environment, rev["url"], rev["revision"], image)

    def _activate(self, ctx: DeployContext, environment: str, revision: dict) -> str:
        n = self._names(ctx)
        # single-revision mode: re-activating the previous image creates a revision that serves the old version
        self._az(ctx, ["containerapp", "update", "-n", revision["app"], "-g", n["rg"], "--image", revision["image"]],
                 f"rollback_{environment}.log")
        return revision["url"]

    def destroy(self, ctx: DeployContext) -> list[dict]:
        self._login(ctx)
        n = self._names(ctx)
        # the production registry is kept (section 7: never delete production images); only the apps and staging go
        removed = []
        for env in ctx.cfg.hosting.environments:
            app = f"{ctx.slug}-{env}"[:32].rstrip("-")
            if self._az(ctx, ["containerapp", "delete", "-n", app, "-g", n["rg"], "--yes"], "destroy.log", check=False).ok:
                removed.append({"type": "container_app", "name": app})
        self._az(ctx, ["acr", "delete", "-n", n["acr"], "--yes"], "destroy.log", check=False)
        return removed + [{"type": "container_registry", "name": n["acr"], "purpose": "staging"}]
