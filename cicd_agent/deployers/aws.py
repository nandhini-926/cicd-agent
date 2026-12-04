"""AWS deployer: AWS App Runner + Amazon ECR.

Needs in the secrets manager (credentials_ref): AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY
(optionally AWS_SESSION_TOKEN). Credentials go to the CLI through its environment only,
never on the command line. Minimum permissions: ECR repository + push, App Runner
service management, and iam:CreateRole/AttachRolePolicy/PassRole for the one ECR access
role (or pre-create `cicd-apprunner-ecr-access` and drop the IAM permissions).
"""
from __future__ import annotations

import json
import os
import subprocess
import time

from ..sandbox import run_raw
from .base import DeployContext, DeployError, DeployResult, Deployer, ProvisionResult

ROLE = "cicd-apprunner-ecr-access"
_CLIENT_ACTIONS = {
    "AccessDenied": "Grant the IAM user the ECR, App Runner and iam:PassRole permissions listed in the docs.",
    "UnrecognizedClientException": "The AWS access key is invalid; update it in the secrets manager.",
    "ServiceQuotaExceeded": "Request an App Runner quota increase or remove unused services.",
    "OptInRequired": "Enable App Runner for this AWS account/region.",
}


class AWSDeployer(Deployer):
    name = "aws"

    def _env(self, ctx: DeployContext) -> dict:
        need = ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY")
        missing = [k for k in need if not ctx.creds.get(k)]
        if missing:
            raise DeployError(f"AWS credentials incomplete: missing {', '.join(missing)}",
                              client_action="Add the IAM access key to the secrets manager.")
        env = {k: v for k, v in os.environ.items() if not k.startswith("AWS_")}
        env.update({k: ctx.creds[k] for k in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN")
                    if ctx.creds.get(k)})
        env["AWS_DEFAULT_REGION"] = ctx.cfg.hosting.region or "ap-south-1"
        env["AWS_PAGER"] = ""
        return env

    def _aws(self, ctx, args: list[str], log: str, check: bool = True):
        res = run_raw(["aws", *args, "--output", "json"], ctx.workspace, ctx.log_dir / log, 1800, self._env(ctx))
        if check and not res.ok:
            action = next((a for k, a in _CLIENT_ACTIONS.items() if k in res.tail), None)
            raise DeployError(f"aws {' '.join(args[:2])} failed: {res.tail[-500:]}", res.log_path, action)
        return res

    def _json(self, ctx, args, log) -> dict:
        res = run_raw(["aws", *args, "--output", "json"], ctx.workspace, ctx.log_dir / log, 1800, self._env(ctx))
        if not res.ok:
            action = next((a for k, a in _CLIENT_ACTIONS.items() if k in res.tail), None)
            raise DeployError(f"aws {' '.join(args[:2])} failed: {res.tail[-500:]}", res.log_path, action)
        text = res.output
        return json.loads(text[text.find("{"): text.rfind("}") + 1]) if "{" in text else {}

    def _tags(self, ctx) -> list[str]:
        return [f"Key={k},Value={v}" for k, v in ctx.tags.items()]

    def estimate_cost(self, cfg) -> dict:
        envs = len(cfg.hosting.environments)
        return {"monthly_usd": round(1 + envs * 25, 2),
                "breakdown": {"ecr_storage": 1, "app_runner_per_env_1vcpu_2gb_provisioned": "~25"},
                "note": "Rough estimate; active request time is billed extra."}

    def resources_plan(self, ctx: DeployContext) -> list[dict]:
        return [{"type": "ecr_repository", "name": f"{ctx.slug}-staging", "region": ctx.cfg.hosting.region, "purpose": "staging images"},
                {"type": "ecr_repository", "name": f"{ctx.slug}-prod", "region": ctx.cfg.hosting.region, "purpose": "production images"},
                {"type": "iam_role", "name": ROLE},
                *({"type": "app_runner_service", "name": f"{ctx.slug}-{e}"} for e in ctx.cfg.hosting.environments)]

    def provision(self, ctx: DeployContext) -> ProvisionResult:
        created = []
        for repo, purpose in ((f"{ctx.slug}-staging", "staging"), (f"{ctx.slug}-prod", "production")):
            if not self._aws(ctx, ["ecr", "describe-repositories", "--repository-names", repo], "provision.log", check=False).ok:
                self._aws(ctx, ["ecr", "create-repository", "--repository-name", repo, "--image-tag-mutability", "IMMUTABLE",
                                "--tags", *self._tags(ctx), f"Key=purpose,Value={purpose}"], "provision.log")
                created.append({"type": "ecr_repository", "name": repo, "purpose": purpose})
        # staging images expire after the retention period; the production repository has no expiry rule
        policy = json.dumps({"rules": [{"rulePriority": 1, "description": "expire old staging images",
                                        "selection": {"tagStatus": "any", "countType": "sinceImagePushed",
                                                      "countUnit": "days", "countNumber": ctx.retention_days},
                                        "action": {"type": "expire"}}]})
        self._aws(ctx, ["ecr", "put-lifecycle-policy", "--repository-name", f"{ctx.slug}-staging",
                        "--lifecycle-policy-text", policy], "provision.log")
        if not self._aws(ctx, ["iam", "get-role", "--role-name", ROLE], "provision.log", check=False).ok:
            trust = json.dumps({"Version": "2012-10-17", "Statement": [{"Effect": "Allow", "Action": "sts:AssumeRole",
                                "Principal": {"Service": "build.apprunner.amazonaws.com"}}]})
            self._aws(ctx, ["iam", "create-role", "--role-name", ROLE, "--assume-role-policy-document", trust,
                            "--tags", *self._tags(ctx)], "provision.log")
            self._aws(ctx, ["iam", "attach-role-policy", "--role-name", ROLE, "--policy-arn",
                            "arn:aws:iam::aws:policy/service-role/AWSAppRunnerServicePolicyForECRAccess"], "provision.log")
            created.append({"type": "iam_role", "name": ROLE})
        return ProvisionResult(self.resources_plan(ctx)[:3], created)

    def _repo_uri(self, ctx, repo: str) -> str:
        data = self._json(ctx, ["ecr", "describe-repositories", "--repository-names", repo], "image_push.log")
        return data["repositories"][0]["repositoryUri"]

    def _docker_login(self, ctx, uri: str) -> None:
        pwd = subprocess.run(["aws", "ecr", "get-login-password"], capture_output=True, text=True,
                             env=self._env(ctx), timeout=60)
        if pwd.returncode:
            raise DeployError("ECR login failed", client_action=_CLIENT_ACTIONS["AccessDenied"])
        login = subprocess.run(["docker", "login", "--username", "AWS", "--password-stdin", uri.split("/")[0]],
                               input=pwd.stdout, capture_output=True, text=True, timeout=60)
        if login.returncode:
            raise DeployError("docker login to ECR failed")

    def storage_info(self, ctx) -> dict:
        return {"staging": f"ECR {ctx.slug}-staging", "production": f"ECR {ctx.slug}-prod", "staging_retention_days": ctx.retention_days}

    def promote_image(self, ctx, staging_image: str) -> str:
        """Pull the exact staging image and push it, unchanged (same digest), to the production repository."""
        prod = f"{self._repo_uri(ctx, f'{ctx.slug}-prod')}:{ctx.image_tag}"
        self._docker_login(ctx, prod)
        for argv in (["docker", "pull", staging_image], ["docker", "tag", staging_image, prod], ["docker", "push", prod]):
            r = run_raw(argv, ctx.workspace, ctx.log_dir / "image_promote.log")
            if not r.ok:
                raise DeployError(f"{argv[1]} failed: {r.tail[-300:]}", r.log_path)
        return prod

    def push_image(self, ctx: DeployContext, local_tag: str) -> str:
        uri = self._repo_uri(ctx, f"{ctx.slug}-staging")
        image = f"{uri}:{ctx.image_tag}"
        self._docker_login(ctx, uri)
        for argv in (["docker", "tag", local_tag, image], ["docker", "push", image]):
            r = run_raw(argv, ctx.workspace, ctx.log_dir / "image_push.log")
            if not r.ok:
                raise DeployError(f"{argv[1]} failed: {r.tail[-300:]}", r.log_path)
        return image

    def _service_arn(self, ctx, name: str) -> str | None:
        data = self._json(ctx, ["apprunner", "list-services"], "deploy.log")
        return next((s["ServiceArn"] for s in data.get("ServiceSummaryList", []) if s["ServiceName"] == name), None)

    def _source(self, ctx, image: str, role_arn: str) -> str:
        env_vars = {k[8:]: v for k, v in ctx.creds.items() if k.startswith("APP_ENV_")}
        return json.dumps({"ImageRepository": {"ImageIdentifier": image, "ImageRepositoryType": "ECR",
                           "ImageConfiguration": {"Port": str(ctx.port), "RuntimeEnvironmentVariables": env_vars}},
                           "AutoDeploymentsEnabled": False,
                           "AuthenticationConfiguration": {"AccessRoleArn": role_arn}})

    def _wait(self, ctx, arn: str, log: str, timeout_s: int = 1200) -> dict:
        end = time.time() + timeout_s
        while time.time() < end:
            svc = self._json(ctx, ["apprunner", "describe-service", "--service-arn", arn], log)["Service"]
            if svc["Status"] == "RUNNING":
                return svc
            if svc["Status"] in ("CREATE_FAILED", "DELETED"):
                raise DeployError(f"App Runner service status {svc['Status']}")
            time.sleep(15)
        raise DeployError("Timed out waiting for App Runner deployment")

    def deploy(self, ctx: DeployContext, image: str, environment: str) -> DeployResult:
        name = f"{ctx.slug}-{environment}"[:40]
        role_arn = self._json(ctx, ["iam", "get-role", "--role-name", ROLE], f"deploy_{environment}.log")["Role"]["Arn"]
        arn = self._service_arn(ctx, name)
        log = f"deploy_{environment}.log"
        if arn:   # App Runner keeps the old deployment serving until the new one is healthy
            self._wait(ctx, arn, log)
            self._aws(ctx, ["apprunner", "update-service", "--service-arn", arn,
                            "--source-configuration", self._source(ctx, image, role_arn)], log)
            time.sleep(10)
        else:
            scale = ctx.cfg.cd.scaling
            asc = self._json(ctx, ["apprunner", "create-auto-scaling-configuration", "--auto-scaling-configuration-name",
                                   f"{name}-asc"[:32], "--min-size", str(scale.get("min", 1)),
                                   "--max-size", str(scale.get("max", 3))], log)["AutoScalingConfiguration"]["AutoScalingConfigurationArn"]
            arn = self._json(ctx, ["apprunner", "create-service", "--service-name", name,
                                   "--source-configuration", self._source(ctx, image, role_arn),
                                   "--auto-scaling-configuration-arn", asc,
                                   "--health-check-configuration", json.dumps({"Protocol": "HTTP", "Path": ctx.cfg.hosting.health_path}),
                                   "--tags", *self._tags(ctx), f"Key=environment,Value={environment}"], log)["Service"]["ServiceArn"]
        svc = self._wait(ctx, arn, log)
        rev = {"revision": f"{name}@{ctx.version}", "image": image, "url": f"https://{svc['ServiceUrl']}", "arn": arn}
        self._record(ctx, environment, rev)
        return DeployResult(environment, rev["url"], rev["revision"], image)

    def _activate(self, ctx: DeployContext, environment: str, revision: dict) -> str:
        role_arn = self._json(ctx, ["iam", "get-role", "--role-name", ROLE], f"rollback_{environment}.log")["Role"]["Arn"]
        self._wait(ctx, revision["arn"], f"rollback_{environment}.log")
        self._aws(ctx, ["apprunner", "update-service", "--service-arn", revision["arn"],
                        "--source-configuration", self._source(ctx, revision["image"], role_arn)], f"rollback_{environment}.log")
        self._wait(ctx, revision["arn"], f"rollback_{environment}.log")
        return revision["url"]

    def destroy(self, ctx: DeployContext) -> list[dict]:
        removed = []
        for env in ctx.cfg.hosting.environments:
            arn = self._service_arn(ctx, f"{ctx.slug}-{env}"[:40])
            if arn:
                self._aws(ctx, ["apprunner", "delete-service", "--service-arn", arn], "destroy.log")
                removed.append({"type": "app_runner_service", "arn": arn})
        # production images are never deleted by the agent (section 7); only the staging repository is removed
        self._aws(ctx, ["ecr", "delete-repository", "--repository-name", f"{ctx.slug}-staging", "--force"], "destroy.log", check=False)
        return removed + [{"type": "ecr_repository", "name": f"{ctx.slug}-staging"}]
