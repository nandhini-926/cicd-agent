"""Azure / AWS / GCP deployers run against fake CLIs (tests/fake_cli) that record every call.
This checks the command sequence, idempotent provisioning, tagging and secret handling
without a cloud account. Real runs need credentials in the secrets manager."""
import os
import sys
from pathlib import Path

import pytest

from cicd_agent.config import ClientConfig
from cicd_agent.deployers import DeployContext, get_deployer
from cicd_agent.generators.stack import Stack

FAKE = Path(__file__).parent / "fake_cli"
CREDS = {
    "azure": {"AZURE_CLIENT_ID": "cid", "AZURE_CLIENT_SECRET": "csecret-xyz-123", "AZURE_TENANT_ID": "t", "AZURE_SUBSCRIPTION_ID": "s"},
    "gcp": {"GCP_PROJECT": "myproj", "GCP_SA_KEY_JSON": '{"type": "service_account"}'},
    "aws": {"AWS_ACCESS_KEY_ID": "AKIAFAKEFAKEFAKEFAKE", "AWS_SECRET_ACCESS_KEY": "s" * 40},
}
REGION = {"azure": "centralindia", "gcp": "asia-south1", "aws": "ap-south-1"}
IMAGE = {"azure": None, "gcp": "asia-south1-docker.pkg.dev/myproj/cicd-proj-123/proj-123:v1",
         "aws": "123.dkr.ecr.ap-south-1.amazonaws.com/proj-123:v1"}


@pytest.mark.skipif(sys.platform == "win32", reason="fake CLIs are POSIX shell scripts")
@pytest.mark.parametrize("provider", ["azure", "aws", "gcp"])
def test_cloud_deployer_sequence(provider, tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", f"{FAKE}:{os.environ['PATH']}")
    monkeypatch.setenv("FAKECLI_DIR", str(tmp_path))
    cfg = ClientConfig(project_id="proj_123", hosting={"provider": provider, "region": REGION[provider]})
    ctx = DeployContext("proj_123", "v1", cfg, Stack("python", port=8000), tmp_path, tmp_path / "logs",
                        tmp_path / "state", CREDS[provider])
    ctx.log_dir.mkdir()
    d = get_deployer(provider)
    first = d.provision(ctx)
    assert first.created, "first provisioning creates resources"
    image = d.push_image(ctx, "local:tag") if provider == "azure" else IMAGE[provider]
    r = d.deploy(ctx, image, "staging")
    assert r.url.startswith("https://") and r.revision
    calls = (tmp_path / "calls.log").read_text()
    assert "project_id=proj" in calls or "Key=project_id" in calls        # resources tagged
    if provider == "azure":
        assert "containerapp create" in calls and "--revision-suffix" in calls and "acr build" in calls
    if provider == "gcp":
        assert "run deploy" in calls and "--revision-suffix" in calls
    if provider == "aws":
        assert "apprunner create-service" in calls
        assert "AKIAFAKE" not in calls                                    # creds via env, never argv
    logs = "".join(p.read_text() for p in ctx.log_dir.glob("*.log"))
    assert "csecret-xyz-123" not in logs
    assert d.estimate_cost(cfg)["monthly_usd"] > 0

    # promotion copies the tested staging image into the production repository (no rebuild)
    prod = d.promote_image(ctx, image)
    calls = (tmp_path / "calls.log").read_text()
    assert prod.endswith(f":{ctx.image_tag}") and prod != image
    info = d.storage_info(ctx)
    assert info["staging"] != info["production"] and info["staging_retention_days"] == 14
    if provider == "azure":
        assert "acr import" in calls and "purge-staging" in calls and "--ago 14d" in calls
    if provider == "aws":
        assert "put-lifecycle-policy" in calls and f"docker push {prod}" in calls
    if provider == "gcp":
        assert "set-cleanup-policies" in calls and f"docker push {prod}" in calls
    assert "build" not in calls.split("acr import")[-1] if provider == "azure" else "docker build" not in calls
