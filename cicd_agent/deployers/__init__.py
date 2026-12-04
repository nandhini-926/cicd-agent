"""Deployer registry. The workflow only calls get_deployer(provider); no provider is hardcoded.
To add a provider, write one Deployer subclass and register it here."""
from .base import DeployContext, DeployError, Deployer, DeployResult, HealthResult, ProvisionResult
from .aws import AWSDeployer
from .azure import AzureDeployer
from .docker_local import DockerDeployer
from .gcp import GCPDeployer
from .mock import MockDeployer

DEPLOYERS: dict[str, type[Deployer]] = {
    "docker": DockerDeployer,
    "azure": AzureDeployer,
    "aws": AWSDeployer,
    "gcp": GCPDeployer,
    "mock": MockDeployer,
}

DEFAULT_PROVIDER = "azure"     # section 6: Azure Container Apps + ACR when the client has no preference


def get_deployer(provider: str | None) -> Deployer:
    provider = provider or DEFAULT_PROVIDER
    if provider not in DEPLOYERS:
        raise DeployError(f"Hosting provider '{provider}' has no deployer yet.",
                          client_action=f"Choose one of: {', '.join(p for p in DEPLOYERS if p != 'mock')}, "
                                        "or ask the platform team to add a deployer for this provider.")
    return DEPLOYERS[provider]()


__all__ = ["DEPLOYERS", "get_deployer", "DeployContext", "DeployError", "Deployer", "DeployResult",
           "HealthResult", "ProvisionResult"]
