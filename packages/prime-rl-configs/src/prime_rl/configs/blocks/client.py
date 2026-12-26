from collections.abc import Sequence

from pydantic import Field
from verifiers.v1.configs.client import BaseClientConfig

from prime_rl.configs.base import BaseConfig


class DynamoConfig(BaseConfig):
    """Dynamo worker discovery for the inference admin plane."""

    enabled: bool = True
    """Enable Dynamo worker discovery for the inference admin plane."""

    discovery_url: str | None = Field(default=None, min_length=1, max_length=2048)
    """Dynamo frontend URL used to discover inference workers for RL control (None = the client's
    ``base_url`` with its port plus one)."""


ADMIN_TOKEN_HEADER = "X-Prime-Admin-Token"


class ClientConfig(BaseClientConfig):
    """Client of an inference pool behind an OpenAI-compatible endpoint, with the startup check and the admin
    plane."""

    wait_for_ready_timeout: int = 3600
    """Seconds to wait at startup for the inference pool to become ready."""

    skip_model_check: bool = False
    """Skip checking that the model is available in the inference pool. Useful for external APIs or keys that do not expose ``/models``."""

    admin_base_url: list[str] | None = None
    """Separate base URLs for admin operations (weight updates, health checks). When set, admin clients bypass routers and hit each server directly — used in multi-replica or disaggregated P/D deployments where the router must not handle admin traffic."""

    admin_token_var: str | None = None
    """Name of the environment variable holding the admin token of the inference servers. When it is set and non-empty, engine admin requests carry it in the ``X-Prime-Admin-Token`` header."""


class VLLMClientConfig(ClientConfig):
    """Client defaults for the live inference deployment managed by training."""

    base_url: str = "http://localhost:8000/v1"
    """Base URL of the inference pool's OpenAI-compatible API."""

    api_key_var: str = "VLLM_API_KEY"
    """Name of the environment variable holding the API key."""

    admin_token_var: str | None = "PRIME_RL_ADMIN_TOKEN"
    """Name of the environment variable holding the admin token of the inference servers. When it is set and non-empty, engine admin requests carry it in the ``X-Prime-Admin-Token`` header."""


class PolicyClientConfig(VLLMClientConfig):
    """Client of the policy deployment the orchestrator drives (weight updates, admin plane)."""

    dynamo: DynamoConfig | None = None
    """Dynamo RL worker-discovery configuration."""


def has_default_base_url(client: BaseClientConfig) -> bool:
    """Whether ``client`` keeps its class's default ``base_url``, which a launcher replaces with the URL of the
    server it starts. A resolved config holds the default too, so it re-parses to the same URL."""
    return client.base_url == type(client).model_fields["base_url"].default


def reject_derived_endpoints(
    client: ClientConfig, roles: Sequence[str] | None, client_path: str, roles_path: str
) -> None:
    """Reject the endpoints that a user set while the run starts its own inference: its processes derive the URLs
    of ``client`` and the P/D ``roles`` of its admin URLs from the run's hosts (``PRL_HOSTS``). The paths name
    the fields in the error."""
    hand_set = [
        name
        for name, is_set in (
            (f"{client_path}.base_url", not has_default_base_url(client)),
            (f"{client_path}.admin_base_url", client.admin_base_url is not None),
            (roles_path, roles is not None),
        )
        if is_set
    ]
    if hand_set:
        raise ValueError(
            f"{', '.join(hand_set)} cannot be set with [inference]: the run starts the inference servers and its "
            "processes find them on their own. Remove these fields, or remove [inference] to use a server that "
            "the run does not start."
        )


def resolve_client_roles(num_clients: int, roles: Sequence[str | None] | None) -> list[str | None]:
    """Collapse uniform per-rank P/D role blocks when one admin client fronts all ranks of a pod."""
    if roles is None:
        return [None] * num_clients
    if len(roles) == num_clients:
        return list(roles)
    if num_clients > 0 and len(roles) % num_clients == 0:
        stride = len(roles) // num_clients
        collapsed: list[str | None] = []
        for start in range(0, len(roles), stride):
            chunk = roles[start : start + stride]
            if not all(role == chunk[0] for role in chunk):
                break
            collapsed.append(chunk[0])
        else:
            return collapsed
    raise ValueError(f"Got {len(roles)} inference metric role(s) for {num_clients} admin client(s)")
