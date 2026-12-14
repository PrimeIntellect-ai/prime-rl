from verifiers.v1.configs.client import BaseClientConfig

ADMIN_TOKEN_HEADER = "X-Prime-Admin-Token"


class ClientConfig(BaseClientConfig):
    """Client of an inference pool behind an OpenAI-compatible endpoint, with the startup check and the admin
    plane."""

    wait_for_ready_timeout: int = 3600
    """Seconds to wait at startup for the inference pool to become ready."""

    skip_model_check: bool = False
    """Skip checking that the model is available in the inference pool. Useful for external APIs or keys that do not expose ``/models``."""

    admin_token_var: str | None = None
    """Name of the environment variable holding the admin token of the inference servers. When it is set and non-empty, admin requests carry it in the ``X-Prime-Admin-Token`` header, which the router forwards to the engines."""


class VLLMClientConfig(ClientConfig):
    """Client defaults for the live inference deployment managed by training."""

    base_url: str = "http://localhost:8000/v1"
    """Base URL of the inference pool's OpenAI-compatible API."""

    api_key_var: str = "VLLM_API_KEY"
    """Name of the environment variable holding the API key."""

    admin_token_var: str | None = "PRIME_RL_ADMIN_TOKEN"
    """Name of the environment variable holding the admin token of the inference servers. When it is set and non-empty, admin requests carry it in the ``X-Prime-Admin-Token`` header, which the router forwards to the engines."""


class PolicyClientConfig(VLLMClientConfig):
    """Client of the policy deployment the orchestrator drives through its router (weight updates, admin plane)."""


def has_default_base_url(client: BaseClientConfig) -> bool:
    """Whether ``client`` keeps its class's default ``base_url``, which a launcher replaces with the URL of the
    server it starts. A resolved config holds the default too, so it re-parses to the same URL."""
    return client.base_url == type(client).model_fields["base_url"].default
