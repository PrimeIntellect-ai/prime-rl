from prime_rl.utils.config import BaseConfig


class ComponentConfig(BaseConfig):
    """Config of a component process (trainer, orchestrator, router, ...): resolved by an entrypoint, or by an
    external launcher such as a Kubernetes operator, and read by one process."""
