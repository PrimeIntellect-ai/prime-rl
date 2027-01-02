import pytest
from fastapi.testclient import TestClient

from prime_rl.configs.components.orchestrator import ConcurrencyConfig
from prime_rl.eval.control import create_app
from prime_rl.orchestrator.concurrency import ConcurrencyController


@pytest.mark.parametrize("target", [True, False])
def test_boolean_target_leaves_concurrency_adaptive(target: bool) -> None:
    limits: list[int] = []
    config = ConcurrencyConfig(initial_inflight=32, min_inflight=8, max_inflight=64)
    controller = ConcurrencyController(config, fallback_cost=8192)
    controller.bind(set_limit=limits.append, get_inflight=lambda: 16)
    client = TestClient(create_app(controller))

    response = client.put("/v1/concurrency", json={"target": target})

    assert response.status_code == 422, response.text
    assert client.get("/v1/concurrency").json() == {"target": None, "cap": 32, "inflight": 16}
    assert limits == []
