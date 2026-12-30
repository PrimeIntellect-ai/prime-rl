import asyncio
from types import SimpleNamespace

import httpx

from prime_rl.configs.blocks.client import ClientConfig
from prime_rl.orchestrator.clients import AdminPlane
from prime_rl.orchestrator.orchestrator import Orchestrator


def test_progress_reports_the_engines_behind_the_router():
    engines = [{"url": "http://e0:8100", "role": "server"}, {"url": "http://e1:8100", "role": "server"}]
    orchestrator = Orchestrator.__new__(Orchestrator)
    orchestrator.admin_plane = AdminPlane(ClientConfig())
    orchestrator.admin_plane.client = httpx.AsyncClient(
        base_url="http://router:8000",
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json={"engines": engines})),
    )
    orchestrator.policy = SimpleNamespace(version=3)
    orchestrator.watcher = SimpleNamespace(updating_to=4, update_count=1, last_update_weights_time=1.234)
    asyncio.run(orchestrator.admin_plane.engines())

    assert orchestrator._inference_progress() == {
        "phase": "updating_weights",
        "weightVersion": 3,
        "enginesTotal": 2,
        "updatingTo": 4,
        "lastSyncSeconds": 1.23,
    }
