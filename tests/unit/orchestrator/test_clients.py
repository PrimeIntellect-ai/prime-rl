import asyncio
import contextlib
import inspect
import json
from functools import partial
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from verifiers.v1.configs.client import EvalClientConfig

from prime_rl.configs.blocks.client import ADMIN_TOKEN_HEADER, ClientConfig, VLLMClientConfig
from prime_rl.orchestrator.clients import (
    AdminPlane,
    InferenceClient,
    _is_retryable_lora_error,
    check_health,
    setup_client,
)


def test_is_retryable_lora_error_returns_true_for_404():
    response = MagicMock()
    response.status_code = 404
    error = httpx.HTTPStatusError("Not found", request=MagicMock(), response=response)
    assert _is_retryable_lora_error(error) is True


def test_is_retryable_lora_error_returns_true_for_500():
    response = MagicMock()
    response.status_code = 500
    error = httpx.HTTPStatusError("Server error", request=MagicMock(), response=response)
    assert _is_retryable_lora_error(error) is True


@pytest.mark.parametrize("status", [502, 503, 504])
def test_is_retryable_lora_error_retries_engines_the_router_did_not_reach(status):
    response = MagicMock()
    response.status_code = status
    error = httpx.HTTPStatusError("Router error", request=MagicMock(), response=response)
    assert _is_retryable_lora_error(error) is True


def test_is_retryable_lora_error_returns_false_for_400():
    response = MagicMock()
    response.status_code = 400
    error = httpx.HTTPStatusError("Bad request", request=MagicMock(), response=response)
    assert _is_retryable_lora_error(error) is False


def test_is_retryable_lora_error_returns_false_for_non_http_error():
    assert _is_retryable_lora_error(ValueError("some error")) is False


ENGINES = [{"url": "http://p0:8100", "role": "prefill"}, {"url": "http://d0:8200", "role": "decode"}]


def server(version: str = "default", group_rank: int = 0, group_size: int = 1) -> dict:
    return {"weight_version": version, "group_rank": group_rank, "group_size": group_size}


def fake_router(
    admin_plane: AdminPlane,
    status: int = 200,
    body=None,
    statuses=None,
    servers=(server(), server()),
    engines=ENGINES,
) -> list[httpx.Request]:
    """Answer the admin plane's requests like a prl-router fronting ``engines``; return the requests it got.
    ``statuses`` gives each fan-out's per-engine statuses in turn, else every engine answers ``status``. ``servers``
    are the engines' answers to ``/weight_version``, None for one that is gone."""
    requests: list[httpx.Request] = []
    statuses = list(statuses or [])

    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/engines":
            return httpx.Response(200, json={"engines": engines})
        selected = request.headers.get("X-Prl-Engines")
        indices = [int(i) for i in selected.split(",")] if selected else range(len(engines))
        if request.url.path == "/admin/weight_version":
            results = [
                {"index": i, **engines[i], "status": 200 if servers[i] else 502, "elapsed_s": 0.5, "body": servers[i]}
                for i in indices
            ]
            return httpx.Response(200 if all(servers[i] for i in indices) else 502, json={"results": results})
        requests.append(request)
        engine_status = statuses.pop(0) if statuses else [status] * len(engines)
        results = [
            {"index": i, **engines[i], "status": engine_status[i], "elapsed_s": 0.5, "body": body} for i in indices
        ]
        failures = [result["status"] for result in results if result["status"] != 200]
        return httpx.Response(failures[0] if failures else 200, json={"results": results})

    admin_plane.client = httpx.AsyncClient(base_url="http://router:8000", transport=httpx.MockTransport(handle))
    return requests


def test_fanout_retries_only_the_engines_that_failed():
    admin_plane = AdminPlane(ClientConfig())
    requests = fake_router(admin_plane, statuses=[[200, 503], [None, 200]])

    results = asyncio.run(admin_plane.fanout("POST", "/update_weights", json={}))

    assert [result["status"] for result in results] == [200, 200]
    assert "X-Prl-Engines" not in requests[0].headers
    assert requests[1].headers["X-Prl-Engines"] == "1"
    assert requests[0].headers["X-Prl-Timeout-S"] == str(float(requests[0].extensions["timeout"]["read"] - 30.0))


def test_a_pause_waits_for_prefill_and_then_decode_engines():
    admin_plane = AdminPlane(ClientConfig())
    requests = fake_router(admin_plane)

    asyncio.run(admin_plane.fanout("POST", "/pause", timeout_s=300.0))

    assert requests[0].headers["X-Prl-Timeout-S"] == "300.0"
    assert requests[0].extensions["timeout"]["read"] > 2 * 300.0


def test_fanout_raises_on_a_failed_engine_unless_failures_are_allowed():
    admin_plane = AdminPlane(ClientConfig())
    fake_router(admin_plane, statuses=[[200, 400], [200, 502]])

    with pytest.raises(httpx.HTTPStatusError):
        asyncio.run(admin_plane.fanout("POST", "/pause"))
    results = asyncio.run(admin_plane.fanout("GET", "/metrics", allow_failures=True))
    assert [result["status"] for result in results] == [200, 502]


def test_load_lora_adapter_goes_through_the_router():
    admin_plane = AdminPlane(ClientConfig())
    requests = fake_router(admin_plane)

    asyncio.run(admin_plane.load_lora_adapter("test-lora", Path("/test/path"), 3))

    [request] = requests
    assert (request.method, request.url.path, request.url.params["weight_version"]) == (
        "POST",
        "/admin/load_lora_adapter",
        "3",
    )
    assert json.loads(request.content) == {"lora_name": "test-lora", "lora_path": "/test/path"}


def test_load_lora_adapter_retries_only_the_engines_without_the_adapter():
    admin_plane = AdminPlane(ClientConfig())
    requests = fake_router(admin_plane, statuses=[[200, 404], [None, 200]])

    asyncio.run(admin_plane.load_lora_adapter("test-lora", Path("/test/path"), 3))

    assert [request.headers.get("X-Prl-Engines") for request in requests] == [None, "1"]


@pytest.mark.parametrize(
    ("transport", "statuses", "attempts"),
    [
        ("modelexpress", [[200, 200], [200, 503], [200, 200]], 1),
        ("filesystem", [[200, 200], [200, 503], [None, 200], [200, 200]], 2),
    ],
)
def test_only_a_filesystem_weight_transfer_is_retried(transport, statuses, attempts):
    admin_plane = AdminPlane(ClientConfig())
    requests = fake_router(admin_plane, statuses=statuses)

    if transport == "modelexpress":
        with pytest.raises(httpx.HTTPStatusError) as error:
            asyncio.run(admin_plane.update_modelexpress_weights(version_uid="v1", step=1))
        assert error.value.response.status_code == 503
        assert [request.url.path for request in requests] == ["/admin/pause", "/admin/update_weights_from_modelexpress"]
    else:
        asyncio.run(admin_plane.update_weights(Path("/w"), step=1))
        assert [request.url.path for request in requests] == [
            "/admin/pause",
            *["/admin/update_weights"] * attempts,
            "/admin/resume",
        ]


def test_failed_transfer_reports_every_failed_engine_without_resuming():
    admin_plane = AdminPlane(ClientConfig())
    requests = fake_router(admin_plane, statuses=[[200, 200], [400, 504]])
    with patch("prime_rl.orchestrator.clients.get_logger") as logger, pytest.raises(httpx.HTTPStatusError) as error:
        asyncio.run(admin_plane.update_weights(Path("/w")))

    assert error.value.response.status_code == 400
    assert [request.url.path for request in requests] == ["/admin/pause", "/admin/update_weights"]
    errors = [call.args[0] for call in logger.return_value.error.call_args_list]
    assert len(errors) == 2
    assert ENGINES[0]["url"] in errors[0] and "400" in errors[0]
    assert ENGINES[1]["url"] in errors[1] and "504" in errors[1]


def test_update_weights_does_not_resume_when_draft_swap_fails():
    admin_plane = AdminPlane(ClientConfig())
    requests = fake_router(admin_plane)
    admin_plane.after_transfer = AsyncMock(side_effect=RuntimeError("draft swap failed"))
    with pytest.raises(RuntimeError, match="draft swap failed"):
        asyncio.run(admin_plane.update_weights(Path("/w")))
    assert [request.url.path for request in requests] == ["/admin/pause", "/admin/update_weights"]


APPLY_SECONDS = {"pause": 0.1, "transfer": 0.2, "resume": 0.3}


@pytest.mark.parametrize("applies", [True, False])
def test_a_sparse_update_of_disaggregated_engines_pauses_them_in_order_and_never_resumes_with_wrong_weights(applies):
    admin_plane = AdminPlane(ClientConfig())
    statuses = [[200, 200], [200, 200], [200, 200 if applies else 500], [200, 200]]
    requests = fake_router(admin_plane, statuses=statuses, body=APPLY_SECONDS)

    with contextlib.nullcontext() if applies else pytest.raises(httpx.HTTPStatusError):
        asyncio.run(admin_plane.update_sparse_weights(server_url="mx:8001", version_uid="v1", step=1))

    paths = ["pull_sparse_weights", "pause", "apply_sparse_weights", *["resume"] * applies]
    assert [request.url.path for request in requests] == [f"/admin/{path}" for path in paths]
    assert json.loads(requests[0].content) == {"server_url": "mx:8001", "version_uid": "v1", "weight_version": 1}
    assert json.loads(requests[2].content)["is_paused"] is True


def test_a_sparse_update_lets_every_other_engine_pause_on_its_own():
    admin_plane = AdminPlane(ClientConfig())
    engines = [{"url": f"http://s{i}:8000", "role": "server"} for i in range(2)]
    requests = fake_router(admin_plane, engines=engines, body=APPLY_SECONDS)

    asyncio.run(admin_plane.update_sparse_weights(server_url="mx:8001", version_uid="v1", step=1))

    assert [request.url.path for request in requests] == ["/admin/pull_sparse_weights", "/admin/apply_sparse_weights"]
    assert json.loads(requests[1].content)["is_paused"] is False
    assert admin_plane.update_times["pause"] == [0.1, 0.1]


def test_a_sparse_update_goes_on_without_lost_engines_and_can_reach_them_later():
    admin_plane = AdminPlane(ClientConfig())
    engines = [{"url": f"http://s{i}:8000", "role": "server"} for i in range(5)]
    # The first engine is gone, and so is one of the two servers of the last
    servers = [None, server(), server(), server(group_rank=0, group_size=2), None]
    requests = fake_router(
        admin_plane, engines=engines, servers=servers, statuses=[[None, 200, 502, None, None]], body=APPLY_SECONDS
    )
    update = partial(admin_plane.update_sparse_weights, server_url="mx:8001", version_uid="v1", step=1)

    asyncio.run(update())
    times = admin_plane.update_times
    asyncio.run(update(engines=[2]))

    pull, apply = "/admin/pull_sparse_weights", "/admin/apply_sparse_weights"
    assert [(request.url.path, request.headers["X-Prl-Engines"]) for request in requests] == [
        (pull, "1,2"),
        (apply, "1"),
        (pull, "2"),
        (apply, "2"),
    ]
    assert times["pull"] == [0.5] and admin_plane.update_times is times


def test_wait_for_ready_checks_the_model_on_every_engine():
    admin_plane = AdminPlane(ClientConfig())
    fake_router(admin_plane, body={"data": [{"id": "m"}]})
    asyncio.run(admin_plane.wait_for_ready("m"))
    with pytest.raises(ValueError, match="not found"):
        asyncio.run(admin_plane.wait_for_ready("other"))


def test_an_endpoint_without_a_router_is_one_engine():
    requests: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path == "/metrics":
            return httpx.Response(200, text="vllm:num_requests_running 3\n")
        return httpx.Response(404, json={"detail": "Not Found"})

    admin_plane = AdminPlane(ClientConfig())
    admin_plane.client = httpx.AsyncClient(base_url="http://vllm:8000", transport=httpx.MockTransport(handle))

    [result] = asyncio.run(admin_plane.fanout("GET", "/metrics", allow_failures=True))

    assert (result["status"], result["role"], result["body"]) == (200, "server", "vllm:num_requests_running 3\n")
    assert [request.url.path for request in requests] == ["/engines", "/metrics"]


@pytest.mark.parametrize("status", [401, 403, 429, 503])
def test_admin_plane_does_not_take_a_refusal_for_an_endpoint_without_a_router(status):
    answers = [httpx.Response(status), httpx.Response(200, json={"engines": ENGINES})]
    admin_plane = AdminPlane(ClientConfig())
    transport = httpx.MockTransport(lambda request: answers.pop(0))
    admin_plane.client = httpx.AsyncClient(base_url="http://router:8000", transport=transport)

    with pytest.raises(httpx.HTTPStatusError, match=f"{status}.*/engines"):
        asyncio.run(admin_plane.engines())
    assert asyncio.run(admin_plane.engines()) == ENGINES


def test_admin_plane_initializes_modelexpress_without_the_inference_layout():
    from prime_rl.inference.vllm.worker.modelexpress import ModelExpressWeightUpdateWorker

    admin_plane = AdminPlane(ClientConfig())
    requests = fake_router(admin_plane)

    asyncio.run(
        admin_plane.initialize_modelexpress("trainer", 8001, 1200, staging_buffer_bytes=None, staging_buffers_count=2)
    )

    # One body for every engine: each worker derives its own MX id.
    [request] = requests
    payload = json.loads(request.content)
    assert payload == {
        "host": "trainer",
        "port": 8001,
        "timeout": 1200,
        "session_id": payload["session_id"],
        "staging_buffer_bytes": None,
        "staging_buffers_count": 2,
    }
    # /init_broadcaster passes the body to the worker extension as keyword arguments.
    inspect.signature(ModelExpressWeightUpdateWorker.init_broadcaster).bind(None, **payload)


def test_only_the_admin_plane_sends_the_admin_token(monkeypatch):
    monkeypatch.setenv("PRIME_RL_ADMIN_TOKEN", "secret")
    config = VLLMClientConfig(base_url="http://router:8000/v1")
    admin_plane = AdminPlane(config)
    clients = InferenceClient(config, model_name="m", release_sessions=True)

    assert admin_plane.client.headers.get(ADMIN_TOKEN_HEADER) == "secret"
    assert str(admin_plane.client.base_url) == "http://router:8000"
    assert clients._session_client.headers.get(ADMIN_TOKEN_HEADER) is None
    asyncio.run(admin_plane.aclose())
    asyncio.run(clients.aclose())


def test_update_draft_weights_fails_fast_on_a_failed_load():
    admin_plane = AdminPlane(ClientConfig())
    requests = fake_router(admin_plane, status=500)

    with pytest.raises(httpx.HTTPStatusError):
        asyncio.run(admin_plane.update_draft_weights(Path("/drafts/v2")))

    [request] = requests
    assert request.url.path == "/admin/update_draft_weights"
    assert json.loads(request.content) == {"weight_dir": "/drafts/v2"}


def test_weight_update_pauses_transfers_and_resumes_every_engine():
    admin_plane = AdminPlane(ClientConfig())
    requests = fake_router(admin_plane)
    events: list[str] = []

    async def swap_draft():
        events.append("swap draft")

    admin_plane.after_transfer = swap_draft
    asyncio.run(admin_plane.update_modelexpress_weights(version_uid="v1", step=1))

    events = [request.url.path for request in requests[:2]] + events + [requests[2].url.path]
    assert events == ["/admin/pause", "/admin/update_weights_from_modelexpress", "swap draft", "/admin/resume"]
    assert requests[0].url.params["mode"] == "keep"
    assert admin_plane.update_times == {"pause": [0.5, 0.5], "transfer": [0.5, 0.5], "resume": [0.5, 0.5]}


@pytest.mark.parametrize("lost_at", ["/admin/pause", "/admin/update_weights_from_modelexpress", "/admin/resume"])
def test_a_weight_update_goes_on_without_an_engine_that_died(lost_at):
    phases = ["/admin/pause", "/admin/update_weights_from_modelexpress", "/admin/resume"]
    admin_plane = AdminPlane(ClientConfig())
    requests = fake_router(admin_plane, statuses=[[200, 502 if phase == lost_at else 200] for phase in phases])

    asyncio.run(admin_plane.update_modelexpress_weights(version_uid="v1", step=1))

    lost = phases.index(lost_at)
    assert [(request.url.path, request.headers.get("X-Prl-Engines")) for request in requests] == [
        (phase, "0,1" if index <= lost else "0") for index, phase in enumerate(phases)
    ]


@pytest.mark.parametrize("engines", [None, [1]], ids=["update", "rejoin"])
def test_a_modelexpress_update_first_initializes_the_engines_it_paused(engines):
    admin_plane = AdminPlane(ClientConfig())
    requests = fake_router(admin_plane, statuses=[[200, 502], [200, 200]])

    asyncio.run(admin_plane.initialize_modelexpress("trainer", 8001, 1200, None, 2))
    asyncio.run(admin_plane.update_modelexpress_weights(version_uid="v1", step=1, engines=engines))

    updated = "0,1" if engines is None else "1"
    assert [(request.url.path, request.headers.get("X-Prl-Engines")) for request in requests] == [
        ("/admin/init_broadcaster", None),
        ("/admin/pause", "0,1" if engines is None else "1"),
        ("/admin/init_broadcaster", updated),
        ("/admin/update_weights_from_modelexpress", updated),
        ("/admin/resume", updated),
    ]
    assert requests[0].content == requests[2].content


def test_a_draft_loads_on_the_engines_that_are_not_gone():
    admin_plane = AdminPlane(ClientConfig())
    fake_router(admin_plane, statuses=[[200, 502], [200, 502]], body={"results": [{"w": {"sha256": "a"}}]})

    asyncio.run(admin_plane.update_draft_weights(Path("/drafts/v2")))

    assert len(asyncio.run(admin_plane.draft_digests())) == 1


def test_a_weight_update_without_any_engine_left_completes():
    admin_plane = AdminPlane(ClientConfig())
    requests = fake_router(admin_plane, status=502)

    asyncio.run(admin_plane.update_modelexpress_weights(version_uid="v1", step=1))

    assert [request.url.path for request in requests] == ["/admin/pause"]


def test_a_lost_prefill_engine_does_not_keep_decode_from_pausing():
    admin_plane = AdminPlane(ClientConfig())
    requests = fake_router(admin_plane, statuses=[[502, 503], [None, 200]])

    results = asyncio.run(admin_plane.fanout("POST", "/pause", skip_lost=True))

    assert [result["index"] for result in results] == [1]
    assert requests[1].headers["X-Prl-Engines"] == "1"


@pytest.mark.parametrize(
    ("servers", "behind"),
    [
        ([server(), None], [0]),
        ([server(), server("3")], [0]),
        ([server("3"), server("3")], []),
        ([server(group_rank=0, group_size=2), None], []),
        ([None, server(group_rank=1, group_size=2)], []),
        ([server(group_rank=0, group_size=2), server(group_rank=1, group_size=2)], [0, 1]),
    ],
)
def test_engines_behind_are_those_that_are_back_with_another_version(servers, behind):
    admin_plane = AdminPlane(ClientConfig())
    fake_router(admin_plane, servers=servers)

    assert asyncio.run(admin_plane.engines_behind(3)) == behind


def test_a_weight_update_leaves_out_a_group_that_lost_a_server():
    admin_plane = AdminPlane(ClientConfig())
    requests = fake_router(admin_plane, servers=[server(group_rank=0, group_size=2), None])

    asyncio.run(admin_plane.update_modelexpress_weights(version_uid="v1", step=1))

    assert requests == []


def test_an_unreachable_router_reports_no_engines_behind():
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    admin_plane = AdminPlane(ClientConfig())
    admin_plane.client = httpx.AsyncClient(base_url="http://router:8000", transport=httpx.MockTransport(refuse))

    assert asyncio.run(admin_plane.engines_behind(3)) == []


def test_draft_digests_hash_every_worker_of_every_engine():
    admin_plane = AdminPlane(ClientConfig())
    workers = [{"draft.w": {"sha256": "a"}}, {"draft.w": {"sha256": "a"}}]
    fake_router(admin_plane, body={"results": workers})

    digests = asyncio.run(admin_plane.draft_digests())

    assert len(digests) == 4 and len(set(digests)) == 1


def test_setup_client_creates_renderer_client():
    from renderers import Qwen3VLRendererConfig

    client_config = ClientConfig(
        base_url="http://worker-a:8000/v1",
        api_key_var="PRIME_API_KEY",
        headers={"X-Test": "test"},
        headers_from_env={"X-Token": "PROVIDER_TOKEN"},
        timeout={"read": 12},
    )

    renderer_settings = Qwen3VLRendererConfig()
    client = setup_client(
        client_config,
        client_type="renderer",
        renderer_config=renderer_settings,
    )

    assert client.type == "train"
    assert client.renderer == renderer_settings
    assert client.renderer_model_name is None
    assert client.base_url == "http://worker-a:8000/v1"
    assert "X-data-parallel-rank" not in client.headers
    assert client.headers["X-Test"] == "test"
    assert client.headers_from_env == {"X-Token": "PROVIDER_TOKEN"}
    assert client.timeout.read == 12


def test_check_health_retries_non_success_status():
    client = AsyncMock()
    unavailable = httpx.Response(503, request=httpx.Request("GET", "http://worker/health"))
    healthy = httpx.Response(200, request=httpx.Request("GET", "http://worker/health"))
    client.get.side_effect = [unavailable, healthy]
    client.base_url = httpx.URL("http://worker")

    with patch("prime_rl.orchestrator.clients.asyncio.sleep", new=AsyncMock()):
        asyncio.run(check_health(client, interval=1, timeout=2))

    assert client.get.await_count == 2


def test_setup_client_assigns_renderer_model_name():
    from renderers import Qwen3VLRendererConfig

    client_config = ClientConfig(
        base_url="http://worker-a:8000/v1",
        api_key_var="PRIME_API_KEY",
    )

    client = setup_client(
        client_config,
        client_type="renderer",
        renderer_config=Qwen3VLRendererConfig(),
        renderer_model_name="Qwen/Qwen3-VL-4B-Instruct",
    )

    assert client.renderer_model_name == "Qwen/Qwen3-VL-4B-Instruct"


def test_setup_client_preserves_chat_client_defaults():
    client_config = ClientConfig(
        base_url="http://worker-a:8000/v1",
        api_key_var="PRIME_API_KEY",
    )

    client = setup_client(client_config)

    assert client == EvalClientConfig(
        api_key_var="PRIME_API_KEY",
        base_url="http://worker-a:8000/v1",
        headers={},
        cache_retention="long",
    )


@pytest.mark.parametrize(
    ("train_client_type", "renderer_model_name", "expected_renderer_model_name"),
    [
        ("renderer", "/tmp/cache/step_5", "/tmp/cache/step_5"),
        ("renderer", None, "s3://bucket/run/step_5"),
        ("openai_chat_completions", "/tmp/cache/step_5", None),
    ],
)
def test_inference_client_keeps_model_name_and_passes_renderer_model_name(
    monkeypatch,
    train_client_type: str,
    renderer_model_name: str | None,
    expected_renderer_model_name: str | None,
):
    calls: list[dict] = []

    def fake_setup_client(client_config, **kwargs):
        calls.append(kwargs)
        return MagicMock()

    monkeypatch.setattr("prime_rl.orchestrator.clients.setup_client", fake_setup_client)
    client_config = ClientConfig(base_url="http://localhost:8000/v1")

    client = InferenceClient(
        client_config,
        model_name="s3://bucket/run/step_5",
        train_client_type=train_client_type,
        renderer_model_name=renderer_model_name,
    )

    assert client.model_name == "s3://bucket/run/step_5"
    assert calls[0]["client_type"] == train_client_type
    assert calls[0]["renderer_model_name"] == expected_renderer_model_name
