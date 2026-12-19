import asyncio
import inspect
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, create_autospec, patch

import httpx
import pytest
from verifiers.v1.configs.client import EvalClientConfig

from prime_rl.configs.blocks.client import ADMIN_TOKEN_HEADER, ClientConfig, VLLMClientConfig
from prime_rl.orchestrator.clients import (
    AdminPlane,
    InferenceClient,
    _is_retryable_lora_error,
    _pause_engines,
    _post_all,
    check_health,
    load_lora_adapter,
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


def test_is_retryable_lora_error_returns_false_for_400():
    response = MagicMock()
    response.status_code = 400
    error = httpx.HTTPStatusError("Bad request", request=MagicMock(), response=response)
    assert _is_retryable_lora_error(error) is False


def test_is_retryable_lora_error_returns_false_for_non_http_error():
    assert _is_retryable_lora_error(ValueError("some error")) is False


def test_load_lora_adapter_succeeds_on_first_attempt():
    mock_client = AsyncMock()
    admin_plane = MagicMock(clients=[mock_client])
    mock_response = MagicMock()
    mock_response.raise_for_status = MagicMock()
    mock_client.post.return_value = mock_response

    asyncio.run(load_lora_adapter(admin_plane, "test-lora", Path("/test/path"), 3))

    mock_client.post.assert_called_once_with(
        "/load_lora_adapter",
        json={"lora_name": "test-lora", "lora_path": "/test/path"},
        params={"weight_version": 3},
        timeout=httpx.Timeout(connect=10.0, read=30.0, write=60.0, pool=10.0),
    )


def test_admin_plane_initializes_nccl():
    from prime_rl.inference.vllm.worker.nccl import NCCLWeightUpdateWorker

    admin_plane = AdminPlane(ClientConfig())
    client = AsyncMock()
    response = MagicMock()
    response.raise_for_status.return_value = None
    client.post.return_value = response
    admin_plane.clients = [client]

    asyncio.run(
        admin_plane.initialize_nccl(
            host="trainer",
            port=29501,
            timeout=1200,
            inference_world_size=1,
        )
    )

    client.post.assert_awaited_once_with(
        "/init_broadcaster",
        json={
            "host": "trainer",
            "port": 29501,
            "rank_offset": 0,
            "inference_world_size": 1,
            "timeout": 1200,
        },
    )
    # /init_broadcaster passes the body to the worker extension as keyword arguments.
    inspect.signature(NCCLWeightUpdateWorker.init_broadcaster).bind(None, **client.post.await_args.kwargs["json"])
    asyncio.run(admin_plane.aclose())


def test_admin_plane_initializes_modelexpress_without_the_inference_layout():
    from prime_rl.inference.vllm.worker.modelexpress import ModelExpressWeightUpdateWorker

    admin_plane = AdminPlane(ClientConfig())
    admin_plane.clients = [AsyncMock(), AsyncMock()]
    for client in admin_plane.clients:
        client.post.return_value = MagicMock()

    asyncio.run(
        admin_plane.initialize_modelexpress("trainer", 8001, 1200, staging_buffer_bytes=None, staging_buffers_count=2)
    )

    # Every engine gets the same request: each worker derives its own MX id.
    payloads = [client.post.await_args.kwargs["json"] for client in admin_plane.clients]
    assert (
        payloads[0]
        == payloads[1]
        == {
            "host": "trainer",
            "port": 8001,
            "timeout": 1200,
            "session_id": payloads[0]["session_id"],
            "staging_buffer_bytes": None,
            "staging_buffers_count": 2,
        }
    )
    # /init_broadcaster passes the body to the worker extension as keyword arguments.
    inspect.signature(ModelExpressWeightUpdateWorker.init_broadcaster).bind(None, **payloads[0])
    asyncio.run(admin_plane.aclose())


def test_admin_plane_sends_the_admin_token_to_engines_only(monkeypatch):
    monkeypatch.setenv("PRIME_RL_ADMIN_TOKEN", "secret")
    config = VLLMClientConfig(base_url="http://router:8000/v1", admin_base_url=["http://engine:8100/v1"])
    admin_plane = AdminPlane(config)

    assert [client.headers.get(ADMIN_TOKEN_HEADER) for client in admin_plane.clients] == ["secret"]
    assert [client.headers.get(ADMIN_TOKEN_HEADER) for client in admin_plane._router_clients] == [None]
    asyncio.run(admin_plane.aclose())


def test_update_draft_weights_fails_fast_on_a_failed_load():
    admin_plane = AdminPlane(ClientConfig())
    request = httpx.Request("POST", "http://engine/update_draft_weights")
    failed = MagicMock()
    failed.raise_for_status.side_effect = httpx.HTTPStatusError(
        "load failed", request=request, response=httpx.Response(500, request=request)
    )
    client = create_autospec(httpx.AsyncClient, instance=True)
    client.post.return_value = failed
    admin_plane.clients = [client]

    with pytest.raises(httpx.HTTPStatusError):
        asyncio.run(admin_plane.update_draft_weights(Path("/drafts/v2")))

    client.post.assert_awaited_once()
    assert client.post.await_args.args == ("/update_draft_weights",)
    assert client.post.await_args.kwargs["json"] == {"weight_dir": "/drafts/v2"}
    asyncio.run(admin_plane.aclose())


def test_modelexpress_update_swaps_the_draft_before_the_engines_resume():
    events = []

    async def post(path, **kwargs):
        events.append(path)
        return MagicMock()

    async def swap_draft():
        events.append("swap draft")

    client = create_autospec(httpx.AsyncClient, instance=True)
    client.post.side_effect = post
    admin_plane = AdminPlane(ClientConfig())
    admin_plane.clients = [client]
    admin_plane.after_transfer = swap_draft

    asyncio.run(admin_plane.update_modelexpress_weights(version_uid="v1", step=1))

    assert events == ["/pause", "/update_weights_from_modelexpress", "swap draft", "/resume"]
    asyncio.run(admin_plane.aclose())


def test_pause_engines_pauses_prefill_before_decode():
    events = []

    def engine(name):
        async def post(path, **kwargs):
            events.append(f"{name} start")
            await asyncio.sleep(0.01 if name == "prefill" else 0)
            events.append(f"{name} done")
            return MagicMock()

        return MagicMock(post=post)

    asyncio.run(_pause_engines([engine("decode"), engine("prefill")], step=1, roles=["decode", "prefill"]))

    assert events == ["prefill start", "prefill done", "decode start", "decode done"]


def test_resolve_client_roles_collapses_uniform_per_rank_roles_for_internal_dp():
    from prime_rl.orchestrator.inference_metrics import resolve_client_roles

    assert resolve_client_roles(3, ["prefill"] * 16 + ["decode"] * 8) == ["prefill", "prefill", "decode"]
    assert resolve_client_roles(4, ["prefill"] * 4 + ["decode"] * 4 + ["prefill"] * 4 + ["decode"] * 4) == [
        "prefill",
        "decode",
        "prefill",
        "decode",
    ]
    with pytest.raises(ValueError, match="inference metric role"):
        resolve_client_roles(2, ["prefill", "decode", "prefill", "decode"])
    with pytest.raises(ValueError, match="inference metric role"):
        resolve_client_roles(2, ["prefill", "prefill", "decode"])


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
        asyncio.run(check_health([client], interval=1, timeout=2))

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


def test_update_weights_does_not_call_resume_when_transfer_fails(monkeypatch):
    monkeypatch.setattr("prime_rl.orchestrator.clients.wait_exponential", lambda **_: lambda _: 0)
    calls: list[tuple[str, str]] = []

    def make_client(url: str, *, fail_update: bool = False):
        client = create_autospec(httpx.AsyncClient, instance=True)
        client.base_url = httpx.URL(url)

        async def post(path: str, **kwargs):
            calls.append((url, path))
            if fail_update and path == "/update_weights":
                request = httpx.Request("POST", f"{url}{path}")
                response = MagicMock()
                response.raise_for_status.side_effect = httpx.HTTPStatusError(
                    "OOM during reload", request=request, response=httpx.Response(500, request=request)
                )
                return response
            return MagicMock()

        client.post.side_effect = post
        return client

    admin_plane = AdminPlane(ClientConfig())
    admin_plane.clients = [
        make_client("http://engine-0:8000"),
        make_client("http://engine-1:8000", fail_update=True),
    ]

    with pytest.raises(httpx.HTTPStatusError, match="OOM during reload"):
        asyncio.run(admin_plane.update_weights(Path("/weights/step_1"), transport="filesystem", step=1))

    assert all(path != "/resume" for _, path in calls)
    asyncio.run(admin_plane.aclose())


def test_update_weights_does_not_call_resume_when_after_transfer_fails():
    calls: list[str] = []

    client = create_autospec(httpx.AsyncClient, instance=True)
    client.base_url = httpx.URL("http://engine-0:8000")

    async def post(path: str, **kwargs):
        calls.append(path)
        return MagicMock()

    async def fail_after_transfer():
        calls.append("after_transfer")
        raise RuntimeError("draft swap failed")

    client.post.side_effect = post
    admin_plane = AdminPlane(ClientConfig())
    admin_plane.clients = [client]
    admin_plane.after_transfer = fail_after_transfer

    with pytest.raises(RuntimeError, match="draft swap failed"):
        asyncio.run(admin_plane.update_weights(Path("/weights/step_2"), transport="filesystem", step=2))

    assert calls == ["/pause", "/update_weights", "after_transfer"]
    asyncio.run(admin_plane.aclose())


def test_post_all_logs_failing_engine_urls_and_raises_first_error(monkeypatch):
    monkeypatch.setattr("prime_rl.orchestrator.clients.wait_exponential", lambda **_: lambda _: 0)
    errors: list[str] = []
    monkeypatch.setattr("prime_rl.orchestrator.clients.get_logger", lambda: MagicMock(error=errors.append))
    settled: list[str] = []

    def make_client(url: str, exc: BaseException | None = None):
        client = create_autospec(httpx.AsyncClient, instance=True)
        client.base_url = httpx.URL(url)

        async def post(path: str, **kwargs):
            await asyncio.sleep(0)
            if exc is not None:
                raise exc
            settled.append(url)
            return MagicMock()

        client.post.side_effect = post
        return client

    bad_req = httpx.Request("POST", "http://engine-2:8000/update_weights")
    clients = [
        make_client("http://engine-0:8000"),
        make_client("http://engine-1:8000", httpx.ReadTimeout("read timed out")),
        make_client(
            "http://engine-2:8000",
            httpx.HTTPStatusError("bad request", request=bad_req, response=httpx.Response(400, request=bad_req)),
        ),
    ]

    with pytest.raises(httpx.ReadTimeout, match="read timed out"):
        asyncio.run(_post_all(clients, "/update_weights"))

    assert settled == ["http://engine-0:8000"]
    assert len(errors) == 2
    assert "http://engine-1:8000" in errors[0] and "ReadTimeout" in errors[0]
    assert "http://engine-2:8000" in errors[1] and "HTTPStatusError" in errors[1]
