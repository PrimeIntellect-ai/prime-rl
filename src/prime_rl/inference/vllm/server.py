import asyncio
import gc
import os
from argparse import Namespace

import uvloop
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from starlette.datastructures import State
from vllm.engine.protocol import EngineClient
from vllm.entrypoints.launchers.api_server.app_state import init_app_state
from vllm.entrypoints.launchers.cli_args import make_arg_parser, validate_parsed_serve_args
from vllm.entrypoints.openai.models.serving import OpenAIServingModels
from vllm.entrypoints.serve.engine.protocol import ErrorResponse
from vllm.entrypoints.serve.lora.protocol import LoadLoRAAdapterRequest
from vllm.logger import init_logger
from vllm.utils.argparse_utils import FlexibleArgumentParser

from prime_rl.configs.inference import InferenceConfig

logger = init_logger("vllm.entrypoints.launchers.api_server.entry")

# Create our own router for custom endpoints
router = APIRouter()


def engine_client(request: Request) -> EngineClient:
    return request.app.state.engine_client


def models(request: Request) -> OpenAIServingModels:
    return request.app.state.openai_serving_models


API_SERVER_GC_THRESHOLDS = (50_000, 20, 100)

WORKER_EXTENSION_CLS = {
    "nccl": "prime_rl.inference.vllm.worker.nccl.NCCLWeightUpdateWorker",
    "filesystem": "prime_rl.inference.vllm.worker.filesystem.FileSystemWeightUpdateWorker",
    "nixl": "prime_rl.inference.vllm.worker.nixl.NIXLWeightUpdateWorker",
    "modelexpress": "prime_rl.inference.vllm.worker.modelexpress.ModelExpressWeightUpdateWorker",
}


@router.post("/pause")
async def pause(request: Request):
    logger.debug("Received /pause request (mode=keep, clear_cache=False)")
    await engine_client(request).pause_generation(mode="keep", clear_cache=False)
    return {"status": "paused"}


@router.post("/resume")
async def resume(request: Request):
    await engine_client(request).resume_generation()
    return {"status": "resumed"}


def _weights_digest(worker):
    """DEBUG (exp/mx-bitexact): sha1 of every parameter, buffer and tensor attribute of the vLLM model."""
    import hashlib

    import torch

    model = worker.model_runner.model
    model = getattr(model, "runnable", model)
    digest = {}

    def add(name, tensor):
        data = tensor.detach().contiguous().view(-1).view(torch.uint8).cpu().numpy().tobytes()
        digest[name] = f"{tensor.dtype}:{tuple(tensor.shape)}:{hashlib.sha1(data).hexdigest()[:16]}"

    for name, tensor in model.named_parameters():
        add(name, tensor)
    for name, tensor in model.named_buffers():
        add("buffer:" + name, tensor)
    for module_name, module in model.named_modules():
        for attr, value in vars(module).items():
            if isinstance(value, torch.Tensor) and not attr.startswith("_"):
                add(f"attr:{module_name}.{attr}", value)
    return {"rank": worker.rank, "digest": digest}


async def _record_digest(request: Request, data: dict, transport: str, update) -> None:
    import json
    import os
    from pathlib import Path

    client = engine_client(request)
    before = await client.collective_rpc(_weights_digest)
    await update()
    after = await client.collective_rpc(_weights_digest)
    out = Path(os.environ["PRL_DIGEST_DIR"])
    out.mkdir(parents=True, exist_ok=True)
    port = request.url.port
    (out / f"{port}_v{data['weight_version']}_{transport}.json").write_text(json.dumps({"before": before, "after": after}))


@router.post("/update_weights")
async def update_weights(request: Request):
    data = await request.json()
    client = engine_client(request)
    await _record_digest(
        request,
        data,
        "filesystem",
        lambda: client.collective_rpc("update_weights_from_path", args=(data.get("weight_dir"),)),
    )
    # Label the tokens sampled from now on (``weight_versions`` spans on /inference/v1/generate).
    await client.update_weight_version(str(data["weight_version"]))
    return {"status": "ok"}


@router.post("/update_weights_from_modelexpress")
async def update_weights_from_modelexpress(request: Request):
    data = await request.json()
    client = engine_client(request)
    await _record_digest(
        request,
        data,
        "modelexpress",
        lambda: client.collective_rpc("update_weights_from_modelexpress", args=(data["version_uid"],)),
    )
    await client.update_weight_version(str(data["weight_version"]))
    return {"status": "ok"}


@router.post("/load_lora_adapter")
async def load_lora_adapter(lora_request: LoadLoRAAdapterRequest, raw_request: Request, weight_version: str):
    """Wrapper around vLLM's /v1/load_lora_adapter.

    prime-rl reloads a fixed-name adapter with fresh weights every step (the path
    changes per policy version; the name is constant — the model name every client
    sends. vLLM rejects an adapter named like a served base model, so with LoRA on
    the base model is served as ``<model>-base``; see ``InferenceConfig.to_namespace``.)
    vLLM's native loader rejects a same-name reload unless ``load_inplace=True``, so
    we force it here — that makes the worker re-read the new weights during
    ``add_lora``, reusing the existing ``lora_int_id``.

    We then reset the stored request's flag back to ``False``. ``load_inplace`` is
    a sticky field on the ``LoRARequest`` that ``_maybe_get_adapters`` hands to
    every generation request; left ``True`` it would force a disk reload on each
    scheduler step. The orchestrator awaits this endpoint before dispatching
    rollouts for the new version, so the reset always lands before generation.
    The reset runs regardless of success/error: vLLM only stores the adapter on
    success today, but resetting whatever is stored keeps us correct even if a
    future version were to leave a ``load_inplace=True`` request behind on error.
    """
    handler = models(raw_request)
    lora_request.load_inplace = True
    response = await handler.load_lora_adapter(lora_request)
    stored = handler.lora_requests.get(lora_request.lora_name)
    if stored is not None:
        stored.load_inplace = False
    if isinstance(response, ErrorResponse):
        return JSONResponse(content=response.model_dump(), status_code=response.error.code)
    await engine_client(raw_request).update_weight_version(weight_version)
    return {"status": "ok"}


@router.get("/liveness")
async def liveness(raw_request: Request):
    """Check that the engine event loop can service a no-op worker RPC."""
    try:
        await asyncio.wait_for(
            engine_client(raw_request).collective_rpc("liveness_probe"),
            timeout=raw_request.app.state.liveness_timeout_seconds,
        )
    except asyncio.TimeoutError:
        return JSONResponse({"status": "engine_unresponsive"}, status_code=503)
    return {"status": "ok"}


@router.post("/init_broadcaster")
async def init_broadcaster(request: Request):
    data = await request.json()
    host = data.get("host")
    port = data.get("port")
    timeout = data.get("timeout")
    rank_offset = data.get("rank_offset")
    inference_world_size = data.get("inference_world_size")
    session_id = data.get("session_id", "default")
    args = (host, port, rank_offset, inference_world_size, timeout, session_id)
    if "staging_buffer_bytes" in data:
        args += (data["staging_buffer_bytes"], data["staging_buffers_count"])
    await engine_client(request).collective_rpc("init_broadcaster", args=args)
    return {"status": "ok"}


async def custom_init_app_state(
    engine_client: EngineClient,
    state: State,
    args: Namespace,
    supported_tasks: tuple,
):
    """
    Modifies init_app_state:
    1. Call the original init_app_state to set up standard state, including
       vLLM 0.20's ``serving_tokens`` for ``/inference/v1/generate``.
    2. Replace ``serving_tokens`` with ``PrimeRlServingTokens`` so DP-rank
       routing and ``routed_experts`` export survive the migration off the
       legacy ``/v1/generate`` endpoint.
    """
    await init_app_state(engine_client, state, args, supported_tasks)

    state.liveness_timeout_seconds = args.liveness_timeout_seconds

    # A restarted server holds requests until the next weight update gives it the current policy
    if int(os.environ.get("PRL_RESTART_COUNT", "0")) > 0:
        logger.info("Restarted: holding requests until the next weight update")
        await engine_client.pause_generation(mode="keep", clear_cache=False)

    # Swap in our ServingTokens subclass for /inference/v1/generate so the
    # X-data-parallel-rank header and routed_experts response field — both
    # used by prime-RL's renderer / router-replay paths — keep working.
    if "generate" in supported_tasks and state.serving_tokens is not None:
        from prime_rl.inference.vllm.serving_tokens import PrimeRlServingTokens

        upstream = state.serving_tokens
        prime_serving = object.__new__(PrimeRlServingTokens)
        prime_serving.__dict__.update(upstream.__dict__)
        state.serving_tokens = prime_serving

    # Under RL load the API server holds millions of live objects, and CPython's
    # default thresholds rerun full collections over them every few seconds.
    # Move everything alive after startup out of GC and collect less often.
    gc.collect()
    gc.freeze()
    gc.set_threshold(*API_SERVER_GC_THRESHOLDS)


import vllm.entrypoints.launchers.api_server.entry
import vllm.v1.utils
from vllm.entrypoints.launchers.app import build_app as _original_build_app
from vllm.v1.utils import run_api_server_worker_proc as _original_run_api_server_worker_proc


def custom_build_app(args: Namespace, supported_tasks: tuple, model_config=None):
    """
    Wrap build_app to include our custom router.
    """
    app = _original_build_app(args, supported_tasks, model_config)
    app.include_router(router)
    return app


def custom_run_api_server_worker_proc(listen_address, sock, args, client_config=None, **uvicorn_kwargs) -> None:
    """
    Re-import our module in child processes so monkey patches (custom routes,
    custom init_app_state) are applied in multi-API-server mode.
    """
    import prime_rl.inference.vllm.server  # noqa: F401

    _original_run_api_server_worker_proc(listen_address, sock, args, client_config, **uvicorn_kwargs)


vllm.entrypoints.launchers.api_server.entry.init_app_state = custom_init_app_state
vllm.entrypoints.launchers.api_server.entry.build_app = custom_build_app
vllm.v1.utils.run_api_server_worker_proc = custom_run_api_server_worker_proc


# Adapted from vllm/entrypoints/cli/serve.py
# Only difference we do some config translation (i.e. pass populated namespace
# to `parse_args`) and additional arg validation
def server(config: InferenceConfig):
    from vllm.entrypoints.cli.serve import run_headless, run_multi_api_server
    from vllm.entrypoints.launchers.api_server.entry import run_server

    # Signal worker processes to disable LoRA on MoE layers when LoRA targets don't include experts
    lora_target_modules = config.vllm.lora_target_modules
    if lora_target_modules and not any("expert" in m for m in lora_target_modules):
        os.environ["PRIME_NO_MOE_LORA"] = "1"

    namespace = config.to_namespace()

    parser = FlexibleArgumentParser(description="vLLM OpenAI-Compatible RESTful API server.")
    parser = make_arg_parser(parser)
    args = parser.parse_args(args=[], namespace=namespace)
    assert args is not None
    validate_parsed_serve_args(args)

    # Set the worker extension class based on the broadcast backend
    args.worker_extension_cls = WORKER_EXTENSION_CLS[config.weight_broadcast.type]

    if args.headless or args.api_server_count < 1:
        run_headless(args)
    else:
        if args.api_server_count > 1:
            run_multi_api_server(args)
        else:
            # Single API server (this process).
            uvloop.run(run_server(args))
