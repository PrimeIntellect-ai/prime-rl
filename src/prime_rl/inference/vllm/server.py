import asyncio
import gc
import os
import time
from argparse import Namespace
from typing import Literal

import uvloop
from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request, status
from fastapi.responses import JSONResponse
from starlette.datastructures import State
from vllm.engine.protocol import EngineClient
from vllm.entrypoints.common.cli_args import make_arg_parser, validate_parsed_serve_args
from vllm.entrypoints.launchers.api_server.app_state import init_app_state
from vllm.entrypoints.openai.models.serving import OpenAIServingModels
from vllm.entrypoints.serve.engine.protocol import ErrorResponse
from vllm.entrypoints.serve.lora.protocol import LoadLoRAAdapterRequest
from vllm.logger import init_logger
from vllm.utils.argparse_utils import FlexibleArgumentParser

from prime_rl.configs.blocks.client import ADMIN_TOKEN_HEADER
from prime_rl.configs.components.engine import EngineConfig
from prime_rl.inference.server import setup_model_source
from prime_rl.inference.vllm.worker.adapter import ADAPTER_PATH
from prime_rl.utils.admin_token import admin_token_matches, digest_var, expected_admin_digest
from prime_rl.utils.specdec import check_draft_swap, local_draft_dir

logger = init_logger("vllm.entrypoints.launchers.api_server.entry")


def require_admin_token(request: Request) -> None:
    """Reject the request unless it carries the server's admin token. A server started without one accepts every request."""
    expected = request.app.state.admin_token_digest
    if expected is None:
        return
    if not admin_token_matches(request.headers.get(ADMIN_TOKEN_HEADER), expected):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Missing or invalid admin token")


# Routes that change engine state require the admin token; probes stay on the open router.
router = APIRouter()
admin_router = APIRouter(dependencies=[Depends(require_admin_token)])


def engine_client(request: Request) -> EngineClient:
    return request.app.state.engine_client


def models(request: Request) -> OpenAIServingModels:
    return request.app.state.openai_serving_models


API_SERVER_GC_THRESHOLDS = (50_000, 20, 100)

WORKER_EXTENSION_CLS = "prime_rl.inference.vllm.worker.modelexpress.ModelExpressWeightUpdateWorker"


async def on_every_worker(client: EngineClient, method: str, *args, **kwargs) -> list:
    # vLLM's public collective RPC discards all but the first DP engine's result.
    results = await client.engine_core.call_utility_all_async("collective_rpc", method, None, args, kwargs)
    return [worker for engine in results for worker in engine]


@admin_router.post("/pause")
async def pause(request: Request):
    logger.debug("Received /pause request (mode=keep, clear_cache=False)")
    await engine_client(request).pause_generation(mode="keep", clear_cache=False)
    return {"status": "paused"}


FAULTS = [
    # policy version, phase, engine nodes, how. Two engines of two nodes each: 0+1 and 2+3.
    (8, "serve", (3,), "server"),
    (30, "install", (0,), "server"),
    (55, "serve", (2,), "core"),
    (80, "install", (1,), "core"),
    (105, "serve", (0, 3), "server"),
    (130, "serve", (0,), "term"),
]


def inject_fault(step: int, phase: str) -> None:
    """TEST ONLY: end this server once per entry of ``FAULTS``, a moment into the phase."""
    import signal
    import threading
    from pathlib import Path

    import psutil

    from prime_rl.utils.wiring import Wiring

    node = Wiring.from_env().node_rank

    def end(how: str) -> None:
        if how == "server":
            os._exit(137)
        if how == "term":
            os.kill(os.getpid(), signal.SIGTERM)
        for child in psutil.Process().children(recursive=True):
            if "EngineCore" in child.name() or "EngineCore" in " ".join(child.cmdline()):
                child.kill()

    for version, when, nodes, how in FAULTS:
        if step < version or when != phase or node not in nodes:
            continue
        marker = Path("/data/engine-faults") / f"v{version}-{phase}-node{node}"
        marker.parent.mkdir(parents=True, exist_ok=True)
        try:
            marker.touch(exist_ok=False)
        except FileExistsError:
            continue
        logger.warning(f"FAULT: node {node} ends ({how}) at v{step} during {phase}")
        threading.Timer(0.2 if phase == "install" else 3.0, end, (how,)).start()
        return


@admin_router.post("/resume")
async def resume(request: Request):
    await engine_client(request).resume_generation()
    return {"status": "resumed"}


@admin_router.get("/weight_version")
async def weight_version(request: Request):
    """The policy version that the last weight update installed, "default" before the first one, and this server's
    place among the servers that only pause and resume together."""
    args = request.app.state.args
    grouped = args.data_parallel_rank is not None
    return {
        "weight_version": await engine_client(request).get_weight_version(),
        "group_rank": args.data_parallel_rank if grouped else 0,
        "group_size": args.data_parallel_size if grouped else 1,
    }


@admin_router.post("/update_weights_from_modelexpress")
async def update_weights_from_modelexpress(request: Request):
    data = await request.json()
    client = engine_client(request)
    inject_fault(int(data["weight_version"]), "install")
    await client.collective_rpc("update_weights_from_modelexpress", args=(data["version_uid"],))
    # Label the tokens sampled from now on (``weight_versions`` spans on /inference/v1/generate).
    await client.update_weight_version(str(data["weight_version"]))
    inject_fault(int(data["weight_version"]), "serve")
    return {"status": "ok"}


@admin_router.post("/weight_formats")
async def weight_formats(request: Request):
    """In which format this engine keeps the given checkpoint tensors (name to dtype and shape), "" for as they are. The
    ranks of a data parallel engine answer for themselves, without the experts that others hold."""
    tensors = (await request.json())["tensors"]
    formats = await on_every_worker(engine_client(request), "weight_formats", tensors)
    return {"formats": {name: kept for worker in formats for name, kept in worker.items()}}


@admin_router.post("/pull_sparse_weights")
async def pull_sparse_weights(request: Request):
    """Read what a version changed into this engine's memory, while it serves."""
    data = await request.json()
    client = engine_client(request)
    await on_every_worker(client, "start_sparse_pull", data["server_url"], data["version_uid"], data["weight_version"])
    while not all(await on_every_worker(client, "sparse_pull_done")):
        await asyncio.sleep(0.02)
    return {"status": "ok"}


@admin_router.post("/apply_sparse_weights")
async def apply_sparse_weights(request: Request):
    """Bring the engine to the version that it pulled last, in a pause unless ``is_paused`` says that it is in one. If
    this fails, the weights are wrong and the engine stays paused. Every server of a data parallel group must get the
    request: vLLM pauses and resumes a group only as a whole."""
    data = await request.json()
    client = engine_client(request)
    times = [time.perf_counter()]
    if not data["is_paused"]:
        # ``pause_generation`` would also sleep, only to return after the last outputs
        await client.engine_core.pause_generation_async(mode="keep", clear_cache=False)
    times.append(time.perf_counter())
    inject_fault(int(data["weight_version"]), "install")
    await on_every_worker(client, "apply_sparse_weights")
    await client.update_weight_version(str(data["weight_version"]))
    times.append(time.perf_counter())
    if not data["is_paused"]:
        await client.resume_generation()
    times.append(time.perf_counter())
    inject_fault(int(data["weight_version"]), "serve")
    pause, transfer, resume = (end - start for start, end in zip(times, times[1:]))
    return {"pause": pause, "transfer": transfer, "resume": resume}


@admin_router.post("/update_draft_weights")
async def update_draft_weights(request: Request):
    """Load a draft checkpoint from disk on every engine. Cached draft KV stays; the target verifies every token."""
    weight_dir = (await request.json())["weight_dir"]
    client = engine_client(request)
    speculative_config = client.vllm_config.speculative_config
    if speculative_config is None:
        raise HTTPException(status.HTTP_409_CONFLICT, "This server runs without speculative decoding")
    try:
        draft = local_draft_dir(weight_dir)
        check_draft_swap(local_draft_dir(speculative_config.model, speculative_config.revision), draft)
    except (OSError, ValueError) as error:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, str(error)) from error
    await client.collective_rpc("update_draft_weights", args=(str(draft),))
    return {"status": "ok"}


@admin_router.get("/weight_fingerprint/{target}")
async def weight_fingerprint(request: Request, target: Literal["model", "draft"], buffers: bool = False):
    return {
        "results": await on_every_worker(
            engine_client(request), "get_weight_fingerprint", target=target, buffers=buffers
        )
    }


@admin_router.post("/load_lora_adapter")
async def load_lora_adapter(request: Request):
    """Load a version of the policy's LoRA adapter. The workers read it from the trainer's memory while they serve, and
    vLLM then takes it from theirs, through the handler behind its /v1/load_lora_adapter (which ``drop_unused_routes``
    removes).

    Every version has the same name, the model name every client sends. (vLLM rejects an adapter named like a served base
    model, so with LoRA on the base model is served as ``<model>-base``; see ``EngineConfig.to_namespace``.) vLLM
    replaces an adapter only with ``load_inplace``. It drops the flag from the request that it keeps, so later
    generation requests do not load the adapter again.
    """
    data = await request.json()
    client = engine_client(request)
    await on_every_worker(client, "start_adapter_pull", data["server_url"], data["version_uid"])
    while not all(await on_every_worker(client, "adapter_pull_done")):
        await asyncio.sleep(0.02)
    path = f"{ADAPTER_PATH}{data['version_uid']}"
    adapter = LoadLoRAAdapterRequest(lora_name=data["lora_name"], lora_path=path, load_inplace=True)
    response = await models(request).load_lora_adapter(adapter)
    if isinstance(response, ErrorResponse):
        return JSONResponse(content=response.model_dump(), status_code=response.error.code)
    await client.update_weight_version(str(data["weight_version"]))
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


@admin_router.post("/init_broadcaster")
async def init_broadcaster(request: Request):
    # The body holds the keyword arguments of the loaded worker extension's `init_broadcaster`; each weight transport
    # takes its own.
    await engine_client(request).collective_rpc("init_broadcaster", kwargs=await request.json())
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
    state.admin_token_digest = expected_admin_digest(args.admin_token_var)
    if state.admin_token_digest is None:
        logger.warning(
            f"${args.admin_token_var} and ${digest_var(args.admin_token_var)} are not set: the admin routes (weight updates, pause/resume, "
            "broadcaster setup, LoRA loading) accept unauthenticated requests"
        )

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

# vLLM mounts SageMaker's hosting routes at the root path, outside the prefixes its API key
# guards: /invocations serves the same requests as /v1, and /adapters loads and unloads LoRA
# adapters. prime-rl uses neither.
SAGEMAKER_ROUTE_PATHS = frozenset({"/invocations", "/adapters", "/adapters/{adapter_name}"})

# vLLM mounts its own LoRA routes when VLLM_ALLOW_RUNTIME_LORA_UPDATING is set, as it is for
# LoRA runs. They sit behind vLLM's API key only when one is set, and the launchers set none.
# prime-rl loads adapters through its own /load_lora_adapter and never unloads them.
LORA_ROUTE_PATHS = frozenset({"/v1/load_lora_adapter", "/v1/unload_lora_adapter"})

LOST_ENGINE_MIDDLEWARE = "prime_rl.inference.lost_engine.LostEngineMiddleware"

UNUSED_ROUTE_PATHS = SAGEMAKER_ROUTE_PATHS | LORA_ROUTE_PATHS


def drop_unused_routes(app: FastAPI) -> None:
    app.router.routes[:] = [
        route for route in app.router.routes if getattr(route, "path", None) not in UNUSED_ROUTE_PATHS
    ]


def custom_build_app(args: Namespace, supported_tasks: tuple, model_config=None):
    """
    Wrap build_app to include our custom router and drop the vLLM routes prime-rl does not use.
    """
    args = Namespace(**{**vars(args), "middleware": [*args.middleware, LOST_ENGINE_MIDDLEWARE]})
    app = _original_build_app(args, supported_tasks, model_config)
    drop_unused_routes(app)
    app.include_router(router)
    app.include_router(admin_router)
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
def server(config: EngineConfig):
    from vllm.entrypoints.cli.serve import run_headless, run_multi_api_server
    from vllm.entrypoints.launchers.api_server.entry import run_server

    # Signal worker processes to disable LoRA on MoE layers when LoRA targets don't include experts
    lora_target_modules = config.vllm.lora_target_modules
    if lora_target_modules and not any("expert" in m for m in lora_target_modules):
        os.environ["PRIME_NO_MOE_LORA"] = "1"
    if config.starts_paused:
        os.environ["PRIME_STARTS_PAUSED"] = "1"

    token_var = config.server.admin_token_var
    if config.server.require_admin_token and expected_admin_digest(token_var) is None:
        raise ValueError(f"server.require_admin_token is set but neither ${token_var} nor ${digest_var(token_var)} is")

    setup_model_source(config)
    namespace = config.to_namespace()

    parser = FlexibleArgumentParser(description="vLLM OpenAI-Compatible RESTful API server.")
    parser = make_arg_parser(parser)
    args = parser.parse_args(args=[], namespace=namespace)
    assert args is not None
    validate_parsed_serve_args(args)

    args.worker_extension_cls = WORKER_EXTENSION_CLS

    if args.headless or args.api_server_count < 1:
        run_headless(args)
    else:
        if args.api_server_count > 1:
            run_multi_api_server(args)
        else:
            # Single API server (this process).
            # vLLM stops the engine before this server, so a request still open then can never finish.
            uvloop.run(run_server(args, timeout_graceful_shutdown=1))
