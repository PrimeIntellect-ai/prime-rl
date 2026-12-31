"""Verify trainer weight updates against independent vLLM cold loads of W0, W1 and W2."""

import argparse
import asyncio
import hashlib
import json
import math
import os
import random
import re
import signal
import socket
import sys
import sysconfig
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

import httpx

VERSIONS = (0, 1, 0, 2, 0)
OPTIMIZER_STEPS = 4
READY_TIMEOUT_S = 1800
PUBLISH_TIMEOUT_S = 60
ENGINE_IS_BACK = "engine_is_back"
"""The trainer keeps the version of ``--engine-restarts-at`` until this file exists: it may replace it at any time."""
TENSOR_FIELDS = ("dtype", "shape", "stride", "storage_offset", "hashed_shape", "device", "sha256")


# Below the ports that outgoing connections take: from 32768 on Linux, from 16000 in gVisor (Modal)
PORTS = range(10000, 16000)
PORTS_PER_CI_JOB = 256
_drawn_ports: set[int] = set()


def free_port_range(count: int = 1) -> int:
    """The first of ``count`` free consecutive ports.

    An engine binds its ports minutes after they are drawn, so a drawn port still looks free: no port is drawn twice,
    and CI jobs that share a machine (``TEST_PORT_OFFSET``) each have their own slice."""
    ports = PORTS
    if "TEST_PORT_OFFSET" in os.environ:
        job = int(os.environ["TEST_PORT_OFFSET"]) // 2 % (len(PORTS) // PORTS_PER_CI_JOB)
        ports = PORTS[job * PORTS_PER_CI_JOB :][:PORTS_PER_CI_JOB]
    while True:
        base = random.choice(ports[: len(ports) - count + 1])
        if not _drawn_ports.isdisjoint(range(base, base + count)):
            continue
        sockets = [socket.socket() for _ in range(count)]
        try:
            for offset, listener in enumerate(sockets):
                listener.bind(("", base + offset))
            _drawn_ports.update(range(base, base + count))
            return base
        except OSError:
            continue
        finally:
            for listener in sockets:
                listener.close()


def link_config_files(model_dir: Path, destination: Path) -> None:
    for path in model_dir.iterdir():
        if path.is_file() and path.suffix != ".safetensors" and not path.name.endswith(".index.json"):
            (destination / path.name).symlink_to(path)


def write_version(
    model_dir: Path, destination: Path, version: int, bf16_values: str | None = None, frozen: str | None = None
) -> None:
    """Perturb whole checkpoint tensors before loading or sharding them on either side.

    Tied embeddings share one perturbation. vLLM unties them when the checkpoint holds two different tensors.
    Tensors matching ``bf16_values`` keep their dtype, but hold only values that BF16 can represent. Those matching
    ``frozen`` keep their values.
    """
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    destination.mkdir()
    shards = sorted(model_dir.glob("*.safetensors"))
    if not shards:
        raise ValueError(f"No safetensors weights in {model_dir}")
    config = json.loads((model_dir / "config.json").read_text())
    tied = config.get("tie_word_embeddings") or config.get("text_config", {}).get("tie_word_embeddings")
    for path in model_dir.iterdir():
        if path.is_file() and path.suffix != ".safetensors":
            (destination / path.name).symlink_to(path)
    for shard in shards:
        with safe_open(shard, framework="pt") as source:
            tensors = {}
            for name in source.keys():
                tensor = source.get_tensor(name)
                is_frozen = frozen is not None and re.search(frozen, name)
                if tensor.is_floating_point() and tensor.numel() and not is_frozen:
                    is_embedding = name.endswith(("lm_head.weight", "embed_tokens.weight"))
                    source_name = "tied_embeddings" if tied and is_embedding else name
                    seed = hashlib.sha256(f"{version}:{source_name}".encode()).digest()[:8]
                    generator = torch.Generator().manual_seed(int.from_bytes(seed, "little"))
                    work = tensor.to(torch.float64 if tensor.dtype == torch.float64 else torch.float32)
                    noise = torch.randn(work.shape, generator=generator, dtype=work.dtype)
                    scale = work.square().mean().sqrt() * 0.1 + 0.01
                    perturbed = work + scale * noise
                    if bf16_values and re.search(bf16_values, name):
                        perturbed = perturbed.bfloat16()
                    tensor = perturbed.to(tensor.dtype)
                tensors[name] = tensor
            save_file(tensors, destination / shard.name, metadata=source.metadata())


def as_bytes(tensor):
    import torch

    return tensor.detach().contiguous().reshape(-1).view(torch.uint8)


def checkpoint_mismatches(model, model_dir: Path) -> dict:
    """Check that the trainer can round-trip the input checkpoint before an install."""
    import torch
    import torch.distributed as dist
    from safetensors import safe_open

    from prime_rl.trainer.lora import policy_state_dict
    from prime_rl.utils.weights import convert_state_dict_to_hf, gather_weights_parallel

    location = {}
    for path in sorted(model_dir.glob("*.safetensors")):
        with safe_open(path, framework="pt") as f:
            location.update(dict.fromkeys(f.keys(), path))
    ours = convert_state_dict_to_hf(model, gather_weights_parallel(model, policy_state_dict(model)))
    differ, cast = [], []
    for name, tensor in ours.items():
        if name not in location:
            continue
        with safe_open(location[name], framework="pt") as f:
            stored = f.get_tensor(name)
        if stored.dtype != tensor.dtype:
            cast.append(f"{name}: checkpoint {stored.dtype}, trainer {tensor.dtype}")
            stored = stored.to(tensor.dtype)
        if stored.shape != tensor.shape or not torch.equal(as_bytes(stored), as_bytes(tensor)):
            differ.append(name)
    gathered = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, (sorted(ours), differ, cast))
    produced = {name for names, _, _ in gathered for name in names}
    return {
        "compared": len(produced & set(location)),
        "differ": sorted(name for _, names, _ in gathered for name in names),
        "cast": sorted(name for _, _, names in gathered for name in names),
        "not_in_checkpoint": sorted(produced - set(location)),
        "not_published": sorted(set(location) - produced),
    }


def expected_wire_shards(model, fp32_pattern: str | None) -> dict:
    import torch
    from torch.distributed.tensor import DTensor
    from torch.distributed.tensor._utils import compute_local_shape_and_global_offset

    from prime_rl.trainer.lora import policy_state_dict
    from prime_rl.utils.weights import drop_frozen_ngram_tables

    keep_fp32 = re.compile(fp32_pattern).search if fp32_pattern is not None else model.keep_in_fp32_for_weight_transfer
    expected = {}
    for name, tensor in drop_frozen_ngram_tables(model, policy_state_dict(model)).items():
        if not tensor.numel():
            continue
        shape = tuple(tensor.shape)
        if isinstance(tensor, DTensor):
            local, offset = compute_local_shape_and_global_offset(shape, tensor.device_mesh, tensor.placements)
            if not math.prod(local):
                continue
        else:
            local, offset = shape, (0,) * len(shape)
        dtype = tensor.dtype
        if tensor.is_floating_point():
            dtype = torch.float32 if keep_fp32(name) else torch.bfloat16
        expected[name] = [str(dtype), dtype.itemsize, list(shape), [[list(offset), list(local)]]]
    return expected


def read_wire_shards(port: int, version_uid: str) -> list[dict]:
    """Read the advertised wire tensors from the MX control and trainer worker RPCs."""
    import grpc
    from modelexpress import auth
    from modelexpress_rl import refit_pb2, refit_pb2_grpc
    from modelexpress_rl.refit.reshard.rendezvous import unwrap_rendezvous_blob

    with auth.with_auth(grpc.insecure_channel(f"localhost:{port}")) as channel:
        service = refit_pb2_grpc.RefitServiceStub(channel)
        publications = service.ListWeightVersionShards(
            refit_pb2.ListWeightVersionShardsRequest(version_id=version_uid), timeout=30
        ).shards
    manifests = []
    for publication in publications:
        if publication.version_id != version_uid:
            raise RuntimeError(f"MX returned metadata for {publication.version_id} while checking {version_uid}")
        options = [("grpc.max_receive_message_length", 64 * 1024**2)]
        with grpc.insecure_channel(publication.metadata_endpoint, options=options) as channel:
            worker = refit_pb2_grpc.RefitWorkerServiceStub(channel)
            response = worker.GetTrainerShardMetadata(
                refit_pb2.GetTrainerShardMetadataRequest(metadata_digest=publication.stable_metadata_digest), timeout=30
            )
        if hashlib.sha256(response.metadata).hexdigest() != publication.stable_metadata_digest:
            raise RuntimeError(f"MX wire manifest digest mismatch on {publication.worker_id}")
        tensors = unwrap_rendezvous_blob(response.metadata, stable=True).tensors
        manifests.append(
            {
                tensor.name: [
                    tensor.dtype,
                    tensor.elsize,
                    list(tensor.full_shape),
                    sorted([list(shard.shard_offset), list(shard.shape)] for shard in tensor.shards),
                ]
                for tensor in tensors
            }
        )
    return manifests


def wire_mismatches(expected: list[dict], actual: list[dict]) -> dict:
    # Worker IDs are assigned by MX. Compare every announced copy, including replica multiplicity.
    expected_keys = Counter(json.dumps(shard, sort_keys=True) for shard in expected)
    actual_keys = Counter(json.dumps(shard, sort_keys=True) for shard in actual)
    missing = [json.loads(shard) for shard in (expected_keys - actual_keys).elements()]
    added = [json.loads(shard) for shard in (actual_keys - expected_keys).elements()]

    def by_name(shards):
        counts = defaultdict(Counter)
        for shard in shards:
            for name, entry in shard.items():
                counts[name][json.dumps(entry)] += 1
        return counts

    want, got = by_name(missing), by_name(added)
    return {
        "expected_workers": len(expected),
        "actual_workers": len(actual),
        "differ": sorted(name for name in want.keys() | got.keys() if want.get(name) != got.get(name)),
        "matches": any(expected) and not missing and not added,
    }


def set_adapters(model, version: int) -> None:
    """Give every LoRA adapter the values of a version, the same ones for any sharding."""
    import torch
    from torch.distributed.tensor import DTensor
    from torch.distributed.tensor._utils import compute_local_shape_and_global_offset

    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_A" not in name and "lora_B" not in name:
                continue
            seed = hashlib.sha256(f"{version}:{name}".encode()).digest()[:8]
            generator = torch.Generator().manual_seed(int.from_bytes(seed, "little"))
            values = 0.05 * torch.randn(tuple(param.shape), generator=generator)
            local = param
            if isinstance(param, DTensor):
                shape, offset = compute_local_shape_and_global_offset(
                    tuple(param.shape), param.device_mesh, param.placements
                )
                values = values[tuple(slice(start, start + size) for start, size in zip(offset, shape))]
                local = param.to_local()
            local.copy_(values)


def export_version(model, model_dir: str, path: Path, frozen: str | None) -> None:
    """Write the live weights as the filesystem transport sends them, for a cold load. It leaves out the tensors that
    match ``frozen``, so they come from the checkpoint in ``model_dir``."""
    import torch.distributed as dist
    from safetensors import safe_open

    from prime_rl.trainer.lora import policy_state_dict
    from prime_rl.trainer.world import get_world
    from prime_rl.utils.weights import convert_state_dict_to_hf, gather_weights_parallel, save_state_dict_parallel

    if get_world().is_master:
        path.mkdir()
        link_config_files(Path(model_dir), path)
    dist.barrier()
    state_dict = convert_state_dict_to_hf(model, gather_weights_parallel(model, policy_state_dict(model)))
    if get_world().is_master and frozen:
        for shard in Path(model_dir).glob("*.safetensors"):
            with safe_open(shard, framework="pt") as source:
                state_dict.update({name: source.get_tensor(name) for name in source.keys() if re.search(frozen, name)})
    save_state_dict_parallel(state_dict, path)
    dist.barrier()


def build_optimizer(model, config: dict, parallel_dims):
    from pydantic import TypeAdapter

    from prime_rl.configs.components.trainer.optim import OptimizerConfig
    from prime_rl.trainer.optim import setup_optimizer

    config = TypeAdapter(OptimizerConfig).validate_python({"weight_decay": 0, **config})
    optimizer, _ = setup_optimizer(config, list(model.named_parameters()), parallel_dims)
    return optimizer


def optimizer_step(model, optimizer, step: int, parallel_dims) -> None:
    """Train on random tokens, other ones on each rank. Context parallel ranks share a row."""
    import torch

    from prime_rl.trainer.model import forward
    from prime_rl.trainer.world import get_world
    from prime_rl.utils.cp import setup_cp_params, shard_for_cp

    cp = parallel_dims.cp
    generator = torch.Generator().manual_seed(1000 * step + get_world().rank // cp)
    vocab_size = model.config.get_text_config().vocab_size
    tokens = torch.randint(vocab_size, (1, 128), generator=generator).cuda()
    positions = torch.arange(128, device="cuda")[None]
    seq_lens = torch.tensor([128], device="cuda")
    labels = tokens.roll(-1, 1)
    if cp > 1:
        cp_rank = parallel_dims.world_mesh["cp"].get_local_rank()
        tokens, positions = setup_cp_params(tokens, positions, cp_rank, cp)
        labels = shard_for_cp(labels, cp_rank=cp_rank, cp_world_size=cp)
    loss = forward(model, tokens, positions, seq_lens=seq_lens, seq_lens_are_pre_shard=cp > 1, labels=labels)["loss"]
    (loss / 128).backward()
    optimizer.step()
    optimizer.zero_grad()


def align_replicas(model) -> None:
    """Copy the weights of the first HSDP replica to the others, and print which ones differed.

    Muon runs on every replica and can round differently. A checkpoint takes its layers from all replicas and an update
    comes from the first one, so without this they could differ although the update is right."""
    import torch.distributed as dist
    from torch.distributed.tensor import DTensor

    from prime_rl.trainer.models.layers.quantized_weights import master_tensor

    for name, param in model.named_parameters():
        for dim, placement in enumerate(param.placements if isinstance(param, DTensor) else ()):
            if not placement.is_replicate():
                continue
            group, local = param.device_mesh.get_group(dim), master_tensor(param).detach()
            first = local.clone()
            dist.broadcast(first, dist.get_global_rank(group, 0), group=group)
            if count := int((first != local).sum()):
                rank = dist.get_rank()
                print(f"Replicas drifted: {name} on rank {rank}, {count} of {local.numel()} values", flush=True)
            local.copy_(first)


def train(plan: dict) -> None:
    """One trainer rank under torchrun. Load each version into the same sharded model, or train it."""
    import torch.distributed as dist

    from prime_rl.configs.components.trainer.model import TrainerModelConfig
    from prime_rl.trainer.model import load_dcp_from_hf, setup_model
    from prime_rl.trainer.parallel_dims import get_parallel_dims, resolve_ep
    from prime_rl.trainer.utils import setup_torch_distributed
    from prime_rl.trainer.world import get_world
    from prime_rl.transports.weights.sender import setup_weight_sender
    from prime_rl.utils.cp import setup_context_parallel
    from prime_rl.utils.logger import setup_logger

    setup_logger("info")
    setup_torch_distributed()
    world = get_world()
    output_dir = Path(plan["output_dir"])
    has_lora = plan["base_model"] is not None
    # Sparse updates are of real optimizer steps, which write their checkpoints during the run
    is_trained = plan["staging"]["sparse"]
    start = plan["first_step"] if is_trained else 0
    checkpoints = plan["checkpoints"][start:]
    paths = [plan["base_model"]] if has_lora else checkpoints[: 1 if is_trained else None]
    configs = [TrainerModelConfig(name=path, **{"compile": None, "ac": None, **plan["model"]}) for path in paths]
    resolve_ep(configs[0])
    parallel_dims = get_parallel_dims(configs[0])
    model = setup_model(configs[0], parallel_dims)
    if parallel_dims.cp_enabled:
        setup_context_parallel(model, configs[0], parallel_dims)
    if plan["export"]:
        for version, path in enumerate(plan["checkpoints"]):
            set_adapters(model, version)
            export_version(model, plan["base_model"], Path(path), plan["frozen"])
        dist.barrier()
        dist.destroy_process_group()
        return
    if has_lora:
        set_adapters(model, 0)
    check = checkpoint_mismatches(model, Path(checkpoints[0]))
    if world.is_master:
        (output_dir / "trainer_checkpoint_check.json").write_text(json.dumps(check, indent=2))

    if plan["transport"] == "modelexpress":
        shards = [None] * world.world_size
        dist.all_gather_object(shards, expected_wire_shards(model, plan["wire_fp32"]))
        if world.is_master:
            (output_dir / "expected_wire.json").write_text(json.dumps(shards))
    if is_trained:
        optimizer = build_optimizer(model, {"type": "muon", "lr": 1e-6}, parallel_dims)
    sender = setup_weight_sender(output_dir, transport_config(plan), model_name=plan["served_model"])
    for step, version in list(enumerate(plan["steps"]))[plan["first_step"] :]:
        if has_lora:
            set_adapters(model, version)
        elif is_trained and step > start:
            sender.before_optimizer_step()
            optimizer_step(model, optimizer, step, parallel_dims)
            align_replicas(model)
            export_version(model, plan["model_dir"], Path(plan["checkpoints"][step]), plan["frozen"])
        elif step and not is_trained:
            load_dcp_from_hf(model, configs[version], materialize=False)
        if step == plan["dies_at"]:
            # The engine side has acknowledged the offer and knows the version, whose shards never come
            sender._trainer.publish_version = lambda version: os.kill(os.getpid(), signal.SIGKILL)
        sender.broadcast(model, step)
        while step == plan["engine_restarts_at"] and not (output_dir / ENGINE_IS_BACK).exists():
            time.sleep(0.2)
    sender.close()
    dist.barrier()
    dist.destroy_process_group()


def transport_config(plan: dict):
    from prime_rl.configs.blocks.weight_broadcast import (
        FileSystemWeightBroadcastConfig,
        ModelExpressWeightBroadcastConfig,
    )

    if plan["transport"] == "modelexpress":
        return ModelExpressWeightBroadcastConfig(
            host=plan["modelexpress_host"],
            port=plan["modelexpress_port"],
            metadata_port=plan["metadata_port"],
            manifest_port=plan["manifest_port"],
            inference_world_size=plan["inference_world_size"],
            timeout=plan["timeout"],
            **plan["staging"],
        )
    return FileSystemWeightBroadcastConfig(timeout=plan["timeout"])


async def watched(awaitable, processes, timeout: float):
    """Await, failing as soon as a launched process dies."""
    task = asyncio.ensure_future(awaitable)
    try:
        async with asyncio.timeout(timeout):
            while not task.done():
                if processes.error_queue:
                    raise RuntimeError(f"A process failed: {processes.error_queue[0]}")
                await asyncio.wait([task], timeout=1)
        return task.result()
    finally:
        if not task.done():
            task.cancel()


async def fingerprint(engine_url: str, expected_workers: int) -> dict:
    from prime_rl.configs.blocks.client import ADMIN_TOKEN_HEADER, VLLMClientConfig

    token = os.environ.get(VLLMClientConfig().admin_token_var)
    headers = {ADMIN_TOKEN_HEADER: token} if token else {}
    async with httpx.AsyncClient(timeout=600, headers=headers) as client:
        response = await client.get(f"{engine_url}/weight_fingerprint/model", params={"buffers": "true"})
        response.raise_for_status()
    workers = response.json()["results"]
    if len(workers) != expected_workers or any(not worker for worker in workers):
        raise RuntimeError(f"Expected {expected_workers} nonempty worker fingerprints, got {[len(w) for w in workers]}")
    if len(workers) == 1:
        return workers[0]
    return {f"worker{index}/{name}": entry for index, worker in enumerate(workers) for name, entry in worker.items()}


async def fingerprint_all(engines: list[dict]) -> dict:
    """The fingerprints of every engine's workers. The names of several engines' tensors start with the engine."""
    workers = await asyncio.gather(*(fingerprint(engine["url"], len(engine["gpus"])) for engine in engines))
    if len(workers) == 1:
        return workers[0]
    return {f"engine{index}/{name}": entry for index, engine in enumerate(workers) for name, entry in engine.items()}


async def probe_all(engines: list[dict], model: str) -> list[dict]:
    outputs = await asyncio.gather(*(probe(engine["url"], model, engine["dp"]) for engine in engines))
    return [output for engine in outputs for output in engine]


async def probe(engine_url: str, model: str, dp_size: int) -> list[dict]:
    """Greedy decode through each DP engine, including the single-token graph path."""
    api_key = os.environ.get("VLLM_API_KEY")
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    async with httpx.AsyncClient(timeout=120, headers=headers) as client:
        outputs = []
        for rank in range(dp_size):
            response = await client.post(
                f"{engine_url}/inference/v1/generate",
                headers={"X-data-parallel-rank": str(rank)},
                json={
                    "model": model,
                    "token_ids": [1, 2, 3, 4],
                    "sampling_params": {"max_tokens": 4, "temperature": 0, "ignore_eos": True, "logprobs": 2},
                },
            )
            response.raise_for_status()
            choice = response.json()["choices"][0]
            if len(choice["token_ids"]) != 4 or choice["logprobs"] is None:
                raise RuntimeError(f"Incomplete forward probe on DP rank {rank}")
            outputs.append({"token_ids": choice["token_ids"], "logprobs": choice["logprobs"]})
        return outputs


async def wait_healthy(engine_url: str) -> None:
    async with httpx.AsyncClient(timeout=5) as client:
        while True:
            try:
                if (await client.get(f"{engine_url}/health")).status_code == 200:
                    return
            except httpx.TransportError:
                pass
            await asyncio.sleep(2)


def start_trainer(plan: dict, processes, env: dict) -> list[str]:
    """Start the trainer's torchrun on each of its nodes. Returns the process names."""
    output_dir, hosts = Path(plan["output_dir"]), plan["trainer_hosts"]
    name = "exporter" if plan["export"] else "trainer_restarted" if plan["first_step"] else "trainer"
    plan_path = output_dir / f"{name}_plan.json"
    plan_path.write_text(json.dumps(plan, indent=2))
    rendezvous = [f"--master-addr={hosts[0] or 'localhost'}", f"--master-port={free_port_range()}"]
    ranks = len(plan["trainer_gpus"])
    names = []
    for index, host in enumerate(hosts):
        names.append(name if len(hosts) == 1 else f"{name}{index}")
        command = [
            plan["torchrun"],
            f"--nproc-per-node={ranks}",
            f"--nnodes={len(hosts)}",
            f"--node-rank={index}",
            *rendezvous,
            __file__,
            "--trainer",
            str(plan_path),
        ]
        command = on_host(plan, host, command, plan["trainer_gpus"])
        if plan["dies_at"] is not None:
            # ``restart_trainer`` checks how this one ends; any other exit code would stop the engines
            command = ["/bin/sh", "-c", '"$@" || true', "sh", *command]
        processes.start(names[-1], command, env=env, log_path=output_dir / "logs" / f"{names[-1]}.log")
    return names


def on_host(plan: dict, host: str | None, command: list[str], gpus: list[str], **env: object) -> list[str]:
    """The command on these GPUs, through the remote launcher for another host. ``env`` runs last because Slurm sets
    CUDA_VISIBLE_DEVICES in every step."""
    variables = [f"{name}={value}" for name, value in env.items()]
    prefix = [part.format(host=host) for part in plan["remote_launcher"].split()] if host else []
    return [*prefix, "/usr/bin/env", f"CUDA_VISIBLE_DEVICES={','.join(gpus)}", *variables, *command]


async def restart_trainer(plan: dict, processes, env: dict) -> None:
    """Start the trainer again, at the step it dies in, once it is dead."""
    from prime_rl.transports.weights.base import FINISHED_MARKER, VERSION_MARKER
    from prime_rl.utils.pathing import get_broadcast_dir, get_step_path

    dead = [name for name in processes.stop_events if name.startswith("trainer")]
    while not all(processes.stop_events[name].is_set() for name in dead):
        await asyncio.sleep(0.2)
    step_dir = get_step_path(get_broadcast_dir(Path(plan["output_dir"])), plan["dies_at"])
    if not (step_dir / VERSION_MARKER).exists() or (step_dir / FINISHED_MARKER).exists():
        raise RuntimeError(f"The trainer did not die in the broadcast of step {plan['dies_at']}")
    print(f"step {plan['dies_at']}: the trainer died in its broadcast, starting another one", flush=True)
    start_trainer({**plan, "first_step": plan["dies_at"], "dies_at": None}, processes, env)


async def kill_engine(processes, engine: dict) -> None:
    import psutil

    launcher = dict(zip(processes.stop_events, processes.processes))[engine["name"]]
    for process in psutil.Process(launcher.pid).children(recursive=True):
        process.kill()
    while not processes.stop_events[engine["name"]].is_set():
        await asyncio.sleep(0.2)


async def start_engine_again(plan: dict, processes, engine: dict, receiver, step: int) -> None:
    """Start a killed engine, which then holds W0, and move it onto the version that the others have."""
    name = f"{engine['name']}_restarted"
    processes.start(name, engine["command"], engine["env"], Path(plan["output_dir"]) / "logs" / f"{name}.log")
    await wait_healthy(engine["url"])
    await receiver.rejoin(step)
    (Path(plan["output_dir"]) / ENGINE_IS_BACK).touch()
    await probe(engine["url"], plan["served_model"], engine["dp"])


async def consume(plan: dict, processes, engines: list[dict], fingerprints: dict, probes: dict, wire: dict, env: dict):
    from prime_rl.components.router import router_binary
    from prime_rl.configs.blocks.client import VLLMClientConfig
    from prime_rl.orchestrator.clients import AdminPlane
    from prime_rl.transports.weights.receiver import setup_weight_receiver
    from prime_rl.utils.pathing import get_broadcast_dir

    timeout, output_dir = plan["timeout"], Path(plan["output_dir"])

    class AuditedAdminPlane(AdminPlane):
        async def update_modelexpress_weights(self, *, version_uid, step=0, on_paused=None, engines=None):
            expected = json.loads((output_dir / "expected_wire.json").read_text())
            # An engine needs only one replica of each shard, but this compares the shards of every trainer rank
            deadline = time.monotonic() + PUBLISH_TIMEOUT_S
            while True:
                actual = await asyncio.to_thread(read_wire_shards, plan["modelexpress_port"], version_uid)
                if len(actual) >= len(expected) or time.monotonic() >= deadline:
                    break
                await asyncio.sleep(0.2)
            wire[step] = wire_mismatches(expected, actual)
            if not wire[step]["matches"]:
                (output_dir / f"actual_wire_step_{step}.json").write_text(json.dumps(actual))
            await super().update_modelexpress_weights(
                version_uid=version_uid, step=step, on_paused=on_paused, engines=engines
            )

    ranks = len(plan["trainer_gpus"])
    plan["metadata_port"] = free_port_range(2 * ranks)
    plan["manifest_port"] = plan["metadata_port"] + ranks
    start_trainer(plan, processes, env)
    router_port, urls = free_port_range(), defaultdict(list)
    for engine in engines:
        urls[f"--{engine.get('role', 'worker')}-urls"].append(engine["url"])
    command = [router_binary(), "--host", "127.0.0.1", "--port", str(router_port)]
    for flag, values in urls.items():
        command += [flag, *values]
    processes.start("router", command, env=env, log_path=output_dir / "logs" / "router.log")
    admin_plane = AuditedAdminPlane(VLLMClientConfig(base_url=f"http://127.0.0.1:{router_port}/v1"))
    try:
        receiver = setup_weight_receiver(
            get_broadcast_dir(output_dir), transport_config(plan), admin_plane, plan["model_dir"]
        )
        await watched(admin_plane.wait_for_ready(plan["served_model"]), processes, timeout)
        await watched(receiver.initialize(), processes, timeout)
        fingerprints[-1] = await watched(fingerprint_all(engines), processes, timeout)
        for step in range(len(plan["steps"])):
            if step == plan["engine_restarts_at"]:
                await watched(kill_engine(processes, engines[0]), processes, timeout)
            install = receiver.sync_startup(step, timeout)
            if step == plan["dies_at"]:
                install = asyncio.gather(install, restart_trainer(plan, processes, env))
            await watched(install, processes, timeout)
            if step == plan["engine_restarts_at"]:
                again = start_engine_again(plan, processes, engines[0], receiver, step)
                await watched(again, processes, READY_TIMEOUT_S)
            fingerprints[step] = await watched(fingerprint_all(engines), processes, timeout)
            if plan["forward"]:
                probes[step] = await watched(probe_all(engines, plan["served_model"]), processes, timeout)
            print(f"step {step}: installed and fingerprinted", flush=True)
    finally:
        await admin_plane.aclose()


def storage_groups(tensors: dict) -> dict:
    groups = defaultdict(list)
    for name, entry in tensors.items():
        if entry["storage_ptr"] is not None:
            worker = name.rpartition("/")[0]
            groups[worker, entry["device"], entry["storage_ptr"]].append(name)
    return {name: sorted(group) for group in groups.values() for name in group if len(group) > 1}


def compare_tensors(reference: dict, actual: dict, ignore: re.Pattern | None, *, mx: bool) -> dict:
    wanted = {name: entry for name, entry in reference.items() if ignore is None or not ignore.search(name)}
    got = {name: entry for name, entry in actual.items() if ignore is None or not ignore.search(name)}
    common = sorted(wanted.keys() & got.keys())
    differences = {
        name: [field for field in TENSOR_FIELDS if wanted[name][field] != got[name][field]] for name in common
    }
    aliases_wanted, aliases_got = storage_groups(wanted), storage_groups(got)
    for name in common:
        before, after = wanted[name], got[name]
        # MX deliberately keeps non-floating checkpoint parameters as immutable buffers.
        if before["kind"] != after["kind"] and not (
            mx
            and before["kind"] == "parameter"
            and after["kind"] == "buffer"
            and not before["dtype"].startswith(("torch.float", "torch.bfloat"))
        ):
            differences[name].append("kind")
        if aliases_wanted.get(name) != aliases_got.get(name):
            differences[name].append("aliases")
    return {
        "compared": len(common),
        "missing": sorted(wanted.keys() - got.keys()),
        "added": sorted(got.keys() - wanted.keys()),
        "differ": {name: fields for name, fields in differences.items() if fields},
    }


def probe_is_finite(outputs) -> bool:
    """vLLM reports a logprob that is not finite as -9999."""
    if isinstance(outputs, dict):
        return all(probe_is_finite(value) for value in outputs.values())
    if isinstance(outputs, list):
        return all(probe_is_finite(value) for value in outputs)
    return not isinstance(outputs, float) or (math.isfinite(outputs) and outputs > -9999)


def probe_matches(reference, actual) -> bool:
    if isinstance(reference, float) and isinstance(actual, (float, int)):
        return math.isclose(reference, actual, rel_tol=0, abs_tol=1e-3)
    if isinstance(reference, list) and isinstance(actual, list):
        return len(reference) == len(actual) and all(probe_matches(x, y) for x, y in zip(reference, actual))
    if isinstance(reference, dict) and isinstance(actual, dict):
        return reference.keys() == actual.keys() and all(
            probe_matches(value, actual[key]) for key, value in reference.items()
        )
    return reference == actual


def compare(plan: dict, references: dict, installed: dict, probes: dict, wire: dict, ignore: re.Pattern | None) -> dict:
    results = {}
    for step, version in enumerate(plan["steps"]):
        if step not in installed or version not in references:
            continue
        current = installed[step]
        result = compare_tensors(
            references[version]["tensors"], current, ignore, mx=plan["transport"] == "modelexpress"
        )
        restart = plan["engine_restarts_at"]
        live = installed[-1 if restart is None or step < restart else restart]
        result["moved_parameters"] = sorted(
            name
            for name, entry in live.items()
            if entry["kind"] == "parameter"
            and name in current
            and (ignore is None or not ignore.search(name))
            and entry["data_ptr"] != current[name]["data_ptr"]
        )
        result.update(version=version, wire=wire.get(step))
        if plan["forward"]:
            result["forward_matches"] = step in probes and probe_matches(references[version]["forward"], probes[step])
            result["forward"] = {"reference": references[version]["forward"], "installed": probes.get(step)}
        results[step] = result
    return results


def failures(plan: dict, report: dict) -> list[str]:
    found = []
    if report["error"] is not None:
        found.append(report["error"])
    check = report["trainer_checkpoint_check"]
    if not check or not check["compared"]:
        found.append("No trainer checkpoint tensors were compared")
    elif check["differ"]:
        found.append(f"Trainer W0 differs from the checkpoint: {check['differ']}")
    if not report["reference_changes"]:
        found.append("The cold references do not have distinguishable versions")
    if report["full_reads"] != report["expected_full_reads"]:
        found.append(f"Engines read all weights of {report['full_reads']}, not {report['expected_full_reads']}")
    for step in range(len(plan["steps"])):
        result = report["steps"].get(step)
        if result is None:
            found.append(f"Step {step} was not compared")
            continue
        if not result["compared"]:
            found.append(f"Step {step} compared no tensors")
        for key in ("missing", "added", "differ", "moved_parameters"):
            if result[key]:
                found.append(f"Step {step} {key}: {result[key]}")
        is_full = plan["transport"] == "modelexpress" and not plan["staging"]["sparse"]
        if is_full and not (result["wire"] and result["wire"]["matches"]):
            found.append(f"Step {step} MX wire manifest differs: {result['wire']}")
        if plan["forward"]:
            if not result["forward_matches"]:
                found.append(f"Step {step} forward probe differs")
            for side, outputs in result["forward"].items():
                if not probe_is_finite(outputs):
                    found.append(f"Step {step} {side} forward probe is not finite")
    return found


def launch(args: argparse.Namespace, checkpoint_dir: Path) -> int:
    from prime_rl.entrypoints.modelexpress_server import start_modelexpress
    from prime_rl.utils.logger import setup_logger
    from prime_rl.utils.process import ProcessGroup
    from prime_rl.utils.rdma import rdma_net_devices
    from prime_rl.utils.startup import common_env
    from prime_rl.utils.startup import trainer_env as trainer_defaults
    from prime_rl.utils.wiring import Wiring

    setup_logger("info")
    output_dir, model_dir = args.output_dir.resolve(), args.model_dir.resolve()
    model = json.loads(args.model)
    has_lora = model.get("lora") is not None
    steps = tuple(range(OPTIMIZER_STEPS + 1)) if args.sparse else VERSIONS
    checkpoints = [checkpoint_dir / f"w{version}" for version in range(max(steps) + 1)]
    if not has_lora:
        checkpoints[0] = model_dir
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    visible = visible.split(",") if visible else None
    trainer_hosts = args.trainer_hosts.split(",") if args.trainer_hosts else [None]
    engines = [json.loads(engine) for engine in args.engine] or [
        {"gpus": args.inference_gpus, "vllm": json.loads(args.vllm)}
    ]

    def physical(gpus: str, host: str | None) -> list[str]:
        return [visible[int(gpu)] if visible and host is None else gpu for gpu in gpus.split(",")]

    trainer_gpus = physical(args.trainer_gpus, trainer_hosts[0])
    used = [(host, gpu) for host in trainer_hosts for gpu in trainer_gpus]
    for engine in engines:
        hosts = engine.setdefault("hosts", [None])
        engine["gpus"] = physical(engine["gpus"], hosts[0])
        used += [(host, gpu) for host in hosts for gpu in engine["gpus"]]
        num_gpus = len(hosts) * len(engine["gpus"])
        engine_args = engine["vllm"]
        engine["dp"] = dp = engine_args.get("data_parallel_size", 1)
        tp = engine_args.setdefault("tensor_parallel_size", num_gpus // dp)
        if dp * tp * engine_args.get("pipeline_parallel_size", 1) != num_gpus:
            raise ValueError("Inference TP × DP × PP must match the inference GPU count")
        if len(hosts) > 1:
            # As in a run: one API server per data parallel rank
            engine_args["data_parallel_size_local"] = dp // len(hosts)
            engine["config"] = {**engine.get("config", {}), "server_per_rank": True}
        engine_args.update(served_model_name=["mx-check"], enable_prefix_caching=False)
    if len(set(used)) != len(used):
        raise ValueError("The trainer and the engines must use distinct GPUs")
    is_remote = any(host is not None for host, _ in used)
    bin_dir = Path(sysconfig.get_path("scripts"))
    plan = {
        "model_dir": model_dir.as_posix(),
        "output_dir": output_dir.as_posix(),
        "checkpoints": [str(path) for path in checkpoints],
        "transport": args.transport,
        "model": model,
        "base_model": model_dir.as_posix() if has_lora else None,
        "frozen": args.frozen,
        "export": False,
        "steps": steps,
        "engine_restarts_at": args.engine_restarts_at,
        "first_step": 0,
        "dies_at": args.trainer_dies_at,
        "timeout": args.timeout,
        "modelexpress_host": socket.gethostname() if is_remote else "localhost",
        "modelexpress_port": free_port_range(),
        "trainer_gpus": trainer_gpus,
        "trainer_hosts": trainer_hosts,
        "remote_launcher": args.remote_launcher,
        "inference_world_size": sum(len(engine["hosts"]) * len(engine["gpus"]) for engine in engines),
        "served_model": "mx-check",
        "staging": {
            "staging_buffer_bytes": args.staging_buffer_bytes,
            "staging_buffers_count": args.staging_buffers_count,
            "sparse": args.sparse,
        },
        "wire_fp32": args.wire_fp32,
        "torchrun": str(bin_dir / "torchrun"),
        "forward": args.forward,
    }
    base_env = {**common_env(), "UCX_NET_DEVICES": rdma_net_devices(), **os.environ}
    trainer_env = {**trainer_defaults(), **base_env}

    # Each cold load starts new processes on the same devices used by the live engines.
    def start_engines(processes, path: Path, name: str) -> list[dict]:
        started = []
        for index, engine in enumerate(engines):
            label = name if len(engines) == 1 else f"{name}_engine{index}"
            hosts, gpus = engine["hosts"], engine["gpus"]
            servers = engine["dp"] // len(hosts) if len(hosts) > 1 else 1
            port = free_port_range(servers)
            config = {
                **engine.get("config", {}),
                "server": {"host": "0.0.0.0" if hosts[0] else "127.0.0.1", "port": port},
                "weight_broadcast": {"type": args.transport},
                "vllm": {**engine["vllm"], "model": str(path), "data_parallel_rpc_port": free_port_range()},
            }
            config_path = output_dir / f"{label}.json"
            config_path.write_text(json.dumps(config, indent=2))
            # The KV transfer ports of the engine's ranks (P/D)
            env = {"VLLM_NIXL_SIDE_CHANNEL_PORT": free_port_range(len(gpus))}
            for node, host in enumerate(hosts):
                node_label = label if len(hosts) == 1 else f"{label}_node{node}"
                if host:
                    env |= Wiring({label: hosts}).env(label, node)
                command = on_host(plan, host, [str(bin_dir / "engine"), "@", str(config_path)], gpus, **env)
                restarted = {"name": node_label, "command": command, "env": base_env}
                if args.engine_restarts_at is not None and name == "inference" and index == 0:
                    # ``kill_engine`` kills it; any other exit code would stop the check
                    command = ["/bin/sh", "-c", '"$@" || true', "sh", *command]
                processes.start(node_label, command, env=base_env, log_path=output_dir / "logs" / f"{node_label}.log")
                for server in range(servers):
                    started.append(
                        {
                            **engine,
                            **restarted,
                            "url": f"http://{host or '127.0.0.1'}:{port + server}",
                            "gpus": gpus[server::servers],
                            "dp": engine["dp"] if len(hosts) == 1 else 1,
                        }
                    )
        return started

    async def wait_all_healthy(started: list[dict]) -> None:
        await asyncio.gather(*(wait_healthy(engine["url"]) for engine in started))

    async def cold_reference(started: list[dict], processes) -> dict:
        await watched(wait_all_healthy(started), processes, READY_TIMEOUT_S)
        result = {"tensors": await watched(fingerprint_all(started), processes, args.timeout)}
        if args.forward:
            result["forward"] = await watched(probe_all(started, plan["served_model"]), processes, args.timeout)
        return result

    references, installed, probes, wire = {}, {}, {}, {}

    def cold_loads() -> None:
        every_version = range(len(checkpoints))
        groups = [every_version] if args.parallel_cold_loads else [[version] for version in every_version]
        for versions in groups:
            with ProcessGroup() as processes:
                started = [
                    start_engines(processes, checkpoints[version], f"reference_w{version}") for version in versions
                ]

                async def cold_references(started=started, processes=processes) -> list[dict]:
                    return await asyncio.gather(*(cold_reference(engines, processes) for engines in started))

                references.update(zip(versions, asyncio.run(cold_references())))
            for version in versions:
                print(
                    f"cold W{version}: fingerprinted {len(references[version]['tensors'])} engine tensors", flush=True
                )

    def live_run() -> None:
        with ProcessGroup() as processes:
            if args.transport == "modelexpress":
                start_modelexpress(processes, plan["modelexpress_port"], output_dir / "logs", base_env)
            started = start_engines(processes, checkpoints[0], "inference")

            async def run() -> None:
                await watched(wait_all_healthy(started), processes, READY_TIMEOUT_S)
                if args.forward:
                    probes[-1] = await watched(probe_all(started, plan["served_model"]), processes, args.timeout)
                await consume(plan, processes, started, installed, probes, wire, trainer_env)

            asyncio.run(run())
            processes.wait(*(name for name in processes.stop_events if name.startswith("trainer")))

    error = None
    try:
        if has_lora:
            with ProcessGroup() as processes:
                processes.wait(*start_trainer({**plan, "export": True, "dies_at": None}, processes, trainer_env))
        else:
            for version in () if args.sparse else (1, 2):
                write_version(model_dir, checkpoints[version], version, args.bf16_values, args.frozen)
        # Optimizer steps write the checkpoints during the live run
        for run in (live_run, cold_loads) if args.sparse else (cold_loads, live_run):
            run()
    except (Exception, SystemExit) as exc:
        error = f"{type(exc).__name__}: {exc}"

    ignore = re.compile(args.ignore) if args.ignore else None
    check_path = output_dir / "trainer_checkpoint_check.json"
    reference_digests = {
        tuple(
            sorted(
                (name, entry["sha256"])
                for name, entry in version["tensors"].items()
                if ignore is None or not ignore.search(name)
            )
        )
        for version in references.values()
    }
    full_reads, expected_full_reads = {}, {}
    for log in (output_dir / "logs").glob("inference*.log"):
        text = log.read_text()
        # An engine that cannot compare all of its weights does not know whether it holds the trainer's first ones
        expected = [0] if "weights are not compared after an update" in text else []
        if args.sparse and args.trainer_dies_at is not None:
            # The new trainer does not know the last version, so it cannot tell what changed
            expected.append(args.trainer_dies_at)
        versions = sorted({int(x) for x in re.findall(r"Read all weights of v(\d+)", text)})
        if "in a narrower dtype than the trainer's" in text and 0 in versions:
            # Rounding changed some of the values that it loaded
            expected.insert(0, 0)
        if expected:
            expected_full_reads[log.stem] = sorted(set(expected))
        if versions:
            full_reads[log.stem] = versions
    report = {
        "model_dir": plan["model_dir"],
        "transport": args.transport,
        "error": error,
        "ignored": args.ignore,
        "trainer_checkpoint_check": json.loads(check_path.read_text()) if check_path.exists() else None,
        "reference_changes": len(reference_digests) == len(checkpoints),
        "steps": compare(plan, references, installed, probes, wire, ignore),
        "full_reads": full_reads,
        "expected_full_reads": expected_full_reads,
    }
    if args.forward and -1 in probes:
        report["startup_forward_matches"] = probe_matches(references[0]["forward"], probes[-1])
    report["failures"] = failures(plan, report)
    if report.get("startup_forward_matches") is False:
        report["failures"].append("Live engine's startup forward probe differs from the cold W0 reference")
    (output_dir / "report.json").write_text(json.dumps(report, indent=2))
    (output_dir / "fingerprints.json").write_text(
        json.dumps(
            {
                "reference": references,
                "installed": installed,
                "forward": probes,
            }
        )
    )
    for failure in report["failures"]:
        print(f"FAIL {failure}")
    print("PASS" if not report["failures"] else "FAIL")
    return int(bool(report["failures"]))


def main() -> None:
    if len(sys.argv) == 3 and sys.argv[1] == "--trainer":
        train(json.loads(Path(sys.argv[2]).read_text()))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path, help="Local HF safetensors checkpoint holding W0")
    parser.add_argument("output_dir", type=Path, help="New directory for the run and its diagnostics")
    parser.add_argument("--transport", choices=["modelexpress", "filesystem"], default="modelexpress")
    parser.add_argument("--vllm", default="{}", help="vLLM engine arguments, as JSON")
    parser.add_argument("--model", default="{}", help="Trainer model config fields, as JSON")
    parser.add_argument(
        "--trainer-gpus", default="0", help="Comma-separated visible GPU indices, one trainer rank each"
    )
    parser.add_argument("--inference-gpus", default="1", help="Comma-separated visible GPU indices of the engine")
    parser.add_argument(
        "--engine",
        action="append",
        default=[],
        help="One engine as JSON, instead of --vllm and --inference-gpus: `gpus`, its `vllm` arguments, other "
        "`config` fields of the engine, its `role` (`prefill` or `decode`) and the `hosts` it spans, each with `gpus`. "
        "Repeat it for engines that differ, such as P/D",
    )
    parser.add_argument("--trainer-hosts", help="Comma-separated hosts, each with --trainer-gpus. Default: this one")
    parser.add_argument(
        "--remote-launcher",
        default="srun --overlap --nodes=1 --ntasks=1 --nodelist={host}",
        help="Command prefix that starts a process on another host. OUTPUT_DIR must be on a shared filesystem",
    )
    parser.add_argument("--frozen", help="Regex of checkpoint tensors that the trainer never changes nor sends")
    parser.add_argument("--ignore", help="Regex of engine tensor names to leave out of the checks")
    parser.add_argument("--wire-fp32", help="Regex specifying FP32 wire tensors by native trainer name")
    parser.add_argument(
        "--bf16-values", help="Regex of FP32 checkpoint tensors that the trainer rounds to BF16 on load"
    )
    parser.add_argument("--staging-buffer-bytes", type=int)
    parser.add_argument("--staging-buffers-count", type=int, default=1)
    parser.add_argument(
        "--parallel-cold-loads",
        action="store_true",
        help="Run the three cold loads at the same time. For models that fit the GPUs three times",
    )
    parser.add_argument(
        "--trainer-dies-at",
        type=int,
        choices=range(1, len(VERSIONS)),
        help="Kill the trainer in the broadcast of this step (0 is the first) and let a new one take over",
    )
    parser.add_argument(
        "--sparse",
        action="store_true",
        help=f"Send only what a step changed, after each of {OPTIMIZER_STEPS} real optimizer steps",
    )
    parser.add_argument(
        "--engine-restarts-at",
        type=int,
        help="Kill the first engine before this step, and start it again after the others have it: it must catch up",
    )
    parser.add_argument("--forward", action="store_true", help="Compare deterministic generation on every DP engine")
    parser.add_argument("--timeout", type=int, default=900, help="Seconds per handshake, install or fingerprint")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if any(args.output_dir.iterdir()):
        parser.error("OUTPUT_DIR must be empty")
    with tempfile.TemporaryDirectory(prefix="checkpoints-", dir=args.output_dir) as checkpoint_dir:
        status = launch(args, Path(checkpoint_dir).resolve())
    sys.exit(status)


if __name__ == "__main__":
    main()
