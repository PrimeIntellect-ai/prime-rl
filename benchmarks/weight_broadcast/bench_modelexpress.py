"""Measure how fast ModelExpress moves a model's weights from the trainer to the inference engine.

Starts the real trainer sender, ModelExpress server, prl-router and vLLM engine, broadcasts the policy a few times and
writes the times to ``OUTPUT_DIR/result.json``. The model, its precision and its engine layout come from the RL recipe,
cut down to the given GPUs. Both sides start from random weights, so only the config of a model is needed: the time
depends on the shapes and the layout, not on the values.

    uv run python -m benchmarks.weight_broadcast.bench_modelexpress OUTPUT_DIR --recipe recipes/qwen3.6-35b-a3b \
        --trainer-hosts node0 --inference-host node1

Updates that send only what changed need weights that train. This starts from those stored at the model, and takes a
real optimizer step on random tokens before every update:

    --trainer '{"name": MODEL_DIR, "init": {"type": "pretrained"}}' --optimizer '{"type": "muon", "lr": 2e-6}' \
        --weight-broadcast '{"sparse": true}'

Without hosts, both sides run on this node: pass ``--trainer-gpus 0,1,2,3 --inference-gpus 4,5,6,7``. Hosts are reached
with ``srun`` from inside a Slurm job, and need OUTPUT_DIR on a shared filesystem.
"""

import argparse
import asyncio
import json
import os
import re
import socket
import statistics
import sys
import sysconfig
import time
import tomllib
from pathlib import Path

from tools.check_weight_update_bit_exact import (
    build_optimizer,
    free_port_range,
    on_host,
    optimizer_step,
    wait_healthy,
    watched,
)

MODULE = "benchmarks.weight_broadcast.bench_modelexpress"
SERVED_MODEL = "mx-bench"
READY_TIMEOUT_S = 2400
UPDATE_TIMEOUT_S = 1800
# The transfer does not depend on these, and they make the engine start faster
FAST_START = {"enforce_eager": True, "max_model_len": 4096, "max_num_batched_tokens": 4096, "max_num_seqs": 16}
# Settings of a load from disk, and of features that the engine does not use here
UNUSED = (
    "safetensors_load_strategy",
    "model_loader_extra_config",
    "compilation_config",
    "prefix_cache_retention_interval",
)


def merge(base: dict, overlay: dict) -> dict:
    merged = dict(base)
    for key, value in overlay.items():
        both = isinstance(value, dict) and isinstance(merged.get(key), dict)
        merged[key] = merge(merged[key], value) if both else value
    return merged


def read_recipe(recipe: Path) -> tuple[dict, dict]:
    """The trainer model and engine settings of the recipe with its overlay for the newest GPU."""
    config = tomllib.loads((recipe / "rl.toml").read_text())
    overlays = [recipe / "gpu" / "rl" / f"{gpu}.toml" for gpu in ("b200", "h200", "h100")]
    for overlay in [path for path in overlays if path.exists()][:1]:
        config = merge(config, tomllib.loads(overlay.read_text()))
    engine = {k: v for k, v in config.get("inference", {}).items() if k not in ("deployment", "kv_cache_offload")}
    name = config.get("model", {}).get("name") or engine["vllm"]["model"]
    settings = config.get("trainer", {}).get("model", {})
    trainer = {key: settings[key] for key in ("ep", "freeze_engram_tables") if key in settings}
    return {"name": name, **trainer}, engine


def train(plan: dict) -> None:
    import torch
    import torch.distributed as dist

    from prime_rl.configs.blocks.weight_broadcast import ModelExpressWeightBroadcastConfig
    from prime_rl.configs.components.trainer.model import TrainerModelConfig
    from prime_rl.trainer.model import setup_model
    from prime_rl.trainer.parallel_dims import get_parallel_dims, resolve_ep
    from prime_rl.trainer.utils import setup_torch_distributed
    from prime_rl.trainer.world import get_world
    from prime_rl.transports.weights.sender import setup_weight_sender
    from prime_rl.transports.weights.sender.modelexpress import transfer_state_dict
    from prime_rl.utils.logger import setup_logger

    setup_logger("info")
    setup_torch_distributed()
    config = TrainerModelConfig(**{"init": {"type": "scratch"}, "compile": None, "ac": None, **plan["trainer"]})
    resolve_ep(config)
    parallel_dims = get_parallel_dims(config)
    model = setup_model(config, parallel_dims)
    optimizer = build_optimizer(model, plan["optimizer"], parallel_dims) if plan["optimizer"] else None
    is_fp32 = getattr(model, "keep_in_fp32_for_weight_transfer", lambda name: False)
    # DTensors count the elements of the whole tensor
    model_bytes = sum(
        tensor.numel() * (4 if is_fp32(name) else 2) if tensor.is_floating_point() else tensor.numel() * tensor.itemsize
        for name, tensor in transfer_state_dict(model).items()
    )
    output_dir = Path(plan["output_dir"])
    broadcast_config = ModelExpressWeightBroadcastConfig(**plan["weight_broadcast"])
    sender = setup_weight_sender(output_dir, broadcast_config, model_name=SERVED_MODEL)
    seconds = []
    for step in range(plan["updates"] + 1):
        snapshot = 0.0
        if optimizer is not None and step:
            # The rest of a training step, in which the engines take the last version
            time.sleep(plan["step_seconds"])
            started = time.perf_counter()
            sender.before_optimizer_step()
            torch.cuda.synchronize()
            snapshot = time.perf_counter() - started
            optimizer_step(model, optimizer, step, parallel_dims)
            torch.cuda.synchronize()
            dist.barrier()
        started = time.perf_counter()
        sender.broadcast(model, step)
        seconds.append(snapshot + time.perf_counter() - started)
    sender.finish()
    if get_world().is_master:
        result = {"model_bytes": model_bytes, "ep": config.ep, "dtype": config.optimization_dtype, "seconds": seconds}
        (output_dir / "trainer.json").write_text(json.dumps(result))
    dist.barrier()
    dist.destroy_process_group()


def engine_config(engine: dict, model: str, gpus: int, port: int) -> dict:
    vllm = {key: value for key, value in engine.get("vllm", {}).items() if key not in UNUSED}
    vllm = {**vllm, **FAST_START, "model": model, "load_format": "dummy", "served_model_name": [SERVED_MODEL]}
    tp = vllm.setdefault("tensor_parallel_size", 1)
    vllm["data_parallel_size"] = gpus // tp
    return {
        **{key: value for key, value in engine.items() if key not in ("vllm", "env_vars")},
        "server": {"host": "0.0.0.0", "port": port},
        "weight_broadcast": {"type": "modelexpress"},
        "vllm": vllm,
    }


async def update(plan: dict, processes, engine_url: str) -> list[dict]:
    """Install every version that the trainer offers. Returns the seconds of each phase."""
    from prime_rl.components.router import router_binary
    from prime_rl.configs.blocks.client import VLLMClientConfig
    from prime_rl.configs.blocks.weight_broadcast import ModelExpressWeightBroadcastConfig
    from prime_rl.orchestrator.clients import AdminPlane
    from prime_rl.transports.weights.receiver import setup_weight_receiver
    from prime_rl.utils.pathing import get_broadcast_dir

    output_dir = Path(plan["output_dir"])
    router_port = free_port_range()
    command = [router_binary(), "--host", "127.0.0.1", "--port", str(router_port), "--worker-urls", engine_url]
    processes.start("router", command, env=dict(os.environ), log_path=output_dir / "logs" / "router.log")
    admin_plane = AdminPlane(VLLMClientConfig(base_url=f"http://127.0.0.1:{router_port}/v1"))
    config = ModelExpressWeightBroadcastConfig(**plan["weight_broadcast"])
    try:
        receiver = setup_weight_receiver(get_broadcast_dir(output_dir), config, admin_plane, plan["trainer"]["name"])
        await watched(admin_plane.wait_for_ready(SERVED_MODEL), processes, READY_TIMEOUT_S)
        await watched(receiver.initialize(), processes, UPDATE_TIMEOUT_S)
        phases = []
        for step in range(plan["updates"] + 1):
            await watched(receiver.sync_startup(step, READY_TIMEOUT_S), processes, READY_TIMEOUT_S)
            phases.append({phase: max(times) for phase, times in admin_plane.update_times.items()})
            print(f"update {step}: {phases[-1]}", flush=True)
        return phases
    finally:
        await admin_plane.aclose()


def read_transfers(log: Path) -> list[dict]:
    """What the workers read in each update, from ModelExpress's own timing records."""
    updates: dict[str, list[dict]] = {}
    for match in re.finditer(r"\[timing\.py:\d+\] MX_REFIT_TIMING (\{.*\})", log.read_text(errors="replace")):
        record = json.loads(match[1])
        updates.setdefault(record["version"], []).append(record)
    return [
        {
            "workers": len(records),
            "bytes": sum(record["bytes"] for record in records),
            "reads_per_worker": max(
                record["stages"]["transfer_planning"]["metadata"]["planned_descriptors"] for record in records
            ),
        }
        for records in updates.values()
    ]


def read_sparse_updates(logs: Path) -> dict:
    """Medians over the updates that send only what changed, from the logs of both sides."""
    trainer, engine = ((logs / name).read_text(errors="replace") for name in ("trainer0.log", "engine.log"))
    seconds = r"([\d.]+)s"
    share = r"([\d.]+)%"
    changed = re.findall(
        rf"v[1-9]\d* changed {share} of the weights, fullest buffer {share} of [\d.]+%, ([\d.]+) GB \(encoded in {seconds}, last version from \w+ memory\)",
        trainer,
    )
    pulled = re.findall(rf"Pulled the changes of v[1-9]\d*: ([\d.]+) GB in {seconds}, checked in {seconds}", engine)
    names = ["changed_percent", "fullest_buffer_percent", "written_gb", "encode_s"]
    names += ["worker_read_gb", "worker_read_s", "worker_check_s"]
    return {name: statistics.median(map(float, values)) for name, values in zip(names, [*zip(*changed), *zip(*pulled)])}


def summarize(plan: dict, engine: dict, phases: list[dict]) -> dict:
    output_dir = Path(plan["output_dir"])
    trainer = json.loads((output_dir / "trainer.json").read_text())
    # The first update also connects the workers and plans their reads
    install = [phase["transfer"] for phase in phases[1:]]
    if plan["weight_broadcast"].get("sparse"):
        # Only the first one, to an engine with random weights, reads all of them
        reads = read_sparse_updates(output_dir / "logs")
    else:
        transfer = read_transfers(output_dir / "logs" / "engine.log")[-1]
        read_gb = transfer["bytes"] / 1e9
        reads = {
            "read_gb": read_gb,
            "reads_per_worker": transfer["reads_per_worker"],
            "gb_per_s": read_gb / statistics.median(install),
        }
    vllm = engine["vllm"]
    return {
        "model": plan["trainer"]["name"],
        "trainer": f"{plan['trainer_nodes']} × {plan['trainer_gpus']} GPUs, EP {trainer['ep']}, {trainer['dtype']}",
        "engine": f"TP {vllm['tensor_parallel_size']} × DP {vllm['data_parallel_size']}"
        + (", EP" if vllm.get("enable_expert_parallel") else "")
        + (f", {vllm['quantization']}" if vllm.get("quantization") else ""),
        "model_gb": trainer["model_bytes"] / 1e9,
        **reads,
        "first_update_s": phases[0]["transfer"],
        "update_s": statistics.median(install),
        "update_max_s": max(install),
        "pull_s": statistics.median(phase.get("pull", 0) for phase in phases[1:]),
        "paused_s": statistics.median(sum(phase.values()) - phase.get("pull", 0) for phase in phases[1:]),
        "trainer_blocked_s": statistics.median(trainer["seconds"][1:]),
        "phases": phases,
    }


def bench(args: argparse.Namespace) -> dict:
    from prime_rl.entrypoints.modelexpress_server import start_modelexpress
    from prime_rl.utils.logger import setup_logger
    from prime_rl.utils.process import ProcessGroup
    from prime_rl.utils.rdma import rdma_net_devices
    from prime_rl.utils.startup import common_env
    from prime_rl.utils.startup import trainer_env as trainer_defaults

    setup_logger("info")
    output_dir = args.output_dir.resolve()
    logs, bin_dir = output_dir / "logs", Path(sysconfig.get_path("scripts"))
    trainer, engine = read_recipe(args.recipe) if args.recipe else ({}, {})
    trainer, engine = merge(trainer, json.loads(args.trainer)), merge(engine, json.loads(args.engine))
    trainer_gpus, inference_gpus = args.trainer_gpus.split(","), args.inference_gpus.split(",")
    trainer_hosts = args.trainer_hosts.split(",") if args.trainer_hosts else [None]
    port, metadata_port = free_port_range(), free_port_range(2 * len(trainer_gpus))
    config = engine_config(engine, engine.get("vllm", {}).get("model") or trainer["name"], len(inference_gpus), port)
    plan = {
        "output_dir": output_dir.as_posix(),
        "trainer": trainer,
        "trainer_nodes": len(trainer_hosts),
        "trainer_gpus": len(trainer_gpus),
        "updates": args.updates,
        "optimizer": json.loads(args.optimizer),
        "step_seconds": args.step_seconds,
        "remote_launcher": args.remote_launcher,
        "weight_broadcast": {
            "type": "modelexpress",
            "host": socket.gethostname() if args.trainer_hosts or args.inference_host else "localhost",
            "port": free_port_range(),
            "metadata_port": metadata_port,
            "manifest_port": metadata_port + len(trainer_gpus),
            "inference_world_size": len(inference_gpus),
            "timeout": READY_TIMEOUT_S,
            **json.loads(args.weight_broadcast),
        },
    }
    (output_dir / "engine.json").write_text(json.dumps(config, indent=2))
    (output_dir / "plan.json").write_text(json.dumps(plan, indent=2))
    env = {**common_env(), "UCX_NET_DEVICES": rdma_net_devices(), **os.environ}
    rendezvous = [f"--master-addr={trainer_hosts[0] or 'localhost'}", f"--master-port={free_port_range()}"]
    with ProcessGroup() as processes:
        start_modelexpress(processes, plan["weight_broadcast"]["port"], logs, env)
        command = [str(bin_dir / "engine"), "@", str(output_dir / "engine.json")]
        engine_env = {
            "VLLM_ENGINE_READY_TIMEOUT_S": READY_TIMEOUT_S,
            "VLLM_DEEP_GEMM_WARMUP": "skip",
            **engine.get("env_vars", {}),
        }
        command = on_host(plan, args.inference_host, command, inference_gpus, **engine_env)
        processes.start("engine", command, env=env, log_path=logs / "engine.log")
        for index, host in enumerate(trainer_hosts):
            command = [str(bin_dir / "torchrun"), f"--nproc-per-node={len(trainer_gpus)}", *rendezvous]
            command += [f"--nnodes={len(trainer_hosts)}", f"--node-rank={index}", "-m", MODULE]
            command = on_host(plan, host, [*command, "--train", str(output_dir / "plan.json")], trainer_gpus)
            log = logs / f"trainer{index}.log"
            processes.start(f"trainer{index}", command, env={**trainer_defaults(), **env}, log_path=log)

        async def run() -> list[dict]:
            url = f"http://{args.inference_host or '127.0.0.1'}:{port}"
            await watched(wait_healthy(url), processes, READY_TIMEOUT_S)
            return await update(plan, processes, url)

        phases = asyncio.run(run())
        processes.wait(*(name for name in processes.stop_events if name.startswith("trainer")))
    return summarize(plan, config, phases)


def main() -> None:
    if len(sys.argv) == 3 and sys.argv[1] == "--train":
        train(json.loads(Path(sys.argv[2]).read_text()))
        return
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output_dir", type=Path, help="New directory for the result and the logs")
    parser.add_argument("--recipe", type=Path, help="Recipe directory that holds an rl.toml")
    parser.add_argument("--trainer", default="{}", help="Trainer model config fields over the recipe's, as JSON")
    parser.add_argument("--engine", default="{}", help="Engine config fields over the recipe's, as JSON")
    parser.add_argument("--weight-broadcast", default="{}", help="ModelExpress config fields, as JSON")
    parser.add_argument("--optimizer", default="null", help="Optimizer that steps before every update, as JSON")
    parser.add_argument("--step-seconds", type=float, default=3, help="Seconds between updates, with an optimizer")
    parser.add_argument("--updates", type=int, default=10, help="Updates to measure, after the first one")
    parser.add_argument("--trainer-gpus", default="0,1,2,3,4,5,6,7", help="GPU indices on every trainer host")
    parser.add_argument("--inference-gpus", default="0,1,2,3,4,5,6,7", help="GPU indices on the inference host")
    parser.add_argument("--trainer-hosts", help="Comma-separated hosts. Default: this one")
    parser.add_argument("--inference-host", help="Default: this one")
    parser.add_argument(
        "--remote-launcher",
        default="srun --overlap --nodes=1 --ntasks=1 --nodelist={host}",
        help="Command prefix that starts a process on another host",
    )
    args = parser.parse_args()
    if not args.recipe and "name" not in json.loads(args.trainer):
        parser.error("Pass --recipe, or the model as --trainer '{\"name\": ...}'")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if any(args.output_dir.iterdir()):
        parser.error("OUTPUT_DIR must be empty")
    result = bench(args)
    (args.output_dir / "result.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({key: value for key, value in result.items() if key != "phases"}, indent=2))


if __name__ == "__main__":
    main()
