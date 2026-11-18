"""Benchmark one compiled MoE layer, forward plus backward, under three expert-parallel paths with the same weights,
routing and token counts: the default (``dispatch.type = "torch"``, ``compute.backend = "torch"``), the fused-gather
compute over NCCL (``dispatch.type = "torch"``, ``compute.backend = "fused_gather"``) and the fused-gather compute
over copy engines (``dispatch.type = "copy_engine"``). A fourth arm runs the NCCL fused-gather dispatch with the
shared expert queued before the dispatch instead of between the experts and the combine (without a shared expert it
repeats the NCCL arm, a noise floor). The layer is built and configured as the trainer builds it
(``configure_moe_runtime``), with the same activation checkpointing wrapper and ``torch.compile``. Each arm compiles
during its warm-up, before the next arm is configured, since the copy-engine arm changes an Inductor setting the other
arms must not compile with. The arms run in interleaved rounds, and every arm's median step time is reported with the
speed of each arm relative to the default, with its memory above the step's starting allocation (max over ranks):
after the forward (what the layer keeps for its backward) and at the step's peak. With ``--fsdp`` every arm runs under
FSDP as the trainer applies it (fp32 master weights, bf16 compute, the experts sharded over the EP-complement mesh),
which the FP8 arm (``compute = {type = "deepgemm_fp8", backend = "fused_gather", fp8_all_gather = true}`` over copy
engines) needs for its FP8 all-gathered expert weights.

Requires SM90 GPUs of one node and the ``quack`` extra.

Usage:
    torchrun --nproc_per_node=8 benchmarks/scripts/copy_engine/bench_copy_engine.py \
        --num-experts 128 --top-k 8 --hidden 2048 --intermediate 768 --tokens-per-rank 8192 --ac none
"""

import argparse
import json
import os
import statistics

import torch
import torch.distributed as dist
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.distributed.fsdp._fully_shard._fsdp_init import _get_mesh_info

from prime_rl.configs.trainer import ActivationCheckpointConfig, ModelConfig
from prime_rl.trainer.activation_checkpointing import get_activation_checkpoint_wrapper
from prime_rl.trainer.distributed.per_rank.dispatcher import FusedGatherPerRankTokenDispatcher
from prime_rl.trainer.model import _expert_shard_placement_fn
from prime_rl.trainer.models.fusions import fuse_gate_up_projections
from prime_rl.trainer.models.layers.mlp import FeedForward
from prime_rl.trainer.models.layers.moe import MoE, MoEArgs
from prime_rl.trainer.moe_runtime import configure_moe_runtime
from prime_rl.trainer.parallel_dims import ParallelDims

ARMS = {
    "default": {"compute": {"type": "bf16", "backend": "torch"}, "dispatch": {"type": "torch"}},
    "torch+fused_gather": {"compute": {"type": "bf16", "backend": "fused_gather"}, "dispatch": {"type": "torch"}},
    "torch+fused_gather+shared_first": {
        "compute": {"type": "bf16", "backend": "fused_gather"},
        "dispatch": {"type": "torch"},
    },
    "copy_engine+fused_gather": {
        "compute": {"type": "bf16", "backend": "fused_gather"},
        "dispatch": {"type": "copy_engine"},
    },
    "copy_engine+fp8_fused_gather": {
        "compute": {"type": "deepgemm_fp8", "backend": "fused_gather", "fp8_all_gather": True},
        "dispatch": {"type": "copy_engine"},
    },
}
FSDP_ONLY_ARMS = {"copy_engine+fp8_fused_gather"}


class SharedFirstTokenDispatcher(FusedGatherPerRankTokenDispatcher):
    """The NCCL fused-gather dispatch with the shared expert queued before the dispatch, while the split sizes travel
    to the host, instead of between the experts and the combine."""

    def run(self, *args, between=None, **kwargs):
        shared = between() if between is not None else None
        routed, _ = super().run(*args, **kwargs)
        return routed, shared


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--num-experts", type=int, default=128)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--hidden", type=int, default=2048)
    parser.add_argument("--intermediate", type=int, default=768)
    parser.add_argument("--shared-intermediate", type=int, default=0, help="shared expert width, 0 for none")
    parser.add_argument("--tokens-per-rank", type=int, default=8192)
    parser.add_argument("--ac", choices=["none", "full", "selective"], default="none")
    parser.add_argument("--arms", nargs="+", choices=list(ARMS), default=list(ARMS))
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--profile-arm", choices=list(ARMS), default=None, help="trace this arm instead of timing")
    parser.add_argument("--profile-dir", default="traces")
    parser.add_argument(
        "--per-iteration-out", default=None, help="write every arm's step times per rank to <this>.rank<r>.json"
    )
    parser.add_argument("--fsdp", action="store_true", help="wrap every arm in FSDP as the trainer does")
    return parser.parse_args()


def build_layer(args: argparse.Namespace, arm: str, world_size: int) -> torch.nn.Module:
    torch.manual_seed(0)
    moe_args = MoEArgs(
        num_experts=args.num_experts,
        score_func="softmax",
        route_norm=True,
        score_before_experts=False,
        top_k=args.top_k,
        load_balance_coeff=None,
    )
    with torch.device("cuda"):
        shared = FeedForward(args.hidden, args.shared_intermediate) if args.shared_intermediate else None
        moe = MoE.from_args(moe_args, dim=args.hidden, hidden_dim=args.intermediate, shared_expert=shared)
        moe.init_weights(0.02, torch.device("cuda"))
    fuse_gate_up_projections(moe.experts)
    if not args.fsdp:
        for parameter in moe.parameters():
            parameter.data = parameter.data.bfloat16()
    model = torch.nn.Module()
    model.model = torch.nn.Module()
    model.model.layers = torch.nn.ModuleList([moe])
    config = ModelConfig.model_validate({"ep": world_size, "moe": ARMS[arm]})
    dims = ParallelDims(dp_replicate=1, dp_shard=world_size, cp=1, pp=1, ep=world_size, world_size=world_size)
    configure_moe_runtime(model, config, dims)
    if arm == "torch+fused_gather+shared_first":
        moe.token_dispatcher.__class__ = SharedFirstTokenDispatcher
    layer = moe
    if args.ac != "none":
        layer = get_activation_checkpoint_wrapper(ActivationCheckpointConfig(mode=args.ac))(moe)
    layer.compile()
    if args.fsdp:
        fully_shard(
            layer,
            mesh=dims.get_mesh("dp_shard_cp"),
            mp_policy=MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32),
            shard_placement_fn=_expert_shard_placement_fn(
                moe.experts, _get_mesh_info(dims.get_mesh("dp_shard_mod_ep")), lambda parameter: None
            ),
        )
    return layer


def main() -> None:
    args = parse_args()
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl", device_id=torch.device("cuda", local_rank))
    rank, world_size = dist.get_rank(), dist.get_world_size()
    torch._dynamo.config.capture_scalar_outputs = True
    torch._dynamo.config.capture_dynamic_output_shape_ops = True
    torch._dynamo.config.cache_size_limit = 64

    generator = torch.Generator(device="cuda").manual_seed(rank)
    x = torch.randn((1, args.tokens_per_rank, args.hidden), generator=generator, device="cuda").bfloat16()
    x.requires_grad_()
    dy = torch.randn((1, args.tokens_per_rank, args.hidden), generator=generator, device="cuda").bfloat16()
    torch._dynamo.mark_dynamic(x, 1)

    def step(layer: torch.nn.Module) -> None:
        layer(x).backward(dy)
        x.grad = None
        for parameter in layer.parameters():
            parameter.grad = None

    arms = [args.profile_arm] if args.profile_arm else [arm for arm in ARMS if arm in args.arms]
    if not args.fsdp and FSDP_ONLY_ARMS & set(arms):
        raise ValueError(f"{sorted(FSDP_ONLY_ARMS & set(arms))} need --fsdp for the FP8 all-gathered expert weights")
    layers = {}
    for arm in arms:
        layers[arm] = build_layer(args, arm, world_size)
        for _ in range(args.warmup):
            step(layers[arm])
    torch.cuda.synchronize()

    peak_mib, saved_mib = {}, {}
    for arm in arms:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = torch.cuda.memory_allocated()
        out = layers[arm](x)
        torch.cuda.synchronize()
        memory = [torch.cuda.memory_allocated() - start]
        out.backward(dy)
        del out
        x.grad = None
        for parameter in layers[arm].parameters():
            parameter.grad = None
        torch.cuda.synchronize()
        memory = torch.tensor([float(memory[0]), float(torch.cuda.max_memory_allocated() - start)], device="cuda")
        dist.all_reduce(memory, op=dist.ReduceOp.MAX)
        saved_mib[arm], peak_mib[arm] = (memory / 2**20).tolist()

    if args.profile_arm:
        os.makedirs(args.profile_dir, exist_ok=True)
        activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        with torch.profiler.profile(activities=activities) as profiler:
            for _ in range(5):
                with torch.profiler.record_function("step"):
                    step(layers[args.profile_arm])
            torch.cuda.synchronize()
        profiler.export_chrome_trace(os.path.join(args.profile_dir, f"{args.profile_arm}-ac_{args.ac}-rank{rank}.json"))
        dist.destroy_process_group()
        return

    times = {arm: [] for arm in arms}
    rank_times = {arm: [] for arm in arms}
    for round_index in range(args.rounds):
        order = arms[round_index % len(arms) :] + arms[: round_index % len(arms)]
        for arm in order:
            events = [torch.cuda.Event(enable_timing=True) for _ in range(args.iters + 1)]
            dist.barrier()
            torch.cuda.synchronize()
            events[0].record()
            for i in range(args.iters):
                step(layers[arm])
                events[i + 1].record()
            torch.cuda.synchronize()
            step_times = torch.tensor([a.elapsed_time(b) for a, b in zip(events, events[1:])], device="cuda")
            rank_times[arm].append({"round": round_index, "ms": step_times.tolist()})
            dist.all_reduce(step_times, op=dist.ReduceOp.MAX)
            times[arm].extend(step_times.tolist())

    if args.per_iteration_out:
        with open(f"{args.per_iteration_out}.rank{rank}.json", "w") as f:
            json.dump({"args": vars(args), "saved_mib": saved_mib, "peak_mib": peak_mib, "step_ms": rank_times}, f)

    if rank == 0:
        print(
            f"world_size={world_size} num_experts={args.num_experts} top_k={args.top_k} hidden={args.hidden} "
            f"intermediate={args.intermediate} shared_intermediate={args.shared_intermediate} "
            f"tokens_per_rank={args.tokens_per_rank} ac={args.ac} rounds={args.rounds} iters={args.iters}"
        )
        medians = {arm: statistics.median(values) for arm, values in times.items()}
        reference = medians.get("default")
        for arm, values in times.items():
            ratio = f"{reference / medians[arm]:.3f}" if reference is not None else "-"
            print(
                f"{arm:26} median {medians[arm]:8.3f} ms  min {min(values):8.3f}  max {max(values):8.3f}  "
                f"default/arm {ratio} (below 1 is slower)  "
                f"saved {saved_mib[arm]:7.1f} MiB  peak {peak_mib[arm]:7.1f} MiB"
            )
        if "torch+fused_gather" in medians and "copy_engine+fused_gather" in medians:
            ratio = medians["torch+fused_gather"] / medians["copy_engine+fused_gather"]
            print(f"torch+fused_gather / copy_engine+fused_gather: {ratio:.3f} (below 1 is slower)")
        if "copy_engine+fused_gather" in medians and "copy_engine+fp8_fused_gather" in medians:
            ratio = medians["copy_engine+fused_gather"] / medians["copy_engine+fp8_fused_gather"]
            print(f"copy_engine+fused_gather / copy_engine+fp8_fused_gather: {ratio:.3f} (below 1 is slower)")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
