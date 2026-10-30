"""Kernel-level time breakdown (rank 0) of one method under one scenario, forward or forward + backward.

    torchrun --nproc_per_node=8 benchmarks/llep/profile_llep.py --method llep_mega_ag --scenario balanced --backward
"""

import argparse
import os
import sys
from pathlib import Path

import torch
import torch.distributed as dist
from torch.profiler import ProfilerActivity, profile

sys.path.insert(0, str(Path(__file__).parent))
import bench_llep  # noqa: E402
from common import make_routing  # noqa: E402

from prime_rl.trainer.distributed.llep import LLEPOptions  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", default="llep_mega_ag")
    parser.add_argument("--scenario", default="balanced")
    parser.add_argument("--tokens-per-rank", type=int, default=8192)
    parser.add_argument("--backward", action="store_true")
    parser.add_argument("--trace", default=None)
    args = parser.parse_args()
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    os.environ.setdefault("NCCL_MAX_CTAS", "8")
    dist.init_process_group("nccl", device_id=torch.device("cuda", local_rank))
    group = dist.group.WORLD
    rank, world = dist.get_rank(), dist.get_world_size()
    num_experts, top_k, hidden, inter = 256, 6, 4096, 2048
    ctx = bench_llep.Ctx(
        group=group, rank=rank, world=world, num_experts=num_experts, experts_per_rank=num_experts // world,
        top_k=top_k, hidden=hidden, intermediate=inter, limit=10.0, tokens_per_rank=args.tokens_per_rank,
        options=LLEPOptions(), cache={},
    )
    gen = torch.Generator(device="cuda").manual_seed(rank)
    ctx.gate_up = (torch.randn(ctx.experts_per_rank, 2 * inter, hidden, device="cuda", generator=gen) * 0.02).bfloat16()
    ctx.down = (torch.randn(ctx.experts_per_rank, hidden, inter, device="cuda", generator=gen) * 0.02).bfloat16()
    x = torch.randn(args.tokens_per_rank, hidden, device="cuda", generator=gen).bfloat16()
    dy = torch.randn_like(x)
    scores, topk = make_routing(args.scenario, args.tokens_per_rank, num_experts, top_k, rank, world)
    fn = bench_llep.METHODS[args.method]
    if args.backward:
        ctx.gate_up.requires_grad_()
        ctx.down.requires_grad_()
        x.requires_grad_()
        scores.requires_grad_()

    def step():
        if args.backward:
            fn(ctx, x, scores, topk).reshape(x.shape).backward(dy)
        else:
            with torch.no_grad():
                fn(ctx, x, scores, topk)

    for _ in range(3):
        step()
    torch.cuda.synchronize()
    dist.barrier()
    with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as prof:
        for _ in range(3):
            step()
        torch.cuda.synchronize()
    if rank == 0:
        print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=25, max_name_column_width=70))
        if args.trace:
            prof.export_chrome_trace(args.trace)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
