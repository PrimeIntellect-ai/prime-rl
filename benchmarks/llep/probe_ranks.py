"""Per-rank time of the planning step and of the Mega kernel call for Mega MoE and LLEP on Mega MoE (forward).

    torchrun --nproc_per_node=8 benchmarks/llep/probe_ranks.py --scenario hot:30:1 --tokens-per-rank 4096
"""

import argparse
import os
import sys
from pathlib import Path

import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).parent))
import bench_llep  # noqa: E402
from common import make_routing  # noqa: E402

from prime_rl.configs.trainer import LLEPConfig  # noqa: E402
from prime_rl.trainer.distributed.llep import plan_routes  # noqa: E402
from prime_rl.trainer.models.layers.llep_mega_moe import _STATES  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", default="hot:30:1")
    parser.add_argument("--tokens-per-rank", type=int, default=4096)
    parser.add_argument("--iters", type=int, default=10)
    args = parser.parse_args()
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    os.environ.setdefault("NCCL_MAX_CTAS", "8")
    dist.init_process_group("nccl", device_id=torch.device("cuda", local_rank))
    group = dist.group.WORLD
    rank, world = dist.get_rank(), dist.get_world_size()
    E, K, H, I = 256, 6, 4096, 2048
    ctx = bench_llep.Ctx(group=group, rank=rank, world=world, num_experts=E, experts_per_rank=E // world, top_k=K,
                         hidden=H, intermediate=I, limit=10.0, tokens_per_rank=args.tokens_per_rank,
                         options=LLEPConfig(), cache={})
    gen = torch.Generator(device="cuda").manual_seed(rank)
    ctx.gate_up = (torch.randn(E // world, 2 * I, H, device="cuda", generator=gen) * 0.02).bfloat16()
    ctx.down = (torch.randn(E // world, H, I, device="cuda", generator=gen) * 0.02).bfloat16()
    x = torch.randn(args.tokens_per_rank, H, device="cuda", generator=gen).bfloat16()
    scores, topk = make_routing(args.scenario, args.tokens_per_rank, E, K, rank, world)

    def time_it(fn):
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        times = []
        for _ in range(args.iters):
            dist.barrier()
            torch.cuda.synchronize()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            fn()
            end.record()
            torch.cuda.synchronize()
            times.append(start.elapsed_time(end))
        return sorted(times)[len(times) // 2]

    with torch.no_grad():
        mega = time_it(lambda: bench_llep.METHODS["mega"](ctx, x, scores, topk))
        llep = time_it(lambda: bench_llep.METHODS["llep_mega"](ctx, x, scores, topk))
        state = _STATES[ctx.cache["llep_mega_ag"].state_key]
        plan = time_it(lambda: plan_routes(topk, E, group, ctx.options, state.exchange))
        p = plan_routes(topk, E, group, ctx.options, state.exchange)
    load = p.rank_load.float()
    row = torch.tensor([mega, llep, plan, load[rank].item() / load.mean().item()], device="cuda")
    rows = [torch.empty_like(row) for _ in range(world)]
    dist.all_gather(rows, row)
    if rank == 0:
        foreign = p.foreign.cpu()
        print(f"{args.scenario} T={args.tokens_per_rank}: foreign slots per rank {[(foreign[h] >= 0).sum().item() for h in range(world)]}")
        for r, values in enumerate(rows):
            mega_ms, llep_ms, plan_ms, rel = values.tolist()
            print(f"  rank {r}: mega {mega_ms:.2f} ms  llep {llep_ms:.2f} ms  (plan {plan_ms:.3f} ms)  llep load / mean {rel:.2f}")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
