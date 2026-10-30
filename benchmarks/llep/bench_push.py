"""NVLink bandwidth of the LLEP expert-weight push: rank 0 pushes ``--experts`` DSv4 experts round-robin to the
other ranks' foreign slots, for several block counts.

    torchrun --nproc_per_node=8 benchmarks/llep/bench_push.py
"""

import argparse
import os

import torch
import torch.distributed as dist

from prime_rl.trainer.distributed.llep import ForeignSlots


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experts", type=int, default=21)
    parser.add_argument("--hidden", type=int, default=4096)
    parser.add_argument("--intermediate", type=int, default=2048)
    parser.add_argument("--max-foreign", type=int, default=8)
    args = parser.parse_args()
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", local_rank))
    group = dist.group.WORLD
    rank, world = dist.get_rank(), dist.get_world_size()
    experts_per_rank = 32
    gate_up = torch.randn(experts_per_rank, 2 * args.intermediate, args.hidden, device="cuda", dtype=torch.bfloat16)
    down = torch.randn(experts_per_rank, args.hidden, args.intermediate, device="cuda", dtype=torch.bfloat16)
    slots = ForeignSlots(group, args.max_foreign, [tuple(gate_up.shape[1:]), tuple(down.shape[1:])], torch.bfloat16)
    foreign = torch.full((world, args.max_foreign), -1, dtype=torch.int32)
    for i in range(args.experts):
        helper = 1 + i % (world - 1)
        foreign[helper, i // (world - 1)] = i % experts_per_rank
    foreign = foreign.cuda()
    num_bytes = args.experts * (gate_up[0].numel() + down[0].numel()) * 2
    for num_blocks in (8, 16, 32, 64, 128):
        for _ in range(2):
            slots.push_async(foreign, [gate_up, down], num_blocks=num_blocks)
            slots.join_push()
        torch.cuda.synchronize()
        dist.barrier()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(5):
            slots.push_async(foreign, [gate_up, down], num_blocks=num_blocks)
            slots.join_push()
        end.record()
        torch.cuda.synchronize()
        ms = start.elapsed_time(end) / 5
        if rank == 0:
            print(f"blocks={num_blocks:4d} {num_bytes / 2**30:.2f} GiB from rank 0 in {ms:.2f} ms: {num_bytes / ms / 1e6:.0f} GB/s")
        dist.barrier()
    if rank == 1:
        expected = gate_up[0]
        print("slot 0 of rank 1 holds expert 0:", torch.equal(slots.weights[0].buffer[0], expected))
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
