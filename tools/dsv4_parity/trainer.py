"""Score the exact prefixes on CP8 ranks with independent routing and with route replay."""

import math
import os
import time
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from cases import BACKWARD, CASES, load, tokens
from numerics import install_trainer

from prime_rl.configs.components.trainer.model import TrainerModelConfig


def config(weights):
    return TrainerModelConfig(
        name=weights,
        seq_len=262144,
        cp=8,
        ep=8,
        offload="full",
        ac=None,
        ac_offloading=None,
        compile=None,
        freeze_moe_router=True,
        bf16_grad_transport=True,
        reduce_scatter_max_input_buffers=2,
        fused_lm_head_token_chunk_size="disabled",
        quantization=dict(
            type="mxfp8",
            recipe="mxfp8_rceil_wgrad_with_hp",
            extra_ignore_patterns=["o_a_proj", r"compressor\.", r"indexer\."],
        ),
        moe=dict(
            compute=dict(type="mxfp8"),
            dispatch=dict(type="mega_moe", precision="mxfp8", max_tokens_per_rank=32768, llep={}),
        ),
    )


def capture(model, rank, cp, root, case, mode):
    path = root / f"{case.name}.pt"
    start = time.monotonic()
    while not path.exists():
        if time.monotonic() - start > 3600:
            raise TimeoutError(path)
        time.sleep(0.2)
    ids, routes, _ = load(path)
    seq = math.ceil(len(ids) / 1024) * 1024
    x = tokens(seq)
    x[: len(ids)] = ids
    length = seq // 8
    shard = slice(cp * length, (cp + 1) * length)
    route_ids = None
    if mode != "computed":
        pad = torch.arange((seq - len(ids)) * 43 * 6).reshape(-1, 43, 6) % 256
        route_ids = torch.cat([routes, pad], 0)[shard][None].contiguous().cuda()

    with torch.set_grad_enabled(mode == "backward"):
        result = model(
            input_ids=torch.tensor([x[shard]], device="cuda"),
            routed_experts=route_ids,
            seq_lens=torch.tensor([seq], dtype=torch.int32, device="cpu"),
            seq_lens_are_pre_shard=True,
        )
    logits = result["logits"]
    # One CP replica writes the target positions, including any CP boundary crossing.
    if rank < 8:
        for offset in range(case.steps + 1):
            pos = case.length - 1 + offset
            if pos // length == cp:
                torch.save(logits[0, pos % length].detach().float().cpu(), root / f"{case.name}.{mode}.{offset}")
    if mode == "backward":
        labels = torch.tensor([(x[1:] + [-100])[shard]], device="cuda")
        loss = torch.nn.functional.cross_entropy(logits.float().flatten(0, 1), labels.flatten())
        loss.backward()
        checks = []
        for param in model.parameters():
            grad = param.grad
            if grad is not None:
                local = grad.to_local() if hasattr(grad, "to_local") else grad
                checks.append(torch.isfinite(local).all().to("cuda"))
        ok = torch.stack(checks).all().int()
        dist.all_reduce(ok, op=dist.ReduceOp.MIN)
        assert ok.item(), "Nonfinite gradients"
        model.zero_grad(set_to_none=True)
        if rank == 0:
            print("Finite gradients on all ranks", flush=True)


def main():
    from prime_rl.trainer.model import setup_model
    from prime_rl.trainer.moe_runtime import setup_moe_comm_env
    from prime_rl.trainer.parallel_dims import get_parallel_dims, resolve_ep
    from prime_rl.trainer.utils import setup_cpu_offload, setup_torch_distributed
    from prime_rl.utils.cp import setup_context_parallel
    from prime_rl.utils.logger import setup_logger

    root = Path(os.environ["CAPTURES"])
    cfg = config(os.environ["WEIGHTS"])
    setup_logger()
    setup_moe_comm_env(cfg)
    setup_torch_distributed(timeout=timedelta(seconds=3600), enable_gloo=True)
    setup_cpu_offload(cfg)
    torch.set_float32_matmul_precision("highest")
    resolve_ep(cfg)
    dims = get_parallel_dims(cfg)
    rank = dist.get_rank()
    cp = dims.world_mesh["cp"].get_local_rank()
    model = setup_model(cfg, dims)
    setup_context_parallel(model, cfg, dims)
    install_trainer()
    for case in CASES:
        for mode in ("computed", "replayed"):
            capture(model, rank, cp, root, case, mode)
            dist.barrier()
    capture(model, rank, cp, root, BACKWARD, "backward")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
