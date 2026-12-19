"""Fine-tune a DeepSeek-V4 DSpark draft on extracted target hidden states.

Reads the segments `specdecode_segments.py` sampled and `specdecode_extract.py` extracted. Each anchor `p` of a
segment becomes one block: the draft sees the target's hidden states at `p - window .. p - 1` and drafts tokens
`p + 1 .. p + block_size`, supervised by the verifier's distribution at `p .. p + block_size - 1`
(`prime_rl.specdecode.dspark`). The draft is sharded with FSDP2 across the ranks; checkpoints are vLLM-loadable draft
directories (`<out>/step_<n>`).

    torchrun --nproc-per-node 8 tools/specdecode_train_dspark.py <init draft dir> <target dir> <out dir> \
        --data <segments dir>:<hidden-states dir> [--data ...] --steps 1000 --lr 5e-5
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from safetensors import safe_open
from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict, set_model_state_dict
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.utils.data import DataLoader

from prime_rl.specdecode.data import SegmentStream, list_segments
from prime_rl.specdecode.dspark import DSparkBatch, DSparkDraft, draft_state_dict, load_draft, save_draft
from prime_rl.trainer.models.deepseek_v4.configuration_deepseek_v4 import DeepseekV4Config


def lr_at(step: int, args) -> float:
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    progress = (step - args.warmup) / max(1, args.steps - args.warmup)
    return args.lr * (args.min_lr_ratio + (1 - args.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * progress)))


def reduce_stats(loss, stats, accept, batch: DSparkBatch, block_size: int) -> dict:
    """Global means of the loss terms, per-slot acceptance under probabilistic (`accept`) and greedy (`greedy`)
    drafting, and expected accepted lengths. `tau` and `tau_greedy` multiply the slot averages; `tau_block` (greedy)
    takes the prefix products within each block first, which keeps the correlation between a block's slots, and
    averages over the blocks whose slots are all supervised."""
    valid = batch.weights > 0
    per_slot = torch.zeros(3, block_size, device=accept.device)
    per_slot[0].index_add_(0, batch.slots[valid], accept[0][valid])
    per_slot[1].index_add_(0, batch.slots[valid], accept[1][valid])
    per_slot[2].index_add_(0, batch.slots[valid], torch.ones_like(accept[0][valid]))
    blocks = valid.view(-1, block_size).all(-1)
    block_len = 1 + accept[1].view(-1, block_size)[blocks].cumprod(-1).sum(-1)
    totals = torch.cat(
        [
            loss.detach()[None],
            stats,
            batch.weights.sum()[None],
            per_slot.flatten(),
            block_len.sum()[None],
            blocks.sum()[None],
        ]
    )
    dist.all_reduce(totals)
    loss, ce, l1, bce, _ = (totals[:5] / totals[4]).tolist()
    accepted, greedy, counted = totals[5:-2].view(3, block_size)
    rate = (accepted / counted.clamp(min=1)).tolist()
    greedy_rate = (greedy / counted.clamp(min=1)).tolist()
    return {
        "loss": loss,
        "ce": ce,
        "l1": l1,
        "bce": bce,
        "accept": rate,
        "tau": 1 + float(np.cumprod(rate).sum()),
        "greedy": greedy_rate,
        "tau_greedy": 1 + float(np.cumprod(greedy_rate).sum()),
        "tau_block": float(totals[-2] / totals[-1].clamp(min=1)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("init", type=Path, help="draft dir to start from (specdecode_dspark_init.py output)")
    parser.add_argument("target", type=Path, help="target model dir (embedding, LM head and final norm)")
    parser.add_argument("out", type=Path)
    parser.add_argument("--data", action="append", required=True, help="<segments dir>:<hidden-states dir>")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--segments-per-step", type=int, default=2, help="segments per rank per step")
    parser.add_argument("--max-anchors", type=int, default=1024, help="anchors sampled per segment")
    parser.add_argument("--window", type=int, default=128, help="the target's sliding window")
    parser.add_argument("--block-size", type=int, help="draft block width to train (vLLM: num_speculative_tokens)")
    parser.add_argument("--gamma", type=float, default=4.0, help="slot weight exp(-slot / gamma)")
    parser.add_argument("--ce-alpha", type=float, default=0.1)
    parser.add_argument("--l1-alpha", type=float, default=0.9)
    parser.add_argument("--confidence-alpha", type=float, default=1.0)
    parser.add_argument("--freeze-experts", action="store_true", help="train everything but the routed experts")
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--eval-batches", type=int, default=8)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(rank % torch.cuda.device_count())
    device = torch.device("cuda")
    torch.manual_seed(args.seed)

    draft_config = json.loads((args.init / "config.json").read_text())
    config = DeepseekV4Config.from_pretrained(args.target)
    block_size = args.block_size or draft_config["dspark_block_size"]
    with torch.device("meta"):
        model = DSparkDraft(config, draft_config)
    # FP32 units compute in FP32 internally and return their input dtype; casting their inputs would leak FP32 out.
    fp32 = MixedPrecisionPolicy(param_dtype=torch.float32, reduce_dtype=torch.float32, cast_forward_inputs=False)
    for module in model.fp32_modules():
        fully_shard(module, mp_policy=fp32)
    bf16 = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    for layer in model.layers:
        fully_shard(layer, mp_policy=bf16)
    fully_shard(model, mp_policy=bf16)
    model.to_empty(device=device)
    model.rotary_emb.init_buffers_post_meta()
    for name, buffer in model.named_buffers():
        if "tokens_per_expert" in name or "routing_confidence" in name:
            buffer.zero_()

    # Rank 0 reads the draft (and its dtypes, kept on export); every rank reads the frozen target tensors.
    full_state, dtypes = {}, {}
    if rank == 0:
        with torch.device("meta"):
            reference = DSparkDraft(config, draft_config)
        reference.to_empty(device="cpu")
        dtypes = load_draft(reference, args.init, args.target)
        full_state = {k: v.float() for k, v in reference.state_dict().items()}
        del reference
    options = StateDictOptions(full_state_dict=True, broadcast_from_rank0=True, strict=False)
    set_model_state_dict(model, full_state, options=options)
    del full_state
    index = json.loads((args.target / "model.safetensors.index.json").read_text())["weight_map"]
    for name, buffer in (
        ("embed.weight", model.embed),
        ("head.weight", model.lm_head),
        ("norm.weight", model.target_norm),
    ):
        with safe_open(args.target / index[name], framework="pt", device=str(device)) as f:
            buffer.copy_(f.get_tensor(name))

    if args.freeze_experts:
        for layer in model.layers:
            layer.mlp.experts.requires_grad_(False)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay)
    if rank == 0:
        trainable = sum(p.numel() for p in params)
        print(f"trainable params {trainable / 1e9:.2f}B of {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B")

    train = list_segments(args.data, heldout=False)
    # Held-out segments per data source (named after its segments dir), evaluated separately.
    heldout = {Path(spec.split(":")[0]).name: list_segments([spec], heldout=True) for spec in args.data}
    heldout = {name: segments for name, segments in heldout.items() if segments}
    if rank == 0:
        sizes = {name: len(segments) for name, segments in heldout.items()}
        print(f"{len(train)} train segments, held-out segments {sizes}", flush=True)
    loader_kwargs = dict(batch_size=None, num_workers=4, pin_memory=True, prefetch_factor=4)
    stream_kwargs = dict(
        block_size=block_size,
        noise_id=draft_config["dspark_noise_token_id"],
        window=args.window,
        segments_per_step=args.segments_per_step,
        max_anchors=args.max_anchors,
        gamma=args.gamma,
        rank=rank,
        world=world,
    )
    train_iter = iter(DataLoader(SegmentStream(train, **stream_kwargs, seed=args.seed), **loader_kwargs))
    loss_kwargs = dict(ce_alpha=args.ce_alpha, l1_alpha=args.l1_alpha, confidence_alpha=args.confidence_alpha)

    def evaluate() -> dict:
        results = {}
        with torch.no_grad():
            for name, segments in heldout.items():
                stream = SegmentStream(segments, **stream_kwargs, seed=12345)
                totals = []
                for _, batch in zip(range(args.eval_batches), stream):
                    batch = batch.to(device)
                    totals.append(reduce_stats(*model(batch, **loss_kwargs), batch, block_size))
                results[name] = {k: np.mean([t[k] for t in totals], axis=0).tolist() for k in totals[0]}
        return results

    def save(step: int) -> None:
        state = get_model_state_dict(model, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
        if rank == 0:
            out = draft_state_dict(state, model.num_stages)
            save_draft({k: v.to(dtypes[k]) for k, v in out.items()}, args.out / f"step_{step}", draft_config)
            print(f"saved {args.out / f'step_{step}'}", flush=True)
        dist.barrier()

    log = None
    if rank == 0:
        args.out.mkdir(parents=True, exist_ok=True)
        log = open(args.out / "metrics.jsonl", "a")
    if heldout:
        metrics = evaluate()
        if rank == 0:
            print(f"step 0 eval {json.dumps(metrics)}", flush=True)
            log.write(json.dumps({"step": 0, "eval": metrics}) + "\n")
    start = time.time()
    for step in range(args.steps):
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step, args)
        batch = next(train_iter).to(device)
        loss, stats, accept = model(batch, **loss_kwargs)
        denom = batch.weights.sum().clone()
        dist.all_reduce(denom)
        (loss / denom * world).backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm)
        grad_norm = (grad_norm.full_tensor() if hasattr(grad_norm, "full_tensor") else grad_norm).item()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        metrics = reduce_stats(loss, stats, accept, batch, block_size)
        if rank == 0:
            record = {"step": step + 1, "lr": lr_at(step, args), "grad_norm": grad_norm, **metrics}
            record["elapsed"] = time.time() - start
            log.write(json.dumps(record) + "\n")
            log.flush()
            if step % 10 == 0:
                print(json.dumps(record), flush=True)
        if heldout and (step + 1) % args.eval_every == 0:
            metrics = evaluate()
            if rank == 0:
                print(f"step {step + 1} eval {json.dumps(metrics)}", flush=True)
                log.write(json.dumps({"step": step + 1, "eval": metrics}) + "\n")
        if (step + 1) % args.save_every == 0 or step + 1 == args.steps:
            save(step + 1)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
