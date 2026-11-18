"""Count the FP8 rounding ties in a bf16 checkpoint's expert weights and the FP8 codes a tiny update flips, for the cast
from the fp32 master (before the tie fix) and for the shipped cast from its BF16 rounding (`cast_weight`).

A master loaded from a bf16 checkpoint is BF16-exact. An element is a tie when its scaled value lies exactly halfway
between two FP8 codes, where round-to-nearest-even picks the even code. The update is ``-lr * sign`` with random signs;
"move along the update / lr" is the dot product of the change of the dequantized weight with the update direction,
divided by lr and by the number of elements (1 when the quantized weight moved exactly as the master did) or by the
number of flipped codes.

Usage: python fp8_ties.py <checkpoint dir with model.safetensors.index.json> [--layers 0 12] [--lrs 1e-9 1e-7]
"""

import argparse
import json
from pathlib import Path

import torch
import triton
import triton.language as tl
from safetensors import safe_open

from prime_rl.trainer.models.kernels.fp8_blocks import BLOCK, FP8_MAX, cast_weight


@triton.jit
def _fp32_cast_kernel(
    x_ptr, y_ptr, scale_ptr, rows, cols, FP8_MAX: tl.constexpr, INTERLEAVE: tl.constexpr, BLOCK: tl.constexpr
):
    expert = tl.program_id(0).to(tl.int64)
    pid_m = tl.program_id(1)
    pid_n = tl.program_id(2)
    row = pid_m * BLOCK + tl.arange(0, BLOCK)
    col = pid_n * BLOCK + tl.arange(0, BLOCK)
    source_row = (row // 2 + (row % 2) * (rows // 2)) if INTERLEAVE else row
    x = tl.load(x_ptr + expert * rows * cols + source_row[:, None] * cols + col[None, :]).to(tl.float32)
    amax = tl.maximum(tl.max(tl.max(tl.abs(x), axis=1), axis=0), 1e-4)
    scale = amax * (1.0 / FP8_MAX)
    y = x * (1.0 / scale)
    tl.store(y_ptr + expert * rows * cols + row[:, None] * cols + col[None, :], y)
    tl.store(scale_ptr + (expert * tl.num_programs(1) + pid_m) * tl.num_programs(2) + pid_n, scale)


def fp32_cast(weight: torch.Tensor, interleave: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The cast before the tie fix: the scaled values, the FP8 blocks and their scales, from the fp32 weight."""
    experts, rows, cols = weight.shape
    scaled = torch.empty_like(weight)
    scale = torch.empty((experts, rows // BLOCK, cols // BLOCK), dtype=torch.float32, device=weight.device)
    _fp32_cast_kernel[(experts, rows // BLOCK, cols // BLOCK)](
        weight, scaled, scale, rows, cols, FP8_MAX=FP8_MAX, INTERLEAVE=interleave, BLOCK=BLOCK, num_warps=8
    )
    return scaled, scaled.to(torch.float8_e4m3fn), scale


def ties(scaled: torch.Tensor) -> torch.Tensor:
    magnitude = scaled.abs()
    exponent = torch.frexp(magnitude)[1] - 1
    half_step = torch.ldexp(magnitude, -(torch.clamp(exponent, min=-6) - 4))
    return (magnitude > 0) & (magnitude < FP8_MAX) & (half_step == half_step.floor()) & (half_step.remainder(2) == 1)


def dequantize(data: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    experts, rows, cols = data.shape
    blocks = data.float().view(experts, rows // BLOCK, BLOCK, cols // BLOCK, BLOCK)
    return (blocks * scale.view(experts, rows // BLOCK, 1, cols // BLOCK, 1)).view(experts, rows, cols)


def interleaved(t: torch.Tensor) -> torch.Tensor:
    experts, rows, cols = t.shape
    return torch.stack((t[:, : rows // 2], t[:, rows // 2 :]), 2).reshape(experts, rows, cols)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--layers", type=int, nargs="+", default=[0, 12])
    parser.add_argument("--lrs", type=float, nargs="+", default=[1e-9, 1e-7])
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    weight_map = json.loads((args.checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
    files = {}

    def tensor(key: str) -> torch.Tensor:
        name = weight_map[key]
        if name not in files:
            files[name] = safe_open(args.checkpoint / name, "pt", device="cuda")
        return files[name].get_tensor(key)

    generator = torch.Generator(device="cuda").manual_seed(args.seed)
    for layer in args.layers:
        prefix = f"model.layers.{layer}.mlp.experts"
        num_experts = sum(1 for key in weight_map if key.startswith(f"{prefix}.") and key.endswith(".down_proj.weight"))
        gate_up = torch.stack(
            [
                torch.cat((tensor(f"{prefix}.{e}.gate_proj.weight"), tensor(f"{prefix}.{e}.up_proj.weight")))
                for e in range(num_experts)
            ]
        )
        down = torch.stack([tensor(f"{prefix}.{e}.down_proj.weight") for e in range(num_experts)])
        for name, checkpoint_weight, interleave in (("gate_up", gate_up, True), ("down", down, False)):
            master = checkpoint_weight.float().contiguous()
            scaled, data, scale = fp32_cast(master, interleave)
            shipped_data, shipped_scale = cast_weight(master, interleave)
            tie = ties(scaled)
            experts, rows, cols = master.shape
            blocks_with_tie = tie.view(experts, rows // BLOCK, BLOCK, cols // BLOCK, BLOCK).any(4).any(2)
            same = torch.equal(data.view(torch.uint8), shipped_data.view(torch.uint8)) and torch.equal(
                scale, shipped_scale
            )
            print(
                f"layer {layer} {name} {tuple(master.shape)}: ties {tie.float().mean().item():.4%} of elements, "
                f"blocks with a tie {blocks_with_tie.float().mean().item():.1%}; both casts agree on the master: {same}"
            )
            sign = torch.randint(0, 2, master.shape, generator=generator, device="cuda").float() * 2 - 1
            direction = interleaved(-sign) if interleave else -sign
            for lr in args.lrs:
                updated = (master - lr * sign).contiguous()
                moved = (updated != master).float().mean().item()
                casts = {
                    "fp32 cast": (lambda w: fp32_cast(w, interleave)[1:]),
                    "shipped cast": (lambda w: cast_weight(w, interleave)),
                }
                for cast_name, cast in casts.items():
                    before, after = cast(master), cast(updated)
                    flipped = before[0].view(torch.uint8) != after[0].view(torch.uint8)
                    step = dequantize(*after) - dequantize(*before)
                    along = (step * direction).sum().item() / lr
                    flips = flipped.sum().item()
                    print(
                        f"  lr {lr:.0e}, {cast_name}: master moved {moved:.1%} of elements, FP8 codes flipped "
                        f"{flipped.float().mean().item():.4%} (on ties {(flipped & tie).sum().item() / max(flips, 1):.1%}), "
                        f"move along the update / lr {along / master.numel():.1f} per element, "
                        f"{along / max(flips, 1):.0f} per flipped code"
                    )


if __name__ == "__main__":
    main()
