"""bench_ops.py cases: Muon's AdamW update over one rank's real AdamW tensor list, main's compiled foreach AdamW
against torch's fused AdamW as this branch calls it.

ADAMW_ARGS is an arg_log record file of main's `_adamw_` (run.sh with the arg_log hook, ARG_LOG_TENSOR_LAYOUT=1). Its
first call's params, grads, momentum and variance are rebuilt here with their shapes, strides, storage offsets and
shared storages (the gradients are views into FSDP's reduce-scatter outputs), filled with random values.

    ADAMW_ARGS=<run>/arg_log/args_rank0.jsonl uv run --no-sync python bench_ops.py adamw_cases.py --rep 2000
"""

import json
import math
import os

import torch
from torch import Tensor
from torch.optim.adamw import adamw

LR, BETA1, BETA2, WEIGHT_DECAY, EPSILON, STEP = 1e-6, 0.9, 0.95, 0.01, 1e-8, 10


@torch.compile(dynamic=True)
def main_adamw_(
    X: list[Tensor],
    G: list[Tensor],
    M: list[Tensor],
    V: list[Tensor],
    lr: Tensor,
    beta1: Tensor,
    beta2: Tensor,
    weight_decay: Tensor,
    step: Tensor,
    epsilon: Tensor,
) -> None:
    """main's `_adamw_` at 940e0ccec, verbatim."""
    G = [g.to(M[0].dtype) for g in G]
    torch._foreach_lerp_(M, G, [1 - beta1] * len(X))
    torch._foreach_lerp_(V, [g.to(V[0].dtype) for g in torch._foreach_mul(G, G)], [1 - beta2] * len(X))
    denom = torch._foreach_sqrt(V)
    torch._foreach_div_(denom, (1 - beta2**step).sqrt())
    torch._foreach_add_(denom, [epsilon] * len(X))
    torch._foreach_mul_(X, 1 - lr * weight_decay)
    update = torch._foreach_div(M, denom)
    torch._foreach_mul_(update, lr / (1 - beta1**step))
    torch._foreach_sub_(X, update)


def _rebuild(lists: list[list[dict]]) -> list[list[Tensor]]:
    extents: dict[int, int] = {}
    dtypes: dict[int, torch.dtype] = {}
    for records in lists:
        for r in records:
            end = r["offset"] + 1 + sum((size - 1) * stride for size, stride in zip(r["shape"], r["stride"]))
            extents[r["storage"]] = max(extents.get(r["storage"], 0), end if math.prod(r["shape"]) else 0)
            dtypes[r["storage"]] = getattr(torch, r["tensor"].removeprefix("torch."))
    storages = {
        index: torch.rand(extent, dtype=dtypes[index], device="cuda") + 0.5 for index, extent in extents.items()
    }
    return [
        [storages[r["storage"]].as_strided(r["shape"], r["stride"], r["offset"]) for r in records] for records in lists
    ]


def cases():
    with open(os.environ["ADAMW_ARGS"]) as f:
        record = json.loads(f.readline())
    X, G, M, V = _rebuild(record["args"][:4])
    hyperparameters = [torch.tensor(v) for v in (LR, BETA1, BETA2, WEIGHT_DECAY, STEP, EPSILON)]
    step_buffer = torch.empty(len(X), dtype=torch.float32, device="cuda")
    steps = list(step_buffer.unbind())

    def compiled():
        main_adamw_(X, G, M, V, *hyperparameters)

    def fused():
        step_buffer.fill_(STEP - 1)
        adamw(
            X,
            G,
            M,
            V,
            [],
            steps,
            fused=True,
            amsgrad=False,
            beta1=BETA1,
            beta2=BETA2,
            lr=LR,
            weight_decay=WEIGHT_DECAY,
            eps=EPSILON,
            maximize=False,
        )

    nbytes = sum(t.numel() * t.element_size() for t in X) * 7
    name = f"AdamW group, {len(X)} tensors, {sum(t.numel() for t in X) / 1e6:.1f}M elements per rank"
    return [(name, {"compiled foreach (main)": compiled, "fused (branch)": fused}, {"bytes": nbytes})]
