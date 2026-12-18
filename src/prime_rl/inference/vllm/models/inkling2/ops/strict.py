"""Single-worker TP1 parity diagnostic. Set INKLING2_STRICT=1 before launch."""

import os

import torch
from torch.nn import functional as F

ENABLED = os.environ.get("INKLING2_STRICT") == "1"
TILE = 160


def rows(fn, x):
    """Keep the GEMM M dimension fixed so prefill and decode use the same K reduction."""
    n = x.shape[-2]
    if n > TILE:
        return torch.cat([rows(fn, part) for part in x.split(TILE, -2)], -2)
    if n == TILE:
        return fn(x)
    return fn(F.pad(x, (0, 0, 0, TILE - n)))[..., :n, :].contiguous()


def linear(x, weight):
    if not ENABLED:
        return F.linear(x, weight)
    return rows(lambda part: F.linear(part, weight), x)


def bmm(x, weight):
    if not ENABLED:
        return torch.bmm(x, weight)
    return rows(lambda part: torch.bmm(part, weight), x)
