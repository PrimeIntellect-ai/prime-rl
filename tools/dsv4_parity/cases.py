"""Deterministic targets shared by all eight inference ranks and the trainer."""

import random
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import torch


@dataclass(frozen=True)
class Case:
    prompt: str
    length: int
    batch: int = 1
    steps: int = 1

    @property
    def name(self):
        return f"{self.prompt}-{self.length}-b{self.batch}-d{self.steps}"


CASES = [
    *(Case("random", n) for n in (127, 511, 2051)),
    *(Case("code", n) for n in (63, 128, 255, 256, 1023, 2047, 2052, 3071, 4095, 8190)),
    Case("code", 2045, steps=8),
    *(Case("code", n, batch=8) for n in (127, 511, 2051, 4095)),
]


def load(path: Path):
    return torch.load(path, map_location="cpu", weights_only=True)


@cache
def tokenizer(checkpoint):
    from transformers import PreTrainedTokenizerFast

    return PreTrainedTokenizerFast.from_pretrained(checkpoint, local_files_only=True)


def tokens(length):
    rng = random.Random(24601)
    return [0] + [rng.randrange(1000, 80000) for _ in range(length - 1)]


def code_tokens(checkpoint, n):
    tok = tokenizer(checkpoint)
    header = "<｜begin▁of▁sentence｜><｜User｜>Review this Python module. Which function returns the wrong value?\n```python\n"
    end = "\n```\nExplain your answer.<｜Assistant｜><think>"
    lines = [f"def add_{i}(x):\n    return x + {i + (i == 5)}\n" for i in range(n // 8 + 10)]

    def enc(x):
        return tok.encode(x, add_special_tokens=False)

    suffix = enc(end)
    out = enc(header + "".join(lines))[: n - len(suffix)] + suffix
    assert len(out) == n
    return out


BACKWARD = Case("random", 511)
SINGLES = [Case(c.prompt, c.length) for c in CASES if c.batch > 1 and Case(c.prompt, c.length) not in CASES]
