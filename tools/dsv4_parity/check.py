"""Fail on any changed logit before temperature, sampling or filtering."""

import argparse
from pathlib import Path

import torch
from cases import BACKWARD, CASES, Case, load


def compare(label, a, b):
    assert a.shape == b.shape and a.shape[-1] == 129280, label
    if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
        raise ValueError(f"{label} has nonfinite logits")
    if not torch.equal(a, b):
        p = a.double().log_softmax(-1)
        q = b.double().log_softmax(-1)
        kl = (p.exp() * (p - q)).sum(-1).max()
        raise AssertionError(f"{label} changed={(a != b).sum()} max_abs={(a - b).abs().max()} max_KL={kl}")


def check(root):
    torch.set_num_threads(2)
    for case in CASES:
        ids, routes, logits = load(root / f"{case.name}.pt")
        n = case.steps
        assert len(ids) == case.length + n
        assert routes.shape == (len(ids), 43, 6)
        assert logits.shape == (2 * n + 1, 129280)
        # Row zero scores the prompt. Next come n cached steps and n fresh prefills.
        compare(f"{case.name} decode vs prefill", logits[1 : n + 1], logits[n + 1 :])
        if case.batch > 1:
            single = Case(case.prompt, case.length)
            single_ids, _, alone = load(root / f"{single.name}.pt")
            assert ids == single_ids
            compare(f"{case.name} mixed vs alone", logits, alone)
        modes = ["computed", "replayed"]
        if case == BACKWARD:
            modes.append("backward")
        for mode in modes:
            trainer = torch.stack([load(root / f"{case.name}.{mode}.{i}") for i in range(n + 1)])
            compare(f"{case.name} inference vs trainer ({mode})", logits[: n + 1], trainer)
        print(case.name, "exact", *modes)
    print(f"PASS {len(CASES)} cases, {sum(c.steps for c in CASES)} decode positions per route mode")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", type=Path)
    check(parser.parse_args().captures)
