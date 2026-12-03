"""The Clef-Flash loss: per-question cross-entropy and Brier score over each question's own options."""

import math

import torch

from prime_rl.trainer.sft.clef_flash.loss import clef_flash_labelled, clef_flash_loss


def record(targets: list[list[float] | None], counts: list[int] | None = None) -> dict:
    """A record as its sample carries it; the loss reads only its option counts and targets."""
    counts = counts or [len(target) for target in targets]
    schema = {"question_types": [1] * len(counts), "question_spans": [], "option_spans": [], "option_counts": counts}
    return {"id": "r", "len": 0, "joint_schema": schema, "targets": targets}


# Record r: [1, 0], [0.25, 0.75], [0, 0, 1]. Record s: no label, a tie, then [1, 0, 0].
RECORDS = [
    record([[1.0, 0.0], [0.25, 0.75], [0.0, 0.0, 1.0]]),
    record([None, [0.5, 0.5], [1.0, 0.0, 0.0]], counts=[2, 2, 3]),
]
PROBS = [[0.8, 0.2], [0.75, 0.25], [0.25, 0.25, 0.5], [0.9, 0.1], [0.2, 0.8], [0.5, 0.25, 0.25]]


def logits_of(probs: list[list[float]]) -> torch.Tensor:
    """The log of the distributions, flat, in float64 so that the loss has to cast them."""
    return torch.tensor([p for dist in probs for p in dist], dtype=torch.float64).log().requires_grad_()


def test_values_with_a_tie():
    result = clef_flash_loss(logits_of(PROBS), RECORDS, brier_weight=0.1)
    ce = [
        -math.log(0.8),
        -(0.25 * math.log(0.75) + 0.75 * math.log(0.25)),
        -math.log(0.5),
        -(0.5 * math.log(0.2) + 0.5 * math.log(0.8)),
        -math.log(0.5),
    ]
    brier = [0.08, 0.5, 0.375, 0.18, 0.375]
    torch.testing.assert_close(result.loss, torch.tensor(sum(ce) + 0.1 * sum(brier)))
    torch.testing.assert_close(result.ce, torch.tensor(sum(ce)))
    torch.testing.assert_close(result.brier, torch.tensor(sum(brier)))
    # team is wrong in r, and right in s at either option of its tied target
    assert result.correct.item() == 4.0
    assert result.count.item() == 5 and result.count.dtype == torch.int64
    assert not result.ce.requires_grad and not result.brier.requires_grad


def reference(logits: torch.Tensor, records: list[dict], brier_weight: float) -> torch.Tensor:
    """Each record alone, each labelled question's softmax over its own options."""
    loss, offset = torch.zeros((), dtype=torch.float64), 0
    for rec in records:
        for count, target in zip(rec["joint_schema"]["option_counts"], rec["targets"]):
            question = logits[offset : offset + count]
            offset += count
            if target is None:
                continue
            p, target = question.softmax(-1), torch.tensor(target, dtype=torch.float64)
            loss = loss - (target * p.log()).sum() + brier_weight * (p - target).square().sum()
    return loss


def test_equals_a_per_record_reference():
    torch.manual_seed(0)
    records = [
        record([[0.0, 1.0, 0.0, 0.0], None, [0.2, 0.3, 0.5]], counts=[4, 2, 3]),
        record([[1.0, 0.0]]),
        record([None, [0.1, 0.0, 0.0, 0.0, 0.9]], counts=[3, 5]),
    ]
    logits = torch.randn(19, dtype=torch.float64, requires_grad=True)
    result = clef_flash_loss(logits, records, brier_weight=0.3)
    result.loss.backward()
    grad, logits.grad = logits.grad.clone(), None

    expected = reference(logits, records, brier_weight=0.3)
    expected.backward()
    torch.testing.assert_close(result.loss.double(), expected, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(grad, logits.grad, rtol=1e-5, atol=1e-6)
    assert result.count.item() == 4
    # Unlabelled questions get no gradient
    assert grad[4:6].abs().sum() == 0 and grad[11:14].abs().sum() == 0


def test_finite_at_minus_inf_on_options_with_target_zero():
    # Probability 0 on false in r's first question and on levels 0 and 1 in its third, whose targets are 0 there
    probs = [[1.0, 0.0], [0.75, 0.25], [0.0, 0.0, 1.0], [0.9, 0.1], [0.2, 0.8], [0.5, 0.25, 0.25]]
    logits = logits_of(probs)
    result = clef_flash_loss(logits, RECORDS, brier_weight=0.1)
    result.loss.backward()

    ce = -(0.25 * math.log(0.75) + 0.75 * math.log(0.25)) - (0.5 * math.log(0.2) + 0.5 * math.log(0.8)) - math.log(0.5)
    brier = 0.5 + 0.18 + 0.375
    torch.testing.assert_close(result.loss, torch.tensor(ce + 0.1 * brier))
    assert torch.isfinite(logits.grad).all()


def test_without_labels_the_gradient_is_zero():
    records = [record([None, None, None], counts=[2, 2, 3]), record([None, None, None], counts=[2, 2, 3])]
    logits = logits_of(PROBS)
    result = clef_flash_loss(logits, records, brier_weight=0.1)
    result.loss.backward()

    assert result.loss.item() == 0.0 and result.count.item() == 0
    assert result.ce.item() == result.brier.item() == result.correct.item() == 0.0
    assert torch.equal(logits.grad, torch.zeros_like(logits))


def test_clef_flash_labelled():
    assert clef_flash_labelled(RECORDS) == 5
    assert clef_flash_labelled([record([None], counts=[2])]) == 0
