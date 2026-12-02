from dataclasses import dataclass, replace
from typing import TypedDict

import torch
from torch import Tensor

from prime_rl.trainer.data import Batch, Sample, cat_collate
from prime_rl.trainer.sft.system_one.data import ReadQuestion


@dataclass(frozen=True)
class DecisionLossInputs:
    questions: list[ReadQuestion]
    option_slots: Tensor  # each option's flat index in a [questions, max options] grid
    labelled: Tensor  # indices into questions of those with a target
    targets: Tensor  # float32 [labelled, max options], zero-padded

    num_labelled = property(lambda self: self.labelled.numel())

    def _map(self, fn) -> "DecisionLossInputs":
        return replace(self, **{name: fn(getattr(self, name)) for name in ("option_slots", "labelled", "targets")})

    def pin_memory(self) -> "DecisionLossInputs":
        return self._map(Tensor.pin_memory)

    def to(self, device) -> "DecisionLossInputs":
        return self._map(lambda tensor: tensor.to(device, non_blocking=True))


def build_decision_loss_inputs(sample_lens: list[int], sample_data: list[dict]) -> DecisionLossInputs:
    questions, targets, offset = [], [], 0
    for sample_len, record in zip(sample_lens, sample_data, strict=True):
        for q in record["questions"]:
            last = max(end for _, end in q["reads"])
            assert last <= sample_len, f"record {record['id']!r} has {sample_len} tokens, read up to {last}"
            reads = tuple((offset + start, offset + end) for start, end in q["reads"])
            questions.append(ReadQuestion(q["type"], tuple(q["options"]), reads, (offset, offset + sample_len)))
            targets.append(q["target"])
        offset += sample_len
    width = max(len(question.options) for question in questions)
    slots = torch.tensor([i * width + option for i, q in enumerate(questions) for option in range(len(q.options))])
    labelled = [i for i, target in enumerate(targets) if target is not None]
    padded = torch.tensor([targets[i] + [0.0] * (width - len(targets[i])) for i in labelled], dtype=torch.float32)
    return DecisionLossInputs(questions, slots, torch.tensor(labelled, dtype=torch.long), padded.reshape(-1, width))


class SystemOneBatch(Batch):
    decision_loss_inputs: DecisionLossInputs


def system_one_collate(samples: list[Sample]) -> SystemOneBatch:
    batch = cat_collate(samples)
    inputs = build_decision_loss_inputs(batch["sample_lens"].tolist(), batch["sample_data"])
    return SystemOneBatch(**{**batch, "sample_data": None}, decision_loss_inputs=inputs)


def checked_option_logits(strategy, model, hidden_states, input_ids, questions) -> Tensor:
    logits = strategy.option_logits(model, hidden_states, input_ids, questions)
    num_options = sum(len(question.options) for question in questions)
    if isinstance(logits, Tensor) and logits.is_floating_point() and logits.shape == (num_options,):
        return logits
    got = f"{logits.dtype} of shape {tuple(logits.shape)}" if isinstance(logits, Tensor) else type(logits).__name__
    raise ValueError(
        f"{type(strategy).__name__}.option_logits must return a 1-D float tensor with the {num_options} option "
        f"logits of the micro-batch's {len(questions)} questions, got {got}"
    )


DECISION_METRICS = ("ce", "brier", "accuracy")
# A dict, so that FSDP's post-forward hook finds its tensors
DecisionLossOutput = TypedDict("DecisionLossOutput", dict.fromkeys(("loss", *DECISION_METRICS), Tensor))


def decision_loss(model, hidden_states, *, strategy, inputs, input_ids, brier_weight) -> DecisionLossOutput:
    """``forward``'s ``hidden_states_fn``: soft cross-entropy plus ``brier_weight`` x Brier score in float32."""
    assert inputs.targets.dtype == torch.float32, f"targets must be float32, got {inputs.targets.dtype}"
    logits = checked_option_logits(strategy, model, hidden_states[0], input_ids[0], inputs.questions).float()
    targets, width = inputs.targets, inputs.targets.shape[-1]
    grid = logits.new_full((len(inputs.questions) * width,), float("-inf"))
    logits = grid.scatter(0, inputs.option_slots, logits).view(-1, width)[inputs.labelled]
    logp = logits.log_softmax(-1)
    # An option with target 0 adds nothing, even at a logit of -inf (padding included)
    ce = -torch.where(targets > 0, targets * logp, 0.0).sum(-1)
    brier = (logp.exp() - targets).square().sum(-1)
    # Any top option of the target counts, so a tie scores the same in any option order
    accuracy = (targets.gather(-1, logits.argmax(-1, keepdim=True)).squeeze(-1) == targets.amax(-1)).float()
    loss = ce.sum() + brier_weight * brier.sum()
    return {"loss": loss, "ce": ce.detach(), "brier": brier.detach(), "accuracy": accuracy}
