from dataclasses import dataclass, replace

import torch
from torch import Tensor, nn
from transformers import PretrainedConfig, PreTrainedTokenizer

from prime_rl.configs.pretrain import PretrainConfig
from prime_rl.configs.sft import SFTConfig, SFTDataConfig
from prime_rl.trainer.sft.data import SFTDataset, load_sft_dataset
from prime_rl.trainer.sft.system_one.data import PackedQuestion, SystemOneSource, check_records, get_strategy_cls
from prime_rl.trainer.utils import TensorStats
from prime_rl.trainer.world import get_world
from prime_rl.utils.act_offloading import maybe_activation_offloading


@dataclass(frozen=True)
class DecisionInputs:
    packed_questions: list[PackedQuestion]
    option_slots: Tensor  # each option's flat index in a [questions, max options] grid
    labelled: Tensor  # indices into packed_questions of those with a target
    targets: Tensor  # float32 [labelled, max options], zero-padded


def build_inputs(sample_data: list[dict]) -> DecisionInputs:
    """The decision loss inputs of a packed row, from the ``sample_data`` of its samples in pack order."""
    packed_questions, targets, offset = [], [], 0
    for record in sample_data:
        for q in record["questions"]:
            read_spans = [(offset + start, offset + end) for start, end in q["read_spans"]]
            record_span = (offset, offset + record["len"])
            packed_questions.append(PackedQuestion(q["type"], q["options"], read_spans, record_span))
            targets.append(q["target"])
        offset += record["len"]
    width = max(len(q.options) for q in packed_questions)
    slots = torch.tensor([i * width + j for i, q in enumerate(packed_questions) for j in range(len(q.options))])
    labelled = [i for i, target in enumerate(targets) if target is not None]
    padded = torch.tensor([targets[i] + [0.0] * (width - len(targets[i])) for i in labelled], dtype=torch.float32)
    return DecisionInputs(packed_questions, slots, torch.tensor(labelled, dtype=torch.long), padded.reshape(-1, width))


def decision_loss(logits: Tensor, inputs: DecisionInputs, brier_weight: float) -> dict[str, Tensor]:
    """Summed soft cross-entropy plus ``brier_weight`` x Brier score over the labelled questions, in float32."""
    targets, width = inputs.targets, inputs.targets.shape[-1]
    grid = logits.new_full((len(inputs.packed_questions) * width,), float("-inf"), dtype=torch.float32)
    logits = grid.scatter(0, inputs.option_slots, logits.float()).view(-1, width)[inputs.labelled]
    logp = logits.log_softmax(-1)
    # An option with target 0 adds nothing, even at a logit of -inf (padding included)
    ce = -torch.where(targets > 0, targets * logp, 0.0).sum(-1)
    brier = (logp.exp() - targets).square().sum(-1)
    # Any top option of the target counts, so a tie scores the same in any option order
    accuracy = (targets.gather(-1, logits.argmax(-1, keepdim=True)).squeeze(-1) == targets.amax(-1)).float()
    loss = ce.sum() + brier_weight * brier.sum()
    return {"loss": loss, "ce": ce.detach(), "brier": brier.detach(), "accuracy": accuracy}


class SystemOne:
    """Training on ``[data.system_one]`` records: the model's strategy, the datasets and the decision loss."""

    def __init__(self, config: SFTConfig, tokenizer: PreTrainedTokenizer, model_config: PretrainedConfig):
        refusals = {
            "model.cp > 1": config.model.cp > 1,
            "[model.vlm]": config.model.vlm is not None,
            "[model.lora]": config.model.lora is not None,
            "[data.fake]": config.data.fake is not None,
            "[eval]": config.eval is not None,
        }
        if refused := [name for name, condition in refusals.items() if condition]:
            raise ValueError(f"[data.system_one] does not support {', '.join(refused)}")
        self.config = config
        self.strategy = get_strategy_cls(model_config)(tokenizer, model_config)
        # Parse every record before any weights load, each rank its share
        self.raw_datasets, world = load_sft_dataset(config.data), get_world()
        checks = [(config.data, self.raw_datasets)]
        if config.val is not None:
            checks.append((config.val.data, load_sft_dataset(config.val.data)))
        for data, raw in checks:
            columns = self.columns(data)
            for source in data.source:
                check_records(raw[source.name], columns, world.rank, world.world_size, source.name, source.split)
        self.stats = TensorStats()

    def columns(self, data: SFTDataConfig):
        return (data.system_one or self.config.data.system_one).columns

    def setup_dataset(
        self, tokenizer, config: SFTDataConfig, *, dp_rank, dp_size, max_epochs=None, raw_datasets=None, **_
    ) -> SFTDataset:
        raw, columns = self.raw_datasets if raw_datasets is None else raw_datasets, self.columns(config)
        kwargs = dict(shuffle=config.shuffle, seed=config.seed, seq_len=config.seq_len)
        sources = [
            SystemOneSource(raw[s.name], self.strategy, columns, name=s.name, split=s.split, **kwargs)
            for s in config.source
        ]
        weights = [source.weight for source in config.source]
        return SFTDataset(sources, None if None in weights else weights, max_epochs, dp_rank, dp_size)

    def compute_loss(self, model: nn.Module, micro_batch: dict) -> tuple[Tensor, Tensor]:
        """Forward pass returning (decision loss sum, labelled question count)."""
        inputs = build_inputs(micro_batch["sample_data"])
        tensors = ("option_slots", "labelled", "targets")
        inputs = replace(inputs, **{k: getattr(inputs, k).pin_memory().to("cuda", non_blocking=True) for k in tensors})
        input_ids = micro_batch["input_ids"].to("cuda", non_blocking=True)
        position_ids = micro_batch["position_ids"].to("cuda", non_blocking=True)
        seq_lens = micro_batch["seq_lens"].to("cuda", non_blocking=True)

        def readout(hidden_states: Tensor) -> dict[str, Tensor]:
            logits = self.strategy.option_logits(model, hidden_states[0], input_ids[0], inputs.packed_questions)
            assert logits.shape == inputs.option_slots.shape, f"option_logits returned shape {tuple(logits.shape)}"
            return decision_loss(logits, inputs, self.config.data.system_one.brier_weight)

        # Inside the forward, before FSDP reshards the root parameters; a closure, so FSDP casts no float32 target
        with maybe_activation_offloading(self.config.model.ac_offloading, model):
            out = model(input_ids=input_ids, position_ids=position_ids, seq_lens=seq_lens, hidden_states_fn=readout)
        prefix = "loss" if torch.is_grad_enabled() else "val"
        keep = ~torch.isnan(out["loss"].detach())
        for name in ("ce", "brier", "accuracy"):
            self.stats.add(f"{prefix}/{name}", out[name], mask=keep.expand_as(out[name]))
        return out["loss"], micro_batch["loss_mask"].to("cuda", non_blocking=True).sum(dtype=torch.int64)


def setup_system_one(
    config: SFTConfig | PretrainConfig, tokenizer: PreTrainedTokenizer, model_config: PretrainedConfig
) -> SystemOne | None:
    if isinstance(config, SFTConfig) and config.data.system_one is not None:
        return SystemOne(config, tokenizer, model_config)
    return None
