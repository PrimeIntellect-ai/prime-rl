"""The DFlash drafter trained next to the policy in the RL trainer.

At the start of a step, `begin_step` samples each micro batch's anchors, all-reduces the decay-weighted count of
supervised slots over the data-parallel ranks, and gathers the policy's embedding and LM head, which the drafter
shares as vLLM serves it. For each micro batch, the capture records the target layer outputs during the policy's
forward, and `DraftStep.loss` drafts from them; the trainer adds that loss to the policy's before the one backward.
After the backward the drafter is clipped on its own norm and stepped by its own optimizer, and every
`publish_interval` steps it is published to `draft/step_N` in the run directory, where the orchestrator can serve it.
"""

import json
from collections.abc import Callable
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors.torch import load_file
from torch import Tensor, nn
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_model_state_dict,
    get_state_dict,
    set_model_state_dict,
    set_state_dict,
)
from torch.distributed.checkpoint.stateful import Stateful
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.distributed.tensor import DTensor
from torch.optim import AdamW, Optimizer
from torch.optim.lr_scheduler import LRScheduler
from transformers import Qwen3Config

from prime_rl.configs.components.trainer.draft import DraftConfig
from prime_rl.configs.components.trainer.optim import AdamWConfig, MuonConfig
from prime_rl.trainer.draft.capture import LayerOutputCapture
from prime_rl.trainer.draft.dflash import (
    IGNORE_INDEX,
    DFlashDraftModel,
    block_labels,
    export_dflash_draft,
    sample_anchors,
)
from prime_rl.trainer.draft.loss import draft_loss, draft_loss_denominator
from prime_rl.trainer.vlm import get_language_model
from prime_rl.utils.pathing import get_draft_dir, get_step_path


class DraftCheckpointState(Stateful):
    """The drafter's weights and, unless left out, its optimizer state, saved in the trainer checkpoint next to the
    policy's."""

    def __init__(self, model: nn.Module, optimizer: Optimizer, optimizer_state: bool):
        self.model = model
        self.optimizer = optimizer
        self.optimizer_state = optimizer_state

    def state_dict(self) -> dict:
        if not self.optimizer_state:
            return {"model": get_model_state_dict(self.model)}
        model_state_dict, optimizer_state_dict = get_state_dict(self.model, [self.optimizer])
        return {"model": model_state_dict, "optimizer": optimizer_state_dict}

    def load_state_dict(self, state_dict: dict) -> None:
        if not self.optimizer_state:
            set_model_state_dict(self.model, state_dict["model"])
            return
        # The hyperparameters (lr, and the scheduler's initial_lr) are this run's, as for the policy
        optimizer_state_dict = state_dict["optimizer"]
        optimizer_state_dict["param_groups"] = [
            {**loaded, **{key: value for key, value in live.items() if key != "params"}}
            for loaded, live in zip(optimizer_state_dict["param_groups"], self.optimizer.param_groups, strict=True)
        ]
        set_state_dict(
            self.model,
            [self.optimizer],
            model_state_dict=state_dict["model"],
            optim_state_dict=optimizer_state_dict,
        )


class DraftTraining:
    """The drafter, FSDP-sharded on `mesh` like the policy's dense layers, with its optimizer and scheduler, and the
    capture of the policy layers it reads."""

    def __init__(
        self,
        config: DraftConfig,
        policy: nn.Module,
        optim: AdamWConfig | MuonConfig,
        mesh: DeviceMesh,
        loss_group: dist.ProcessGroup,
        mp_policy: MixedPrecisionPolicy,
        device: torch.device,
        make_scheduler: Callable[[Optimizer], LRScheduler],
    ):
        self.config = config
        self.loss_group = loss_group
        self.device = device
        # FSDP averages the gradients over the mesh; the loss is already a mean over every rank's slots
        self.gradient_divide_factor = mesh.size()
        self.compute_dtype = mp_policy.param_dtype or torch.float32
        self.served_config = config.path / "config.json"
        draft_config = Qwen3Config(**json.loads(self.served_config.read_text()))
        language_model = get_language_model(policy)
        if draft_config.num_target_layers != len(language_model.layers):
            raise ValueError(
                f"The drafter at {config.path} targets a model with {draft_config.num_target_layers} layers, the "
                f"policy has {len(language_model.layers)}"
            )
        self.embedding, self.lm_head = language_model.embed_tokens, policy.lm_head

        with torch.device("meta"):
            self.model = DFlashDraftModel(draft_config)
        # z-lab id i is the output of decoder layer i (HF hidden_states[i + 1], see `hidden_state_indices`)
        self.capture = LayerOutputCapture(language_model.layers, self.model.target_layer_ids)
        for layer in self.model.layers:
            fully_shard(layer, mesh=mesh, mp_policy=mp_policy)
        fully_shard(self.model, mesh=mesh, mp_policy=mp_policy)
        self.model.to_empty(device=device)
        set_model_state_dict(
            self.model, load_file(config.path / "model.safetensors"), options=StateDictOptions(full_state_dict=True)
        )
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=config.lr,
            betas=(optim.betas1, optim.betas2),
            eps=optim.eps,
            weight_decay=optim.weight_decay,
            fused=True,
        )
        self.scheduler = make_scheduler(self.optimizer)
        self.published_step: int | None = None
        self.current_step: DraftStep | None = None
        """The step `begin_step` started last."""

    def begin_step(self, micro_batches: list[dict], step: int) -> "DraftStep":
        """Anchors and labels of each micro batch, the global loss denominator, and the policy's embedding and LM
        head for one step. Every rank calls it: it all-reduces, and gathers a sharded policy's weights."""
        generator = torch.Generator().manual_seed(step)
        block_size = self.model.block_size
        anchors, labels, num_anchors = [], [], 0
        for micro_batch in micro_batches:
            seq_lens, loss_mask = micro_batch["seq_lens"], micro_batch["loss_mask"]
            row_anchors = sample_anchors(seq_lens, loss_mask, self.config.num_anchors, generator)
            num_anchors += len(row_anchors)
            if len(row_anchors) > 0:
                row_labels = block_labels(micro_batch["input_ids"], seq_lens, loss_mask, row_anchors, block_size)
            else:
                # The drafter still runs, on one block that supervises nothing, so that every rank issues the same
                # FSDP collectives
                row_anchors = torch.zeros(1, dtype=torch.long)
                row_labels = torch.full((1, block_size), IGNORE_INDEX)
            anchors.append(row_anchors)
            labels.append(row_labels)
        denominator = sum(draft_loss_denominator(row_labels, self.config.gamma) for row_labels in labels)
        denominator = denominator.to(self.device)
        dist.all_reduce(denominator, group=self.loss_group)
        embed_weight, head_weight = self._policy_weights()
        self.current_step = DraftStep(self, anchors, labels, num_anchors, denominator, embed_weight, head_weight)
        return self.current_step

    def _policy_weights(self) -> tuple[Tensor, Tensor]:
        """The policy's embedding and LM head, whole and in the compute dtype, as vLLM shares them with the drafter.
        The LM head keeps the drafter's vocabulary: rows past it are checkpoint padding."""
        with torch.no_grad():
            embed_weight = self._full(self.embedding.weight)
            if self.lm_head.weight is self.embedding.weight:
                head_weight = embed_weight
            else:
                head_weight = self._full(self.lm_head.weight)
        return embed_weight, head_weight[: self.model.config.vocab_size]

    def _full(self, weight: Tensor) -> Tensor:
        return (weight.full_tensor() if isinstance(weight, DTensor) else weight).to(self.compute_dtype)

    def clip_grad_norm_(self, max_norm: float | None) -> Tensor:
        """Undo FSDP's average over the mesh, then clip the drafter's gradients to `max_norm` on their own norm.
        Returns that norm before clipping."""
        grads = [param.grad for param in self.model.parameters() if param.grad is not None]
        torch._foreach_mul_([grad.to_local() for grad in grads], self.gradient_divide_factor)
        norm = torch.nn.utils.get_total_norm(grads)
        norm = norm.full_tensor() if isinstance(norm, DTensor) else norm
        if max_norm is not None:
            torch.nn.utils.clip_grads_with_norm_(self.model.parameters(), max_norm, norm)
        return norm

    def step(self) -> None:
        self.optimizer.step()
        self.optimizer.zero_grad()
        self.scheduler.step()

    def checkpoint_state(self, optimizer_state: bool) -> DraftCheckpointState:
        return DraftCheckpointState(self.model, self.optimizer, optimizer_state)

    def maybe_publish(self, step: int, output_dir: Path) -> None:
        if step % self.config.publish_interval == 0:
            self.publish(step, output_dir)

    def publish(self, step: int, output_dir: Path) -> None:
        """Write the drafter as vLLM serves it to `draft/step_{step}` in `output_dir`, unless it was published at
        this step already. Every rank calls it."""
        if step == self.published_step:
            return
        export_dflash_draft(self.model, get_step_path(get_draft_dir(output_dir), step), self.served_config)
        self.published_step = step


class DraftStep:
    """One step's drafting inputs (see `DraftTraining.begin_step`)."""

    def __init__(
        self,
        training: DraftTraining,
        anchors: list[Tensor],
        labels: list[Tensor],
        num_anchors: int,
        denominator: Tensor,
        embed_weight: Tensor,
        head_weight: Tensor,
    ):
        self.training = training
        self.anchors = anchors
        self.labels = labels
        self.num_anchors = num_anchors
        """Anchors sampled on this rank, without the placeholder blocks of micro batches that have none."""
        self.denominator = denominator
        self.embed_weight = embed_weight
        self.head_weight = head_weight
        self.loss_sum = torch.zeros((), device=denominator.device)

    def loss(self, micro_step: int, input_ids: Tensor, position_ids: Tensor, seq_lens: Tensor) -> Tensor:
        """The drafter's loss on micro batch `micro_step`, from the layer outputs captured in the policy's forward
        on it. Summed over the ranks and micro batches of the step, it is the mean over their supervised slots."""
        training = self.training
        hidden = training.model(
            target_hidden=training.capture.collect(),
            input_ids=input_ids,
            position_ids=position_ids,
            seq_lens=seq_lens,
            anchors=self.anchors[micro_step].to(input_ids.device),
            embed_weight=self.embed_weight,
        )
        loss = draft_loss(
            hidden,
            self.labels[micro_step].to(input_ids.device),
            self.head_weight,
            training.config.gamma,
            self.denominator,
            training.config.chunk_size,
        )
        self.loss_sum += loss.detach()
        return loss

    def metrics(self, grad_norm: Tensor) -> dict[str, float]:
        """The step's drafter loss, anchors and supervised slots over every data-parallel rank, and `grad_norm`, the
        drafter's gradient norm before clipping. Every rank calls it: it all-reduces."""
        supervised_slots = sum(int((labels != IGNORE_INDEX).sum()) for labels in self.labels)
        totals = torch.tensor([self.num_anchors, supervised_slots], dtype=torch.float64, device=self.loss_sum.device)
        totals = torch.cat([self.loss_sum.double().reshape(1), totals])
        dist.all_reduce(totals, group=self.training.loss_group)
        loss, anchors, supervised_slots = totals.tolist()
        return {
            "draft/loss": loss,
            "draft/grad_norm": grad_norm.item(),
            "draft/anchors": anchors,
            "draft/supervised_slots": supervised_slots,
        }
