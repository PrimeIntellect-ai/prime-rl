"""CPU tests for wiring the DFlash drafter into the RL trainer (`prime_rl.trainer.draft.runtime`).

The policy is a tiny dense HF Qwen3; the drafter is FSDP-sharded on a CPU mesh, as the trainer shards it on the GPUs.
"""

import copy
import json

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy
from torch.distributed.tensor import DTensor
from torch.optim.lr_scheduler import LambdaLR
from transformers import Qwen3Config, Qwen3ForCausalLM

from prime_rl.configs.components.trainer.draft import DraftConfig
from prime_rl.configs.components.trainer.optim import AdamWConfig
from prime_rl.trainer.draft.dflash import DFlashDraftModel, export_dflash_draft
from prime_rl.trainer.draft.runtime import DraftTraining
from prime_rl.utils.specdec import check_draft_swap

VOCAB, HIDDEN, POLICY_LAYERS, TARGET_LAYER_IDS = 48, 32, 4, [0, 2]


def tiny_policy(seed: int = 0) -> Qwen3ForCausalLM:
    torch.manual_seed(seed)
    config = Qwen3Config(
        vocab_size=VOCAB,
        hidden_size=HIDDEN,
        intermediate_size=64,
        num_hidden_layers=POLICY_LAYERS,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
    )
    return Qwen3ForCausalLM(config)


@pytest.fixture
def served_draft(tmp_path):
    """A served drafter directory (config.json and model.safetensors) for `tiny_policy`, in z-lab's layout."""
    config = Qwen3Config(
        vocab_size=VOCAB,
        hidden_size=HIDDEN,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        rope_parameters={"rope_theta": 10000.0, "rope_type": "default"},
        layer_types=["sliding_attention", "full_attention"],
        use_sliding_window=True,
        sliding_window=4,
        max_window_layers=2,
        num_target_layers=POLICY_LAYERS,
        dflash_config={"block_size": 4, "mask_token_id": VOCAB - 1, "target_layer_ids": TARGET_LAYER_IDS},
    )
    config_path = tmp_path / "draft_config.json"
    config_path.write_text(json.dumps(config.to_dict()))
    torch.manual_seed(1)
    export_dflash_draft(DFlashDraftModel(config), tmp_path / "served", served_config=config_path)
    return tmp_path / "served"


@pytest.fixture
def single_rank(tmp_path):
    dist.init_process_group("gloo", store=dist.FileStore(str(tmp_path / "store"), 1), rank=0, world_size=1)
    yield init_device_mesh("cpu", (1,))
    dist.destroy_process_group()


def draft_training(served, policy, mesh, lr=1e-3) -> DraftTraining:
    return DraftTraining(
        DraftConfig(path=served, lr=lr, num_anchors=4, gamma=4.0, chunk_size=5, publish_interval=2),
        policy,
        AdamWConfig(weight_decay=0.0),
        mesh=mesh,
        loss_group=mesh.get_group(),
        mp_policy=MixedPrecisionPolicy(),
        device=torch.device("cpu"),
        make_scheduler=lambda optimizer: LambdaLR(optimizer, lambda step: 1.0),
    )


def micro_batch() -> dict:
    """A packed row of two documents, each a 4-token prompt and a response."""
    loss_mask = torch.zeros(1, 20, dtype=torch.bool)
    loss_mask[0, 4:9] = True
    loss_mask[0, 13:20] = True
    torch.manual_seed(2)
    return {
        "input_ids": torch.randint(0, VOCAB - 1, (1, 20)),
        "position_ids": torch.cat([torch.arange(9), torch.arange(11)]).unsqueeze(0),
        "seq_lens": torch.tensor([9, 11]),
        "loss_mask": loss_mask,
    }


def policy_loss(policy, batch) -> torch.Tensor:
    """A stand-in for the RL loss: the policy's log-likelihood of the supervised tokens."""
    logits = policy(input_ids=batch["input_ids"], position_ids=batch["position_ids"]).logits
    logprobs = logits[0, :-1].log_softmax(-1).gather(-1, batch["input_ids"][0, 1:, None])[:, 0]
    return -(logprobs * batch["loss_mask"][0, 1:]).sum()


def train_micro_batch(draft, policy, batch) -> None:
    """One micro batch the way the trainer runs it: capture during the policy forward, both losses, one backward."""
    draft_step = draft.begin_step([batch], step=1)
    draft.capture.arm()
    loss = policy_loss(policy, batch)
    draft_loss = draft_step.loss(0, batch["input_ids"], batch["position_ids"], batch["seq_lens"])
    (loss + draft_loss).backward()


def test_draft_leaves_policy_gradients_clip_and_update_unchanged(single_rank, served_draft):
    """The drafter is its own module with its own optimizer and clip: the policy's gradients, gradient norm, clipped
    gradients and update are bitwise the same with and without it."""
    alone, policy = tiny_policy(), tiny_policy()
    draft = draft_training(served_draft, policy, single_rank)
    batch = micro_batch()

    policy_loss(alone, batch).backward()
    train_micro_batch(draft, policy, batch)
    for (name, a), b in zip(alone.named_parameters(), policy.parameters(), strict=True):
        assert torch.equal(a.grad, b.grad), name

    draft_norm = draft.clip_grad_norm_(max_norm=1e-3)
    assert draft_norm > 1e-3
    clipped = torch.nn.utils.get_total_norm([p.grad for p in draft.model.parameters()]).full_tensor()
    torch.testing.assert_close(clipped, torch.tensor(1e-3), rtol=1e-4, atol=0)

    norms = [torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1e-3) for model in (alone, policy)]
    assert torch.equal(*norms) and not torch.equal(norms[1], draft_norm)
    optimizers = [torch.optim.AdamW(model.parameters(), lr=1e-2) for model in (alone, policy)]
    for optimizer in optimizers:
        optimizer.step()
    draft.step()
    for (name, a), b in zip(alone.named_parameters(), policy.parameters(), strict=True):
        assert torch.equal(a, b), name


def test_checkpoint_round_trips_draft_state_and_export_passes_swap_check(single_rank, served_draft, tmp_path):
    """The drafter's weights and AdamW state load back into a fresh drafter, as on resume, and its export is the
    served directory's layout: z-lab's config.json byte for byte and the same tensor index."""
    policy = tiny_policy()
    draft = draft_training(served_draft, policy, single_rank)
    train_micro_batch(draft, policy, micro_batch())
    draft.clip_grad_norm_(max_norm=1.0)
    draft.step()
    dcp.save({"draft": draft.checkpoint_state(optimizer_state=True)}, checkpoint_id=tmp_path / "ckpt")
    saved = copy.deepcopy(draft.checkpoint_state(optimizer_state=True).state_dict())

    resumed = draft_training(served_draft, tiny_policy(), single_rank, lr=5e-4)
    state = resumed.checkpoint_state(optimizer_state=True)
    dcp.load({"draft": state}, checkpoint_id=tmp_path / "ckpt")
    loaded = state.state_dict()

    def local(value):
        return value.to_local() if isinstance(value, DTensor) else value

    for name, tensor in saved["model"].items():
        assert torch.equal(local(loaded["model"][name]), local(tensor)), name
    for name, entries in saved["optimizer"]["state"].items():
        for key, value in entries.items():
            assert torch.equal(local(loaded["optimizer"]["state"][name][key]), local(value)), (name, key)
    assert resumed.optimizer.param_groups[0]["lr"] == 5e-4  # this run's hyperparameters, the checkpoint's state

    draft.publish(step=1, output_dir=tmp_path / "run")
    exported = tmp_path / "run" / "draft" / "step_1"
    check_draft_swap(served_draft, exported)
    assert (exported / "config.json").read_bytes() == (served_draft / "config.json").read_bytes()
