import hashlib
import json
import re
from dataclasses import dataclass, field, replace
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
from safetensors.torch import load_file

from prime_rl.configs.components.trainer.ckpt import TrainerCheckpointConfig
from prime_rl.configs.components.trainer.model import LoRAConfig
from prime_rl.configs.components.trainer.optim import LinearSchedulerConfig, SchedulerConfig
from prime_rl.trainer.ckpt import CheckpointManager, ModelFiles, Progress
from prime_rl.trainer.lora import CheckpointAdapter, apply_lora_to_model, get_lora_state
from prime_rl.trainer.scheduler import setup_scheduler
from prime_rl.trainer.utils import get_dcp_group
from prime_rl.utils.logger import get_logger
from prime_rl.utils.pathing import get_ckpt_dir, get_step_path

RESUME_STEP = 6


def test_keep_last_ignores_a_step_cut_off_mid_write(tmp_path):
    ckpt_dir = get_ckpt_dir(tmp_path)
    # Steps 1 and 2 finished writing; the run crashed while writing step 3 and resumes from step 2
    for step in (1, 2, 3):
        (get_step_path(ckpt_dir, step) / "trainer").mkdir(parents=True)
    for step in (1, 2):
        (get_step_path(ckpt_dir, step) / "trainer" / ".metadata").touch()

    manager = CheckpointManager(tmp_path, TrainerCheckpointConfig(keep_last=1), Mock(spec=ModelFiles))
    manager.maybe_clean()
    manager.close()

    assert manager.ckpt_steps == [2]
    assert not get_step_path(ckpt_dir, 1).exists()
    assert get_step_path(ckpt_dir, 2).exists()


@dataclass(frozen=True)
class Run:
    """A run's optimizer and schedule config."""

    lr: float = 1e-2
    weight_decay: float = 0.1
    betas: tuple[float, float] = (0.9, 0.95)
    eps: float = 1e-8
    scheduler: SchedulerConfig = field(default_factory=lambda: LinearSchedulerConfig(warmup_steps=4, decay_steps=4))
    max_steps: int | None = 16
    bias_group: bool = True
    """Give the bias its own param group, at twice the lr."""
    group_entries: tuple[tuple[str, Any], ...] = ()
    """More entries of every param group."""


BASE = Run()
# The RL trainer runs without max_steps by default, so its schedule has no decay
RL_WARMUP = replace(BASE, scheduler=LinearSchedulerConfig(warmup_steps=8, decay_steps=0), max_steps=None)


@pytest.fixture
def process_group(tmp_path):
    dist.init_process_group("gloo", init_method=f"file://{tmp_path}/process_group", rank=0, world_size=1)
    yield
    get_dcp_group.cache_clear()
    dist.destroy_process_group()


def train(run: Run, checkpoint_step: int | None, manager: CheckpointManager | None = None) -> dict:
    """Train ``run`` from the step after ``checkpoint_step`` to its last step (step 10 without max_steps), set up as
    the trainers do. With a ``manager``, it loads the checkpoint of ``checkpoint_step`` and saves one at RESUME_STEP.
    Returns the param groups after the setup, every group's lr at each step and the warnings of the setup."""
    torch.manual_seed(0)
    model = torch.nn.Linear(4, 2)
    groups = (
        [{"params": [model.weight]}, {"params": [model.bias], "lr": 2 * run.lr}]
        if run.bias_group
        else [{"params": [model.weight, model.bias]}]
    )
    groups = [{**group, **dict(run.group_entries)} for group in groups]
    optimizer = torch.optim.AdamW(groups, lr=run.lr, weight_decay=run.weight_decay, betas=run.betas, eps=run.eps)
    scheduler = setup_scheduler(optimizer, run.scheduler, run.max_steps, run.lr, checkpoint_step)
    progress = Progress(step=checkpoint_step or 0)
    warnings = []
    sink = get_logger().add(lambda message: warnings.append(message.record["message"]), level="WARNING")
    if manager is not None and checkpoint_step is not None:
        manager.load(checkpoint_step, model, [optimizer], progress)
    get_logger().remove(sink)
    setup = [{key: value for key, value in group.items() if key != "params"} for group in optimizer.param_groups]
    lrs = []
    for step in range(progress.step + 1, (run.max_steps or 10) + 1):
        lrs.append([group["lr"] for group in optimizer.param_groups])
        model(torch.ones(2, 4)).square().sum().backward()
        optimizer.step()
        optimizer.zero_grad()
        scheduler.step()
        if manager is not None and step == RESUME_STEP:
            manager.save(step, model, [optimizer], Progress(step=step))
    return {"groups": setup, "lrs": lrs, "changed": set(re.findall(r"^group \d+: (\S+) ", "\n".join(warnings), re.M))}


@pytest.mark.parametrize(
    "saved, resumed, skip_optimizer, changed",
    [
        (BASE, replace(BASE, lr=2e-2), False, {"lr", "initial_lr"}),
        (BASE, replace(BASE, lr=2e-2), True, set()),
        (BASE, replace(BASE, weight_decay=0.2, betas=(0.8, 0.9), eps=1e-6), False, {"weight_decay", "betas", "eps"}),
        (BASE, replace(BASE, scheduler=LinearSchedulerConfig(warmup_steps=4, decay_steps=12)), False, {"lr"}),
        (RL_WARMUP, replace(RL_WARMUP, lr=2e-2), False, {"lr", "initial_lr"}),
        (BASE, replace(BASE, group_entries=(("new_key", 1.0),)), False, {"new_key"}),
    ],
    ids=["lr", "lr-skip_optimizer", "weight_decay-betas-eps", "decay_steps", "rl-lr", "new-param-group-key"],
)
def test_resume_trains_with_the_config(tmp_path, process_group, saved, resumed, skip_optimizer, changed):
    """A resume trains with the hyperparameters and the schedule of its config, as a run with that config set up at
    the resume step does, and warns of the changed param group values when it loads the optimizer state."""
    model_files = Mock(spec=ModelFiles, config=None)
    train(saved, None, CheckpointManager(tmp_path, TrainerCheckpointConfig(), model_files))
    manager = CheckpointManager(tmp_path, TrainerCheckpointConfig(skip_optimizer=skip_optimizer), model_files)
    result = train(resumed, RESUME_STEP, manager)
    expected = train(resumed, RESUME_STEP)
    assert result["groups"] == expected["groups"]
    assert result["lrs"] == expected["lrs"]
    assert result["changed"] == changed


@pytest.mark.parametrize(
    "saved, resumed, error",
    [
        (BASE, replace(BASE, bias_group=False), "has 1 param groups and the checkpoint 2"),
        (replace(BASE, bias_group=False), BASE, "has 2 param groups and the checkpoint 1"),
        (
            replace(BASE, group_entries=(("algorithm", "adamw"),)),
            replace(BASE, group_entries=(("algorithm", "lion"),)),
            "algorithm changed",
        ),
    ],
    ids=["fewer-groups", "more-groups", "algorithm"],
)
def test_resume_rejects_optimizer_state_of_other_param_groups(tmp_path, process_group, saved, resumed, error):
    """A resume that loads the optimizer state raises when the param groups changed in number or algorithm; with
    ckpt.skip_optimizer it trains."""
    model_files = Mock(spec=ModelFiles, config=None)
    train(saved, None, CheckpointManager(tmp_path, TrainerCheckpointConfig(), model_files))
    with pytest.raises(ValueError, match=error):
        train(resumed, RESUME_STEP, CheckpointManager(tmp_path, TrainerCheckpointConfig(), model_files))
    manager = CheckpointManager(tmp_path, TrainerCheckpointConfig(skip_optimizer=True), model_files)
    assert train(resumed, RESUME_STEP, manager)["lrs"] == train(resumed, RESUME_STEP)["lrs"]


def test_lora_checkpoint_writes_the_adapter(tmp_path, process_group):
    """A LoRA run's checkpoint step holds its PEFT adapter and a manifest of it and its base; other runs' do not."""
    model = torch.nn.Module()
    model.config = SimpleNamespace(_name_or_path="base")
    model.q_proj = torch.nn.Linear(4, 4)
    lora = LoRAConfig(rank=2, alpha=4.0, target_modules=["q_proj"])
    apply_lora_to_model(model, lora)
    torch.nn.init.normal_(model.q_proj.lora_B)
    optimizer = torch.optim.AdamW([param for param in model.parameters() if param.requires_grad])
    model_files = Mock(spec=ModelFiles, config=None)
    base = tmp_path / "base"
    base.mkdir()

    for run, adapter in (("lora", CheckpointAdapter(lora, str(base))), ("full", None)):
        manager = CheckpointManager(tmp_path / run, TrainerCheckpointConfig(), model_files, adapter=adapter)
        manager.save(3, model, [optimizer], Progress(step=3))
        manager.wait()
        manager.close()

    adapter_dir = get_step_path(get_ckpt_dir(tmp_path / "lora"), 3) / "adapter"
    weights = adapter_dir / "adapter_model.safetensors"
    saved = load_file(weights)
    expected = get_lora_state().adapter_state_dict()
    assert saved.keys() == expected.keys()
    assert all(torch.equal(saved[key], expected[key]) for key in expected)
    peft_config = json.loads((adapter_dir / "adapter_config.json").read_text())
    assert (peft_config["r"], peft_config["lora_alpha"], peft_config["target_modules"]) == (2, 4.0, ["q_proj"])
    manifest = json.loads((adapter_dir / "manifest.json").read_text())
    manifest.pop("prime_rl_version")
    assert manifest == {
        "format_version": 1,
        "adapter_only": False,
        "base_model": {"name": str(base), "revision": None},
        "rank": 2,
        "alpha": 4.0,
        "target_modules": ["q_proj"],
        "dtype": "float32",
        "adapter_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
        "layout": "peft",
        "step": 3,
    }
    assert not (get_step_path(get_ckpt_dir(tmp_path / "full"), 3) / "adapter").exists()
