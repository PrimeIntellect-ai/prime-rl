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

from prime_rl.configs.components.trainer.ckpt import TrainerCheckpointConfig
from prime_rl.configs.components.trainer.model import LoRAConfig
from prime_rl.configs.components.trainer.optim import LinearSchedulerConfig, SchedulerConfig
from prime_rl.trainer.ckpt import CheckpointManager, ModelFiles, Progress, _frozen_state_dict_keys
from prime_rl.trainer.dcp_safety import SafeFileSystemReader
from prime_rl.trainer.lora import (
    adapter_dtype,
    apply_lora_to_model,
    base_model_identity,
    check_adapter_base,
    setup_checkpoint_adapter,
)
from prime_rl.trainer.models.layers.moe import GroupedExperts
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
    if resumed.lr != saved.lr:
        assert result["groups"][0]["initial_lr"] == resumed.lr
        assert result["groups"][1]["initial_lr"] == 2 * resumed.lr
        for base_lr, bias_lr in result["lrs"]:
            assert bias_lr == pytest.approx(2 * base_lr)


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


def lora_model(rank: int = 2) -> torch.nn.Module:
    """A one-layer LoRA model whose base is the same every time and whose adapter is random."""
    torch.manual_seed(0)
    model = torch.nn.Module()
    model.config = SimpleNamespace(_name_or_path="base")
    model.q_proj = torch.nn.Linear(4, 4)
    apply_lora_to_model(model, LoRAConfig(rank=rank, alpha=4.0, target_modules=["q_proj"]))
    torch.seed()
    torch.nn.init.normal_(model.q_proj.lora_B)
    return model


def trainable_optimizer(model: torch.nn.Module) -> torch.optim.Optimizer:
    return torch.optim.AdamW([param for param in model.parameters() if param.requires_grad])


def save_lora(output_dir, model, base, *, adapter_only: bool, step: int = 3) -> None:
    lora = LoRAConfig(rank=model.q_proj.rank, alpha=4.0, target_modules=["q_proj"])
    config = TrainerCheckpointConfig(adapter_only=adapter_only)
    manager = CheckpointManager(
        output_dir, config, Mock(spec=ModelFiles, config=None), adapter=setup_checkpoint_adapter(lora, config, base)
    )
    manager.save(step, model, [trainable_optimizer(model)], Progress(step=step))
    manager.close()


@pytest.fixture
def base(tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    (base / "model.safetensors").write_bytes(b"base weights")
    return base


def test_lora_checkpoint_writes_the_adapter_manifest(tmp_path, process_group, base, monkeypatch):
    """A LoRA run's checkpoint step holds a manifest of its adapter and base, and no adapter weights outside the
    trainer checkpoint; other runs' steps hold no manifest."""
    monkeypatch.setenv("PRL_RUN_ID", "run-1")
    model = lora_model()
    save_lora(tmp_path / "lora", model, str(base), adapter_only=False)
    manager = CheckpointManager(tmp_path / "full", TrainerCheckpointConfig(), Mock(spec=ModelFiles, config=None))
    manager.save(3, model, [trainable_optimizer(model)], Progress(step=3))
    manager.close()

    adapter_dir = get_step_path(get_ckpt_dir(tmp_path / "lora"), 3) / "adapter"
    assert [path.name for path in adapter_dir.iterdir()] == ["manifest.json"]
    manifest = json.loads((adapter_dir / "manifest.json").read_text())
    del manifest["prime_rl_version"], manifest["prime_rl_commit"]
    assert manifest == {
        "format_version": 1,
        "adapter_only": False,
        "base_model": {
            "name": str(base),
            "revision": None,
            "files": {"model.safetensors": hashlib.sha256(b"base weights").hexdigest()},
        },
        "rank": 2,
        "alpha": 4.0,
        "target_modules": ["q_proj"],
        "dtype": "float32",
        "layout": "peft",
        "run_id": "run-1",
        "step": 3,
    }
    assert not (get_step_path(get_ckpt_dir(tmp_path / "full"), 3) / "adapter").exists()


@pytest.mark.parametrize(
    "adapter_only, manifest", [(True, True), (False, True), (False, False)], ids=["adapter-only", "full", "legacy"]
)
def test_lora_resume_restores_the_adapter_on_the_base(tmp_path, process_group, base, adapter_only, manifest):
    """An adapter-only checkpoint holds no base weights. A resume from it or from a full checkpoint restores the
    adapter on the base the trainer loaded, without reading the base again; a step without a manifest loads its own
    base."""
    saved = lora_model()
    save_lora(tmp_path, saved, str(base), adapter_only=adapter_only)
    step_path = get_step_path(get_ckpt_dir(tmp_path), 3)
    metadata = SafeFileSystemReader(step_path / "trainer").read_metadata()
    if not manifest:
        (step_path / "adapter" / "manifest.json").unlink()

    resumed = lora_model()
    with torch.no_grad():
        resumed.q_proj.weight.fill_(7.0)
    config = TrainerCheckpointConfig(adapter_only=adapter_only)
    adapter = setup_checkpoint_adapter(LoRAConfig(rank=2, alpha=4.0, target_modules=["q_proj"]), config, str(base))
    manager = CheckpointManager(tmp_path, config, Mock(spec=ModelFiles, config=None), adapter=adapter)
    progress = Progress()
    manager.load(3, resumed, [trainable_optimizer(resumed)], progress)
    manager.close()

    assert ("app.model.q_proj.weight" in metadata.state_dict_metadata) is not adapter_only
    assert progress.step == 3
    for name in ("lora_A", "lora_B"):
        assert torch.equal(getattr(saved.q_proj, name), getattr(resumed.q_proj, name))
    assert torch.equal(resumed.q_proj.weight, saved.q_proj.weight if not manifest else torch.full((4, 4), 7.0))


def test_frozen_state_dict_keys_name_lora_base_weights_as_saved():
    """A LoRA module saves its base weights without ``base_layer.``, linear and expert ones alike, and the frozen keys
    name them so: an adapter-only save drops exactly those."""
    model = torch.nn.Module()
    model.q_proj = torch.nn.Linear(16, 16)
    model.experts = GroupedExperts(16, 16, 4, expert_type="non_gated", activation="relu2")
    apply_lora_to_model(model, LoRAConfig(rank=8, alpha=4.0, target_modules=["q_proj", "experts"]))

    frozen = _frozen_state_dict_keys(model)

    assert frozen == {"q_proj.weight", "q_proj.bias", "experts.up_proj", "experts.down_proj"}
    assert frozen < model.state_dict().keys()


@pytest.mark.parametrize("adapter_only", [True, False], ids=["adapter-only", "full"])
def test_lora_resume_refuses_another_base(tmp_path, process_group, base, adapter_only):
    save_lora(tmp_path, lora_model(), str(base), adapter_only=adapter_only)
    (base / "model.safetensors").write_bytes(b"other weights")
    base_model_identity.cache_clear()

    resumed = lora_model()
    config = TrainerCheckpointConfig(adapter_only=adapter_only)
    adapter = setup_checkpoint_adapter(LoRAConfig(rank=2, alpha=4.0, target_modules=["q_proj"]), config, str(base))
    manager = CheckpointManager(tmp_path, config, Mock(spec=ModelFiles, config=None), adapter=adapter)
    with pytest.raises(ValueError, match="weight files of model.name"):
        manager.load(3, resumed, [trainable_optimizer(resumed)], Progress())
    manager.close()


def test_base_check_names_a_mismatch_of_identity_forms(base):
    """A base saved as a local directory and resumed as a Hub id (or the reverse) cannot be compared, and the error
    says so instead of claiming the weights differ."""
    manifest = {"base_model": base_model_identity(str(base))}
    with pytest.raises(ValueError, match="by the hashes of its weight files .* by its Hub commit"):
        check_adapter_base(manifest, "nonexistent-org/nonexistent-model", "step_3")


def test_adapter_dtype_lists_mixed_dtypes_instead_of_failing():
    model = lora_model()
    assert adapter_dtype(model) == "float32"
    model.q_proj.lora_B.data = model.q_proj.lora_B.data.bfloat16()
    assert adapter_dtype(model) == ["bfloat16", "float32"]


@pytest.mark.parametrize("rank, error", [(2, None), (4, "rank 2 there, 4 here")], ids=["same-rank", "other-rank"])
def test_init_adapter_starts_from_a_matching_step(tmp_path, process_group, base, rank, error):
    """``model.lora.init_from`` loads another run's adapter onto this run's base, and refuses other LoRA settings."""
    source = lora_model()
    save_lora(tmp_path / "source", source, str(base), adapter_only=True)
    step_dir = str(get_step_path(get_ckpt_dir(tmp_path / "source"), 3))

    model = lora_model(rank)
    lora = LoRAConfig(rank=rank, alpha=4.0, target_modules=["q_proj"], init_from=step_dir)
    config = TrainerCheckpointConfig()
    manager = CheckpointManager(
        tmp_path / "run",
        config,
        Mock(spec=ModelFiles, config=None),
        adapter=setup_checkpoint_adapter(lora, config, str(base)),
    )
    if error is not None:
        with pytest.raises(ValueError, match=error):
            manager.init_adapter(step_dir, model, [trainable_optimizer(model)])
    else:
        manager.init_adapter(step_dir, model, [trainable_optimizer(model)])
        assert all(torch.equal(a, b) for a, b in zip(source.state_dict().values(), model.state_dict().values()))
    manager.close()
