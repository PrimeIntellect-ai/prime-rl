import hashlib
import json
import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist

from prime_rl.configs.components.trainer.ckpt import TrainerCheckpointConfig
from prime_rl.configs.components.trainer.model import LoRAConfig
from prime_rl.configs.components.trainer.optim import LinearSchedulerConfig, SchedulerConfig
from prime_rl.trainer.ckpt import CheckpointManager, ModelFiles, Progress, _state_dict_keys
from prime_rl.trainer.dcp_safety import SafeFileSystemReader
from prime_rl.trainer.lora import adapter_dtype, apply_lora_to_model
from prime_rl.trainer.models.layers.moe import GroupedExperts
from prime_rl.trainer.scheduler import setup_scheduler
from prime_rl.trainer.utils import get_dcp_group
from prime_rl.utils.logger import get_logger
from prime_rl.utils.model_source import base_identity, resolve_model_source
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


LORA = LoRAConfig(rank=2, alpha=4.0, target_modules=["q_proj"])


def base_model() -> torch.nn.Module:
    """A one-layer model whose weights are the same every time."""
    torch.manual_seed(0)
    model = torch.nn.Module()
    model.config = SimpleNamespace(_name_or_path="base")
    model.q_proj = torch.nn.Linear(4, 4)
    return model


def lora_model(rank: int = 2) -> torch.nn.Module:
    """The base model with a random LoRA adapter."""
    model = base_model()
    apply_lora_to_model(model, LORA.model_copy(update={"rank": rank}))
    torch.seed()
    torch.nn.init.normal_(model.q_proj.lora_B)
    return model


def trainable_optimizer(model: torch.nn.Module) -> torch.optim.Optimizer:
    return torch.optim.AdamW([param for param in model.parameters() if param.requires_grad])


def manager(output_dir, model_name: str | None = None, lora: LoRAConfig | None = None) -> CheckpointManager:
    return CheckpointManager(
        output_dir, TrainerCheckpointConfig(), Mock(spec=ModelFiles, config=None), lora=lora, model_name=model_name
    )


def save(output_dir, model, model_name: str | None = None, *, lora: bool = True, step: int = 3) -> str:
    """Save ``model`` as step ``step`` of a run in ``output_dir`` on ``model_name``; return the step directory."""
    run = manager(output_dir, model_name, LORA.model_copy(update={"rank": model.q_proj.rank}) if lora else None)
    run.save(step, model, [trainable_optimizer(model)], Progress(step=step))
    run.close()
    return str(get_step_path(get_ckpt_dir(output_dir), step))


def load_source(model, name: str) -> None:
    run = manager(Path(name).parent.parent / "loader")
    run.load_source(resolve_model_source(name), model, [trainable_optimizer(model)])
    run.close()


def delta(model) -> torch.Tensor:
    return model.q_proj.scaling * model.q_proj.lora_B.detach() @ model.q_proj.lora_A.detach()


def to_previous_format(step_dir: Path, base, *, adapter_only: bool) -> None:
    """Rewrite a LoRA step's manifest as the previous format wrote it, in ``adapter/manifest.json``."""
    (step_dir / "manifest.json").unlink()
    (step_dir / "adapter").mkdir()
    files = {"model.safetensors": hashlib.sha256((Path(base) / "model.safetensors").read_bytes()).hexdigest()}
    manifest = {
        "format_version": 1,
        "adapter_only": adapter_only,
        "base_model": {"name": str(base), "revision": None, "files": files},
        "rank": 2,
        "alpha": 4.0,
        "target_modules": ["q_proj"],
        "dtype": "float32",
        "layout": "peft",
        "prime_rl_version": "0.12.1",
        "prime_rl_commit": None,
        "run_id": None,
        "step": 3,
    }
    (step_dir / "adapter" / "manifest.json").write_text(json.dumps(manifest))


@pytest.fixture
def base(tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    (base / "model.safetensors").write_bytes(b"base weights")
    base_identity.cache_clear()
    return base


def test_checkpoint_steps_write_a_manifest(tmp_path, process_group, base, monkeypatch):
    """Every step holds a manifest with a new id. A LoRA step's names its base and LoRA settings, and its trainer
    checkpoint holds only the adapter."""
    monkeypatch.setenv("PRL_RUN_ID", "run-1")
    lora_step = Path(save(tmp_path / "lora", lora_model(), str(base)))
    full_step = Path(save(tmp_path / "full", base_model(), lora=False))

    lora_manifest, full_manifest = (json.loads((step / "manifest.json").read_text()) for step in (lora_step, full_step))
    for manifest in (lora_manifest, full_manifest):
        assert re.fullmatch(r"[0-9a-f]{32}", manifest.pop("id"))
        assert set(manifest.pop("prl")) == {"version", "commit"}
    common = {"format_version": 1, "step": 3, "run_id": "run-1"}
    assert full_manifest == {**common, "kind": "full"}
    assert lora_manifest == {
        **common,
        "kind": "lora",
        "base": {
            "type": "hf",
            "name": str(base),
            "files": {"model.safetensors": hashlib.sha256(b"base weights").hexdigest()},
        },
        "lora": {"rank": 2, "alpha": 4.0, "target_modules": ["q_proj"], "dtype": "float32", "layout": "peft"},
    }
    keys = set(SafeFileSystemReader(lora_step / "trainer").read_metadata().state_dict_metadata)
    assert {key for key in keys if key.startswith("app.model.")} == {
        "app.model.q_proj.lora_A",
        "app.model.q_proj.lora_B",
    }
    assert not (lora_step / "trainer" / "mapping.json").exists()


@pytest.mark.parametrize("format", ["manifest", "legacy", "previous-adapter-only", "previous-full"])
def test_lora_resume_restores_the_adapter_on_the_base(tmp_path, process_group, base, format):
    """A resume restores the adapter on the base the trainer loaded and reads no base weights, also from an adapter-only
    step of the previous format. A step that holds its base, saved before steps had a manifest or by the previous format
    without ``adapter_only``, resumes its stored base."""
    saved = lora_model()
    holds_base = format in ("legacy", "previous-full")
    step_dir = Path(save(tmp_path, saved, str(base), lora=not holds_base))
    if format == "legacy":
        (step_dir / "manifest.json").unlink()
    elif format.startswith("previous"):
        to_previous_format(step_dir, base, adapter_only=format == "previous-adapter-only")

    resumed = lora_model()
    with torch.no_grad():
        resumed.q_proj.weight.fill_(7.0)
    run = manager(tmp_path, str(base), LORA)
    progress = Progress()
    run.load(3, resumed, [trainable_optimizer(resumed)], progress)
    run.close()

    assert progress.step == 3
    for name in ("lora_A", "lora_B"):
        assert torch.equal(getattr(saved.q_proj, name), getattr(resumed.q_proj, name))
    expected = saved.q_proj.weight if holds_base else torch.full((4, 4), 7.0)
    assert torch.equal(resumed.q_proj.weight, expected)


def test_state_dict_keys_name_lora_weights_as_saved():
    """A LoRA module saves its base weights without ``base_layer.``, linear and expert ones alike, and the frozen keys
    name them so: a LoRA save drops exactly those, and a base load reads exactly those."""
    model = torch.nn.Module()
    model.q_proj = torch.nn.Linear(16, 16)
    model.experts = GroupedExperts(16, 16, 4, expert_type="non_gated", activation="relu2")
    apply_lora_to_model(model, LoRAConfig(rank=8, alpha=4.0, target_modules=["q_proj", "experts"]))

    frozen, trainable = (_state_dict_keys(model, trainable=trainable) for trainable in (False, True))

    assert frozen == {"q_proj.weight", "q_proj.bias", "experts.up_proj", "experts.down_proj"}
    assert trainable == {f"{name}_lora_{ab}" for name in ("experts.up_proj", "experts.down_proj") for ab in "AB"} | {
        "q_proj.lora_A",
        "q_proj.lora_B",
    }
    assert frozen | trainable == model.state_dict().keys()


def test_lora_resume_refuses_another_base(tmp_path, process_group, base):
    save(tmp_path, lora_model(), str(base))
    (base / "model.safetensors").write_bytes(b"other weights")
    base_identity.cache_clear()

    resumed = lora_model()
    run = manager(tmp_path, str(base), LORA)
    with pytest.raises(ValueError, match="safetensors files of"):
        run.load(3, resumed, [trainable_optimizer(resumed)], Progress())
    run.close()


def test_adapter_only_is_deprecated_and_ignored():
    with pytest.warns(UserWarning, match="ckpt.adapter_only is deprecated and ignored"):
        TrainerCheckpointConfig(adapter_only=True)


def test_adapter_dtype_lists_mixed_dtypes_instead_of_failing():
    model = lora_model()
    assert adapter_dtype(model) == "float32"
    model.q_proj.lora_B.data = model.q_proj.lora_B.data.bfloat16()
    assert adapter_dtype(model) == ["bfloat16", "float32"]


@pytest.mark.parametrize("previous_format", [False, True], ids=["manifest", "previous"])
@pytest.mark.parametrize("rank, error", [(2, None), (4, "rank 2 there, 4 here")], ids=["same-rank", "other-rank"])
def test_init_adapter_continues_a_matching_step(tmp_path, process_group, base, rank, error, previous_format):
    """``model.lora.init_from`` loads another run's adapter onto this run's base, also from a step of the previous
    format, and refuses other LoRA settings."""
    source = lora_model()
    step_dir = save(tmp_path / "source", source, str(base))
    if previous_format:
        to_previous_format(Path(step_dir), base, adapter_only=True)

    model = lora_model(rank)
    run = manager(tmp_path / "run", str(base), LORA.model_copy(update={"rank": rank, "init_from": step_dir}))
    if error is not None:
        with pytest.raises(ValueError, match=error):
            run.init_adapter(step_dir, model, [trainable_optimizer(model)])
    else:
        run.init_adapter(step_dir, model, [trainable_optimizer(model)])
        assert all(torch.equal(a, b) for a, b in zip(source.state_dict().values(), model.state_dict().values()))
    run.close()


def test_runs_chain_full_lora_lora_full(tmp_path, process_group, base):
    """A full step, a LoRA step on it, a second LoRA step on that one and a full run on top: each run starts from
    the weights the run below it ended with, and the LoRA steps hold only their adapters."""
    full = base_model()
    with torch.no_grad():
        full.q_proj.weight.normal_()
    full_step = save(tmp_path / "full", full, lora=False)

    first = lora_model()
    load_source(first, full_step)
    assert torch.equal(first.q_proj.weight, full.q_proj.weight)
    first_step = save(tmp_path / "first", first, full_step)

    second = lora_model()
    load_source(second, first_step)
    assert torch.allclose(second.q_proj.weight, full.q_proj.weight + delta(first))
    second_step = save(tmp_path / "second", second, first_step)

    top = base_model()
    source = resolve_model_source(second_step)
    assert (source.root, [step.step_dir for step in source.adapters]) == (full_step, [first_step, second_step])
    load_source(top, second_step)
    assert torch.allclose(top.q_proj.weight, full.q_proj.weight + delta(first) + delta(second), atol=1e-6)
    assert torch.equal(top.q_proj.bias, full.q_proj.bias)


@pytest.mark.parametrize("previous_format", [False, True], ids=["manifest", "previous"])
def test_full_run_merges_a_lora_step_on_an_hf_model(tmp_path, process_group, base, previous_format):
    adapted = lora_model()
    step_dir = save(tmp_path, adapted, str(base))
    if previous_format:
        to_previous_format(Path(step_dir), base, adapter_only=True)

    model = base_model()
    source = resolve_model_source(step_dir)
    assert (source.root, source.root_is_step) == (str(base), False)
    load_source(model, step_dir)

    assert torch.allclose(model.q_proj.weight, adapted.q_proj.weight + delta(adapted))


def test_a_new_save_of_a_base_step_breaks_the_chain(tmp_path, process_group, base):
    full_step = save(tmp_path / "full", base_model(), lora=False)
    lora_step = save(tmp_path / "lora", lora_model(), full_step)
    save(tmp_path / "full", base_model(), lora=False)
    base_identity.cache_clear()

    with pytest.raises(ValueError, match="the step was saved again"):
        resolve_model_source(lora_step)


def test_a_step_without_a_manifest_that_holds_an_adapter_cannot_start_a_run(tmp_path, process_group, base):
    step_dir = Path(save(tmp_path, lora_model(), str(base)))
    (step_dir / "manifest.json").unlink()

    with pytest.raises(ValueError, match="only its own run can resume from it"):
        load_source(base_model(), str(step_dir))
