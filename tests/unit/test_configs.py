import ast
import copy
import importlib
import json
import os
import re
import sys
import tomllib
import warnings
from pathlib import Path
from typing import Annotated, Any, Literal, get_args

import pytest
import tomli_w
import verifiers.v1 as vf
from pydantic import BaseModel, Field, TypeAdapter, ValidationError
from pydantic_config import ConfigFileError
from renderers import custom_renderer_config

from prime_rl.configs.base import BaseConfig, ComponentConfig, EntrypointConfig, dump_components, dump_resolved_config
from prime_rl.configs.blocks.algorithm import GRPOAlgoConfig
from prime_rl.configs.blocks.length_penalty import (
    CostLengthPenaltyConfig,
    LinearLengthPenaltyConfig,
    LinearSubagentLengthPenaltyConfig,
)
from prime_rl.configs.blocks.weight_broadcast import ModelExpressWeightBroadcastConfig, NCCLWeightBroadcastConfig
from prime_rl.configs.components.engine import EngineConfig, EngineSection
from prime_rl.configs.components.engine.deployment import DisaggregatedInferenceDeploymentConfig
from prime_rl.configs.components.env_worker_pool import ElasticPoolConfig, EnvWorkerPoolConfig
from prime_rl.configs.components.mooncake import MooncakeMasterConfig
from prime_rl.configs.components.online_eval import SFTOnlineEvalConfig
from prime_rl.configs.components.orchestrator import OrchestratorConfig, OrchestratorModelConfig, OrchestratorSection
from prime_rl.configs.components.orchestrator.sources import (
    EvalSourcesConfig,
    RLOnlineEvalConfig,
    ScheduledEvalConfig,
    TrainConfig,
    TrainSourceConfig,
)
from prime_rl.configs.components.router import RouterConfig
from prime_rl.configs.components.trainer import TrainerConfig, TrainerSection
from prime_rl.configs.components.trainer.data import PretrainDataConfig, SFTDataConfig
from prime_rl.configs.components.trainer.model import ScratchInit, TrainerModelConfig
from prime_rl.configs.components.trainer.moe import MegaMoeMoEDispatchConfig
from prime_rl.configs.components.trainer.pretrain import (
    PretrainLinearSchedulerConfig,
    PretrainTrainerConfig,
    PretrainTrainerSection,
)
from prime_rl.configs.components.trainer.sft import SFTTrainerConfig, SFTTrainerSection
from prime_rl.configs.entrypoints._supervised import (
    SupervisedDeploymentConfig,
    SupervisedSingleNodeDeploymentConfig,
)
from prime_rl.configs.entrypoints.eval import EvalConfig
from prime_rl.configs.entrypoints.inference import InferenceConfig, InferenceSection, ServingSection
from prime_rl.configs.entrypoints.pretrain import PretrainConfig
from prime_rl.configs.entrypoints.rl import RLConfig, RLDeploymentConfig, RLMultiNodeDeploymentConfig
from prime_rl.configs.entrypoints.sft import SFTConfig
from prime_rl.orchestrator.clients import wire_inference_client
from prime_rl.utils.config import MODES, check_mode, cli
from prime_rl.utils.wiring import Wiring

# All config config classes
CONFIG_CLASSES = [
    RLConfig,
    TrainerConfig,
    SFTConfig,
    PretrainConfig,
    OrchestratorConfig,
    OrchestratorSection,
    InferenceConfig,
    EnvWorkerPoolConfig,
    EvalConfig,
]


def get_config_files() -> list[Path]:
    """Any TOML file inside `dev/`, `recipes/`, `tests/integration/configs/` or `tests/regression/configs/`."""
    roots = [
        Path("dev"),
        Path("recipes"),
        Path("tests/integration/configs"),
        Path("tests/regression/configs"),
    ]
    return [path for root in roots for path in root.rglob("*.toml")]


SCRIPT_CONFIGS = {
    "rl": RLConfig,
    "trainer": TrainerConfig,
    "sft": SFTConfig,
    "pretrain": PretrainConfig,
    "orchestrator": OrchestratorConfig,
    "inference": InferenceConfig,
    "env-worker-pool": EnvWorkerPoolConfig,
    "eval": EvalConfig,
    "router": RouterConfig,
    "engine": EngineConfig,
    "mooncake": MooncakeMasterConfig,
}

# A launch command in a config's comments, e.g. `#   uv run rl @ base.toml @ overlay.toml --max-steps 5`.
# Only the `@` file stack counts; lines with placeholders instead of TOML paths don't match.
LAUNCH_COMMAND = re.compile(r"^#\s*uv run ([\w-]+)((?:\s+@\s+\S+\.toml)+)")


def get_launch_commands() -> list[tuple[str, str, list[Path]]]:
    """(location, entrypoint, config stack) for each launch command documented in a config file."""
    commands = []
    for config_file in get_config_files():
        for number, line in enumerate(config_file.read_text().splitlines(), start=1):
            if match := LAUNCH_COMMAND.match(line):
                stack = [Path(path) for path in match[2].split()[1::2]]
                commands.append((f"{config_file.as_posix()}:{number}", match[1], stack))
    return commands


LAUNCH_COMMANDS = get_launch_commands()


def can_parse(config_cls: type, args: list[str]) -> bool:
    """Whether `cli` parses the given `@` config file args into `config_cls`."""
    try:
        cli(config_cls, args=args)
        return True
    except (ValidationError, ConfigFileError, SystemExit):
        return False


@pytest.mark.parametrize("config_file", get_config_files(), ids=lambda x: x.as_posix())
def test_load_configs(config_file: Path):
    """Tests that every config file parses on its own into at least one config class, or is an overlay.

    An overlay only carries the deltas over a base (e.g. a recipe's `gpu/rl/h200.toml` over its
    `rl.toml`). It must be part of a launch command documented in a config's comments,
    which `test_launch_commands` parses.
    """
    if any(config_file in stack for _, _, stack in LAUNCH_COMMANDS):
        return
    assert any(can_parse(config_cls, ["@", config_file.as_posix()]) for config_cls in CONFIG_CLASSES), (
        f"{config_file} parses into no config class on its own. If it is an overlay, document how to "
        f"compose it in a header comment, e.g. `#   uv run rl @ base.toml @ {config_file.as_posix()}`."
    )


@pytest.mark.parametrize(
    ("entrypoint", "stack"),
    [(entrypoint, stack) for _, entrypoint, stack in LAUNCH_COMMANDS],
    ids=[location for location, _, _ in LAUNCH_COMMANDS],
)
def test_launch_commands(entrypoint: str, stack: list[Path]):
    """Tests that each launch command documented in a config file parses with its entrypoint's config class."""
    assert entrypoint in SCRIPT_CONFIGS, f"Unknown entrypoint `{entrypoint}`"
    missing = [path for path in stack if not path.is_file()]
    assert not missing, f"Launch command references missing files: {missing}"
    args = [arg for path in stack for arg in ("@", path.as_posix())]
    cli(SCRIPT_CONFIGS[entrypoint], args=args)


def stated_gpus(deployment: dict, entrypoint: str) -> int:
    """The GPUs a `[deployment]` table states on its own, with every field it leaves out at its default."""
    adapter = TypeAdapter(RLDeploymentConfig if entrypoint == "rl" else SupervisedDeploymentConfig)
    stated = adapter.validate_python({"type": "single_node", **deployment})
    if stated.type == "single_node":
        return stated.num_train_gpus + stated.num_infer_gpus
    infer_nodes = getattr(stated, "total_infer_nodes", stated.num_infer_nodes or 0)
    return (stated.num_train_nodes + infer_nodes) * stated.gpus_per_node


RECIPE_LAUNCHES = [
    (location, entrypoint, stack)
    for location, entrypoint, stack in LAUNCH_COMMANDS
    if entrypoint in ("rl", "sft", "pretrain") and stack[0].parts[0] == "recipes"
]


@pytest.mark.parametrize(
    ("entrypoint", "stack"),
    [(entrypoint, stack) for _, entrypoint, stack in RECIPE_LAUNCHES],
    ids=[location for location, _, _ in RECIPE_LAUNCHES],
)
def test_recipe_deployment_states_the_gpus_it_places(entrypoint: str, stack: list[Path]):
    """Tests that a recipe's `[deployment]` alone gives the GPUs the run takes, so a scheduler can read them there."""
    deployment: dict = {}
    for path in stack:
        deployment.update(tomllib.loads(path.read_text()).get("deployment", {}))
    args = [arg for path in stack for arg in ("@", path.as_posix())]
    config = cli(SCRIPT_CONFIGS[entrypoint], args=args)
    assert isinstance(config, EntrypointConfig)
    placed = sum(p.replicas * p.nodes * p.gpus_per_node for p in config.placement().values())
    assert stated_gpus(deployment, entrypoint) == placed, (
        f"[deployment] {deployment} states {stated_gpus(deployment, entrypoint)} GPUs but the run places {placed}: "
        "set its fields to what the run starts, e.g. num_infer_nodes for disaggregated inference."
    )


CONFIGS_DIR = Path("packages/prime-rl-configs/src/prime_rl/configs")
MAX_MODULE_LINES = 450
# RLConfig alone wires every rl component and spans most of this module.
LONG_MODULES = {"entrypoints/rl.py"}
# A layer may import only the layers listed for it.
LAYER_IMPORTS = {
    "base": (),
    "blocks": ("blocks",),
    "components": ("blocks", "components"),
    "entrypoints": ("blocks", "components", "entrypoints"),
}


def configs_modules() -> dict[str, Path]:
    """Module name of every file in prime_rl.configs, keyed to its path."""
    return {
        ".".join(("prime_rl", "configs", *path.relative_to(CONFIGS_DIR).with_suffix("").parts)).removesuffix(
            ".__init__"
        ): path
        for path in sorted(CONFIGS_DIR.rglob("*.py"))
    }


def test_config_layout():
    """Each public script parses an entrypoint config and each component script a component config, each kept in
    its own package."""
    scripts = tomllib.loads(Path("pyproject.toml").read_text())["project"]["scripts"]
    assert scripts.keys() - SCRIPT_CONFIGS.keys() == {"launch", "dashboard", "prepare-attempt"}
    for script, config_cls in SCRIPT_CONFIGS.items():
        module = scripts[script].split(":")[0]
        kind = "entrypoints" if issubclass(config_cls, EntrypointConfig) else "components"
        assert issubclass(config_cls, (EntrypointConfig, ComponentConfig)), f"{config_cls.__name__} has no marker"
        assert module.startswith(f"prime_rl.{kind}."), f"`{script}` runs {module}, not from prime_rl.{kind}"
        assert config_cls.__module__.startswith(f"prime_rl.configs.{kind}."), config_cls.__module__
        source = Path("src", *module.split(".")).with_suffix(".py").read_text()
        assert f"cli({config_cls.__name__})" in source, f"`{script}` does not parse {config_cls.__name__}"


def undocumented(cls: ast.ClassDef) -> list[str]:
    """The class (as ``<class>``) and the fields of ``cls`` that have no docstring. A ``type: Literal[...]``
    discriminator needs none: the class docstring describes the variant."""
    missing = [] if ast.get_docstring(cls) else ["<class>"]
    for statement, following in zip(cls.body, [*cls.body[1:], None]):
        if not isinstance(statement, ast.AnnAssign) or not isinstance(statement.target, ast.Name):
            continue
        name, annotation = statement.target.id, ast.unparse(statement.annotation)
        if name.startswith("_") or name == "model_config" or annotation.startswith("ClassVar"):
            continue
        if name == "type" and annotation.startswith("Literal"):
            continue
        documented = isinstance(following, ast.Expr) and isinstance(following.value, ast.Constant)
        if not (documented and isinstance(following.value.value, str)):
            missing.append(name)
    return missing


def test_config_package_follows_its_rules():
    """Enforce the rules in packages/prime-rl-configs/README.md#package-layout."""
    owners: dict[str, str] = {}
    components_per_entry: dict[str, list[str]] = {}
    for name, path in configs_modules().items():
        relative = path.relative_to(CONFIGS_DIR)
        layer = relative.parts[0].removesuffix(".py")
        if layer == "__init__":
            continue
        assert layer in LAYER_IMPORTS, f"{relative} is outside base, blocks, components and entrypoints"

        source = path.read_text()
        lines = source.count("\n")
        assert lines <= MAX_MODULE_LINES or relative.as_posix() in LONG_MODULES, (
            f"{relative} has {lines} lines; split it along its TOML sub-tables"
        )
        allowed = tuple(f"prime_rl.configs.{target}" for target in LAYER_IMPORTS[layer])
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.ImportFrom)
                and node.module is not None
                and node.module.startswith("prime_rl.configs.")
            ):
                assert node.module.startswith(allowed) or node.module == "prime_rl.configs.base", (
                    f"{relative} ({layer}) imports {node.module}"
                )

        module = importlib.import_module(name)
        classes = {cls for cls in vars(module).values() if isinstance(cls, type) and cls.__module__ == name}
        config_names = {cls.__name__ for cls in classes if issubclass(cls, BaseModel)}
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and node.name in config_names:
                assert undocumented(node) == [], f"{relative}: {node.name} lacks docstrings for {undocumented(node)}"
        for cls in classes:
            assert cls.__name__ not in owners, f"{cls.__name__} is defined in {owners[cls.__name__]} and {name}"
            owners[cls.__name__] = name
        component_configs = [cls.__name__ for cls in classes if issubclass(cls, ComponentConfig)]
        if layer == "components":
            assert len(component_configs) <= 1, f"{relative} defines {component_configs}"
            components_per_entry.setdefault(relative.parts[1].removesuffix(".py"), []).extend(component_configs)
        elif layer != "base":
            assert not component_configs, f"{relative} defines {component_configs} outside components/"
    del components_per_entry["__init__"]
    empty = sorted(entry for entry, component_configs in components_per_entry.items() if not component_configs)
    assert not empty, f"components/ entries without a component config: {empty}"


def test_config_utils_hold_no_config_logic():
    """Enforce rule 6 in packages/prime-rl-configs/README.md#package-layout."""
    for path in sorted((CONFIGS_DIR.parent / "utils").glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            module = node.module if isinstance(node, ast.ImportFrom) else None
            names = [alias.name for alias in node.names] if isinstance(node, ast.Import) else [module or ""]
            assert not any(name.startswith("prime_rl.configs") for name in names), f"{path.name} imports {names}"


class NestedConfig(BaseConfig):
    lr: float = 1e-4
    weight_decay: float = 0.01
    name: str = "default"


class VariantA(BaseModel):
    type: Literal["a"] = "a"
    alpha: float = 0.1
    shared: int = 1


class VariantB(BaseModel):
    type: Literal["b"] = "b"
    beta: float = 0.2
    shared: int = 1


VariantType = Annotated[VariantA | VariantB, Field(discriminator="type")]


class DummyConfig(BaseConfig):
    name: str = "experiment"
    seed: int = 42
    nested: NestedConfig = NestedConfig()
    variant: VariantType = VariantA()


def write_toml(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        tomli_w.dump(data, f)


def test_defaults():
    """All defaults are applied when no TOML or CLI args are given."""
    config = cli(DummyConfig, args=[])
    assert config.name == "experiment"
    assert config.seed == 42
    assert config.nested.lr == 1e-4
    assert config.nested.weight_decay == 0.01
    assert config.variant.type == "a"
    assert config.variant.alpha == 0.1


def test_rl_launcher_config_roundtrip(tmp_path):
    from prime_rl.utils.pathing import write_config

    config = cli(
        RLConfig,
        args=[
            "@",
            "dev/examples/reverse-text/rl.toml",
            "--output-dir",
            str(tmp_path / "outputs"),
            "--run.name",
            "roundtrip",
            "--trainer.loss.type",
            "icepop",
            "--trainer.loss.score-centering",
            "--trainer.loss.score-centering-topk",
            "4",
        ],
    )
    write_config(tmp_path / "rl.json", config)
    reloaded = cli(RLConfig, args=["@", str(tmp_path / "rl.json")])
    assert reloaded.run_dir == config.run_dir
    assert reloaded.trainer_config().weight_broadcast == config.trainer_config().weight_broadcast
    assert reloaded.orchestrator_config().train.source[0].sampling.logprobs == 4
    assert reloaded.engine_configs()["engine"].enable_return_sampling_mask
    assert reloaded.orchestrator.train.source[0].sampling.top_k is None


def test_pretrain_config_roundtrip(tmp_path):
    """A minimal pretrain TOML gets the pretraining defaults and survives the launcher's resolved config, which
    `uv run sft` rejects."""
    from prime_rl.utils.pathing import write_config

    write_toml(tmp_path / "pretrain.toml", {"data": {"source": [{"name": "web", "path": str(tmp_path / "tokens")}]}})
    config = cli(PretrainConfig, args=["@", str(tmp_path / "pretrain.toml"), "--output-dir", str(tmp_path)])
    assert config.data.type == "datatrove"
    assert (config.optim.type, config.optim.lr, config.optim.weight_decay) == ("adamw", 1e-3, 0.01)
    assert isinstance(config.scheduler, PretrainLinearSchedulerConfig)
    assert (config.scheduler.type, config.scheduler.warmup_steps, config.scheduler.decay_steps) == ("linear", 10, 0)

    write_config(tmp_path / "pretrain.json", config)
    assert cli(PretrainConfig, args=["@", str(tmp_path / "pretrain.json")]) == config
    assert not can_parse(SFTConfig, ["@", str(tmp_path / "pretrain.json")])

    muon = cli(PretrainConfig, args=["@", str(tmp_path / "pretrain.toml"), "--optim.type", "muon"])
    assert muon.optim.lr == 1e-3
    warmup = cli(PretrainConfig, args=["@", str(tmp_path / "pretrain.toml"), "--scheduler.warmup-steps", "100"])
    assert isinstance(warmup.scheduler, PretrainLinearSchedulerConfig)
    assert (warmup.scheduler.warmup_steps, warmup.scheduler.decay_steps) == (100, 0)


@pytest.mark.parametrize(
    ("data", "error"),
    [
        ({"source": [{"name": "a", "path": "a"}, {"name": "a", "path": "b"}]}, "names must be unique"),
        (
            {"source": [{"name": "a", "path": "a", "weight": 1.0}, {"name": "b", "path": "b"}]},
            "on every source or on none",
        ),
        (
            {"source": [{"name": "a", "path": "a", "weight": 0.0}, {"name": "b", "path": "b", "weight": 0.0}]},
            "more than 0",
        ),
    ],
)
def test_pretrain_data_rejects_invalid_sources(data: dict, error: str):
    with pytest.raises(ValidationError, match=error):
        PretrainDataConfig(**data)


def test_repetitions_need_max_steps():
    sources = {"source": [{"name": "a", "path": "a", "repetitions": 2.0}]}
    with pytest.raises(ValidationError, match="needs max_steps"):
        PretrainConfig.model_validate({"data": sources})


def test_val_set_defaults(tmp_path):
    """[[val.set]] are scored at the training seq_len unless they set their own, in rows of val.micro_batch_tokens:
    the training micro-batch or the longest set seq_len, whichever is larger, rounded up to a multiple of the CP
    degree."""
    path = str(tmp_path / "tokens")
    val_sets = [
        {"type": "documents", "name": "short", "path": path},
        {"type": "documents", "name": "long", "path": path, "seq_len": 4096},
    ]
    write_toml(
        tmp_path / "pretrain.toml",
        {
            "data": {"source": [{"name": "web", "path": path}], "seq_len": 1024, "micro_batch_size": 2},
            "val": {"set": val_sets},
        },
    )
    args = ["@", str(tmp_path / "pretrain.toml"), "--output-dir", str(tmp_path)]
    config = cli(PretrainConfig, args=args)
    assert config.val is not None
    assert [val_set.seq_len for val_set in config.val.set] == [1024, 4096]
    assert config.val.micro_batch_tokens == 4096
    assert not can_parse(PretrainConfig, [*args, "--val.micro-batch-tokens", "2048"])
    odd_set = json.dumps([{**val_sets[1], "seq_len": 4097}])
    cp_args = [*args, "--model.cp", "2", "--data.micro-batch-size", "1", "--val.set", odd_set]
    cp_val = cli(PretrainConfig, args=cp_args).val
    assert cp_val is not None and cp_val.micro_batch_tokens == 4098


@pytest.mark.parametrize("mode", MODES)
def test_launch_runs_the_entrypoint_of_the_mode(tmp_path, monkeypatch, mode: str):
    """`uv run launch` reads `mode` from the config files and runs that entrypoint with the same arguments."""
    from prime_rl.entrypoints import launch

    calls = []
    monkeypatch.setattr(importlib.import_module(f"prime_rl.entrypoints.{mode}"), "main", lambda: calls.append(mode))
    write_toml(tmp_path / "config.toml", {"mode": mode})
    monkeypatch.setattr(sys, "argv", ["launch", "@", str(tmp_path / "config.toml")])
    launch.main()
    assert calls == [mode]


def test_launch_needs_a_mode(tmp_path, monkeypatch):
    from prime_rl.entrypoints import launch

    write_toml(tmp_path / "config.toml", {"max_steps": 1})
    monkeypatch.setattr(sys, "argv", ["launch", "@", str(tmp_path / "config.toml")])
    with pytest.raises(SystemExit):
        launch.main()


def test_mode_must_match_the_entrypoint(tmp_path):
    """A mode entrypoint runs only its own mode, and an internal entrypoint none, from a TOML or a resolved JSON
    config."""
    write_toml(tmp_path / "pretrain.toml", {"mode": "pretrain"})
    (tmp_path / "pretrain.json").write_text(json.dumps({"mode": "pretrain"}))
    for file in ("pretrain.toml", "pretrain.json"):
        args = ["@", str(tmp_path / file)]
        check_mode("pretrain", args)
        for entrypoint in ("sft", "trainer"):
            with pytest.raises(SystemExit):
                check_mode(entrypoint, args)


def test_config_files_with_different_modes_conflict(tmp_path):
    write_toml(tmp_path / "base.toml", {"mode": "rl"})
    write_toml(tmp_path / "override.toml", {"mode": "sft"})
    with pytest.raises(SystemExit, match="conflicting modes"):
        check_mode("rl", ["@", str(tmp_path / "base.toml"), "@", str(tmp_path / "override.toml")])


def test_toml_partial_nested_override(tmp_path):
    """Partially overriding a nested model preserves unset field defaults."""
    write_toml(tmp_path / "cfg.toml", {"nested": {"lr": 3e-4}})
    config = cli(DummyConfig, args=["@", str(tmp_path / "cfg.toml")])
    assert config.nested.lr == 3e-4
    assert config.nested.weight_decay == 0.01
    assert config.nested.name == "default"


def test_toml_discriminated_union_default_type(tmp_path):
    """Overriding a discriminated union field without 'type' uses the default variant."""
    write_toml(tmp_path / "cfg.toml", {"variant": {"alpha": 0.9}})
    config = cli(DummyConfig, args=["@", str(tmp_path / "cfg.toml")])
    assert config.variant.type == "a"
    assert config.variant.alpha == 0.9
    assert config.variant.shared == 1


def test_toml_discriminated_union_switch_variant(tmp_path):
    """Providing an explicit 'type' switches to that variant."""
    write_toml(tmp_path / "cfg.toml", {"variant": {"type": "b"}})
    config = cli(DummyConfig, args=["@", str(tmp_path / "cfg.toml")])
    assert config.variant.type == "b"
    assert config.variant.beta == 0.2


@pytest.mark.parametrize(
    "penalty,expected_type",
    [
        ({}, LinearLengthPenaltyConfig),
        ({"num_output_tokens_weight": 0.5}, LinearLengthPenaltyConfig),
        ({"type": "linear"}, LinearLengthPenaltyConfig),
        ({"type": "linear-subagent"}, LinearSubagentLengthPenaltyConfig),
        ({"type": "linear-subagent", "subagent_token_weight": 0.2}, LinearSubagentLengthPenaltyConfig),
        ({"type": "cost", "weight": 4e-6, "num_input_tokens_weight": 0.25}, CostLengthPenaltyConfig),
    ],
)
def test_length_penalty_variants_are_opt_in(tmp_path, penalty, expected_type):
    assert GRPOAlgoConfig().length_penalty is None
    direct = GRPOAlgoConfig.model_validate({"length_penalty": penalty})
    write_toml(tmp_path / "penalty.toml", {"length_penalty": penalty})
    from_toml = cli(GRPOAlgoConfig, args=["@", str(tmp_path / "penalty.toml")])
    assert type(direct.length_penalty) is expected_type
    assert from_toml.length_penalty == direct.length_penalty
    assert direct.length_penalty is not None
    if isinstance(direct.length_penalty, LinearSubagentLengthPenaltyConfig):
        assert direct.length_penalty.subagent_token_weight == penalty.get("subagent_token_weight", 0.0)
    else:
        assert "subagent_token_weight" not in direct.length_penalty.model_dump()
    with pytest.raises(ValidationError):
        GRPOAlgoConfig.model_validate({"length_penalty": {"type": "linear", "subagent_token_weight": 0.0}})
    for bad in (
        {},
        {"weight": -1},
        {"weight": 4e-6, "num_input_tokens_weight": -0.25},
        {"weight": 4e-6, "alpha": 1.5},
        {"weight": 4e-6, "subagent_token_weight": 0.0},
    ):
        with pytest.raises(ValidationError):
            GRPOAlgoConfig.model_validate({"length_penalty": {"type": "cost", **bad}})


def test_toml_discriminated_union_override_switch_variant(tmp_path):
    """Providing an explicit 'type' overrides the default variant."""
    write_toml(tmp_path / "cfg.toml", {"variant": {"type": "b", "beta": 0.5}})
    config = cli(DummyConfig, args=["@", str(tmp_path / "cfg.toml")])
    assert config.variant.type == "b"
    assert config.variant.beta == 0.5


def test_cli_overrides_defaults():
    """CLI args override defaults."""
    config = cli(DummyConfig, args=["--name", "my-run", "--seed", "7"])
    assert config.name == "my-run"
    assert config.seed == 7
    assert config.nested.lr == 1e-4


def test_toml_overrides_defaults(tmp_path):
    """TOML overrides defaults."""
    write_toml(tmp_path / "cfg.toml", {"name": "my-run", "seed": 7, "nested": {"lr": 3e-4}})
    config = cli(DummyConfig, args=["@", str(tmp_path / "cfg.toml")])
    assert config.name == "my-run"
    assert config.seed == 7
    assert config.nested.lr == 3e-4


def test_cli_overrides_toml(tmp_path):
    """CLI args override TOML."""
    write_toml(tmp_path / "cfg.toml", {"seed": 1, "nested": {"lr": 3e-4}})
    config = cli(DummyConfig, args=["@", str(tmp_path / "cfg.toml"), "--seed", "99", "--nested.lr", "5e-5"])
    assert config.seed == 99
    assert config.nested.lr == 5e-5
    # TOML value not overridden by CLI should still be applied (not reverted to class default)
    assert config.nested.weight_decay == 0.01


def test_removed_fused_lm_head_chunk_size_field_is_rejected():
    with pytest.raises(ValidationError, match="fused_lm_head_chunk_size"):
        TrainerModelConfig.model_validate({"fused_lm_head_chunk_size": "auto"})


def test_icepop_is_an_optional_loss_with_validated_ratio_bounds():
    default_config = TrainerConfig()
    assert default_config.loss.type == "ipo"

    config = TrainerConfig.model_validate({"loss": {"type": "icepop", "ratio_low": 0.2, "ratio_high": 5.0}})
    assert config.loss.type == "icepop"
    assert config.loss.score_centering_topk == 128
    assert not config.loss.score_centering
    for unsupported in (
        {"type": "ipo_tis"},
        {"type": "score_centering"},
        {"type": "ipo", "score_centering": True},
        {"type": "icepop", "score_centering_topk": None},
    ):
        with pytest.raises(ValidationError):
            TrainerConfig.model_validate({"loss": unsupported})
    assert config.loss.ratio_low == 0.2
    assert config.loss.ratio_high == 5.0

    with pytest.raises(ValidationError, match="ratio_low must not exceed ratio_high"):
        TrainerConfig.model_validate({"loss": {"type": "icepop", "ratio_low": 5.0, "ratio_high": 0.2}})


def test_moe_runtime_defaults_are_independent_from_dense_quantization():
    config = TrainerModelConfig.model_validate({"quantization": {"type": "mxfp8"}})

    assert config.quantization is not None and config.quantization.type == "mxfp8"
    assert config.moe.compute.type == "bf16"
    assert config.moe.compute.backend == "torch"
    assert config.moe.dispatch.type == "torch"
    assert config.moe.dispatch.transport == "bf16"


@pytest.mark.parametrize(
    "model",
    [
        {"ep": 2, "moe": {"compute": {"type": "bf16", "backend": "sonicmoe"}}},
        {
            "ep": 2,
            "moe": {"compute": {"type": "bf16", "backend": "sonicmoe"}, "dispatch": {"type": "deepep"}},
        },
        {"moe": {"compute": {"type": "deepgemm_fp8"}}},
        {"moe": {"compute": {"type": "mxfp8", "recipe": "mxfp8_rceil_wgrad_with_hp"}}},
        {"ep": 2, "moe": {"dispatch": {"type": "deepep", "num_sms": 16}}},
        {
            "ep": 2,
            "moe": {
                "compute": {"type": "mxfp8"},
                "dispatch": {"type": "torch", "transport": "mxfp8"},
            },
        },
        {
            "ep": 2,
            "moe": {
                "compute": {"type": "mxfp8", "recipe": "mxfp8_rceil_wgrad_with_hp"},
                "dispatch": {"type": "deepep"},
            },
        },
        # The FP8 gathered experts run on every transport of the per-rank dispatch.
        {
            "ep": 8,
            "moe": {
                "compute": {"type": "deepgemm_fp8", "backend": "gathered"},
                "dispatch": {"type": "torch", "token_copies": "per_rank"},
            },
        },
        {
            "ep": 8,
            "moe": {
                "compute": {"type": "deepgemm_fp8", "backend": "gathered"},
                "dispatch": {"type": "torch", "token_copies": "per_rank", "copy_engine": True},
            },
        },
        {
            "moe": {
                "compute": {"type": "deepgemm_fp8", "backend": "gathered"},
                "dispatch": {"type": "torch", "token_copies": "per_rank", "copy_engine": True},
            }
        },
    ],
)
def test_supported_moe_runtime_configs(model):
    config = TrainerModelConfig.model_validate(model)
    assert config.moe.compute.resolve_layers(43) == set(range(43))


@pytest.mark.parametrize("backend", ["bf16", "deepgemm_fp8", "mxfp8"])
@pytest.mark.parametrize(
    ("selection", "num_layers", "selected"),
    [
        ("all", 10, set(range(10))),
        ("85%", 48, set(range(40))),
        ("100%", 3, {0, 1, 2}),
        ("0%", 3, set()),
        ("33.3%", 10, {0, 1, 2}),
        ([], 10, set()),
        ([2, 0], 10, {0, 2}),
        ([0, 2, 2], 3, {0, 2}),
    ],
)
def test_moe_compute_apply_to(backend, selection, num_layers, selected):
    config = TrainerModelConfig.model_validate({"moe": {"compute": {"type": backend, "apply_to": selection}}})
    config = TrainerModelConfig.model_validate_json(config.model_dump_json())
    assert config.moe.compute.resolve_layers(num_layers) == selected


@pytest.mark.parametrize("selection", ["*", "model.layers.*", "", "101%", "-1%", "nan%", [-1], [1.5], [True]])
def test_moe_compute_rejects_invalid_apply_to(selection):
    with pytest.raises(ValidationError, match="apply_to"):
        TrainerModelConfig.model_validate({"moe": {"compute": {"type": "mxfp8", "apply_to": selection}}})


def test_moe_compute_rejects_out_of_range_layer():
    config = TrainerModelConfig.model_validate({"moe": {"compute": {"type": "mxfp8", "apply_to": [3]}}})
    with pytest.raises(ValueError, match="out of range"):
        config.moe.compute.resolve_layers(3)


@pytest.mark.parametrize(("selection", "selected"), [("all", {0, 1, 2}), ("50%", {0}), ("[0, 2]", {0, 2})])
def test_moe_compute_apply_to_cli(selection, selected):
    config = cli(TrainerModelConfig, args=["--moe.compute.type", "mxfp8", "--moe.compute.apply-to", selection])
    assert config.moe.compute.resolve_layers(3) == selected


@pytest.mark.parametrize(
    ("model", "message"),
    [
        (
            {
                "ep": 2,
                "moe": {
                    "compute": {"type": "bf16"},
                    "dispatch": {"type": "torch", "transport": "mxfp8"},
                },
            },
            "MXFP8 transport requires",
        ),
        (
            {"ep": 8, "moe": {"dispatch": {"type": "mega_moe", "precision": "fp8", "llep": {}}}},
            "llep requires",
        ),
        (
            {"ep": 2, "moe": {"dispatch": {"type": "torch", "transport": "mxfp8", "token_copies": "per_rank"}}},
            'token_copies = "per_rank" is not implemented for transport = "mxfp8"',
        ),
        (
            {
                "moe": {"compute": {"type": "deepgemm_fp8", "backend": "grouped", "quantized_all_gather": True}},
                "lora": {},
            },
            "quantized_all_gather does not support LoRA",
        ),
        (
            {"quantization": {"type": "mxfp8", "quantized_all_gather": True}, "offload": "full"},
            'model.quantization.quantized_all_gather does not support model.offload = "full"',
        ),
        (
            {
                "moe": {"compute": {"type": "nvfp4", "quantized_all_gather": True}},
                "fusions": {"shard_fused_on_dim1": True},
            },
            "casts each FSDP shard of whole experts",
        ),
        (
            {
                "ep": 8,
                "moe": {
                    "compute": {"type": "mxfp8", "quantized_all_gather": True},
                    "dispatch": {"type": "mega_moe", "precision": "mxfp8"},
                },
            },
            "does not apply to Mega MoE layers",
        ),
        (
            {
                "ep": 8,
                "moe": {
                    "compute": {"type": "deepgemm_fp8", "backend": "gathered", "quantized_all_gather": False},
                    "dispatch": {"type": "torch", "token_copies": "per_rank", "copy_engine": True},
                },
            },
            "requires model.moe.compute.quantized_all_gather",
        ),
        (
            {"ep": 8, "moe": {"compute": {"type": "deepgemm_fp8", "fp8_dispatch": True}}},
            'fp8_dispatch requires backend = "gathered"',
        ),
        (
            {"ep": 2, "moe": {"dispatch": {"type": "torch", "token_copies": "per_rank", "copy_engine": True}}},
            'copy_engine requires model.moe.compute.backend = "gathered" on every layer',
        ),
        (
            {"ep": 2, "moe": {"compute": {"type": "bf16", "backend": "gathered"}}},
            'requires model.moe.dispatch.token_copies = "per_rank"',
        ),
    ],
)
def test_invalid_moe_runtime_configs_fail(model, message):
    with pytest.raises(ValidationError, match=message):
        TrainerModelConfig.model_validate(model)


@pytest.mark.parametrize(
    ("model", "message"),
    [
        ({"ac": {"mode": "selective", "targets": ["@self_attn"]}}, "Invalid activation checkpointing target"),
        ({"ac": {"mode": "selective", "targets": ["aten::mm@"]}}, "Invalid activation checkpointing target"),
        ({"ac": {"mode": "selective", "targets": ["aten::mm@a@b"]}}, "Invalid activation checkpointing target"),
        ({"ac": {"mode": "selective", "targets": ["aten::mm@self_attn"]}, "compile": None}, "require model.compile"),
    ],
)
def test_invalid_ac_targets_fail(model, message):
    with pytest.raises(ValidationError, match=message):
        TrainerModelConfig.model_validate(model)


@pytest.mark.parametrize(("cp", "expected"), [(1, 262144), (8, 32768)])
def test_mega_moe_buffer_defaults_to_a_cp_shard(cp, expected):
    mega_moe = {"type": "mega_moe", "precision": "mxfp8"}
    rl = TrainerConfig.model_validate({"model": {"seq_len": 262144, "cp": cp, "moe": {"dispatch": mega_moe}}})
    sft = SFTConfig.model_validate(
        {"model": {"cp": cp, "moe": {"dispatch": mega_moe}}, "data": {"fake": {}, "seq_len": 262144}}
    )

    assert isinstance(rl.model.moe.dispatch, MegaMoeMoEDispatchConfig)
    assert isinstance(sft.model.moe.dispatch, MegaMoeMoEDispatchConfig)
    assert rl.model.moe.dispatch.max_tokens_per_rank == expected
    assert sft.model.moe.dispatch.max_tokens_per_rank == expected


def test_mega_moe_buffer_covers_mxfp8_padding():
    # A 10000-token pack pads to 10240 (a multiple of cp * 32), 1280 tokens per rank
    config = TrainerConfig.model_validate(
        {
            "model": {
                "seq_len": 10000,
                "cp": 8,
                "quantization": {"type": "mxfp8"},
                "moe": {"dispatch": {"type": "mega_moe", "precision": "mxfp8"}},
            }
        }
    )

    assert isinstance(config.model.moe.dispatch, MegaMoeMoEDispatchConfig)
    assert config.model.moe.dispatch.max_tokens_per_rank == 1280


def test_mega_moe_buffer_smaller_than_a_cp_shard_fails():
    with pytest.raises(ValidationError, match="must be at least the tokens a rank holds"):
        TrainerConfig.model_validate(
            {
                "model": {
                    "seq_len": 262144,
                    "cp": 8,
                    "moe": {"dispatch": {"type": "mega_moe", "max_tokens_per_rank": 16384}},
                }
            }
        )


@pytest.mark.parametrize(
    "removed",
    [
        {"ep_comm_backend": "torch"},
        {"deepep_num_sms": 20},
        {"deepep_token_chunk_size": 1024},
        {"quantization": {"type": "fp8", "enable_grouped_gemm": True}},
        {"quantization": {"type": "mxfp8", "enable_a2a": True}},
    ],
)
def test_removed_moe_runtime_fields_are_rejected(removed):
    with pytest.raises(ValidationError):
        TrainerModelConfig.model_validate(removed)


@pytest.mark.parametrize("config_cls", [TrainerConfig, SFTConfig])
def test_optimizer_state_offload_keeps_legacy_default(config_cls):
    config = config_cls.model_validate({})

    assert config.model.offload == "optimizer"


def test_freeze_moe_router_auto_resolves_per_trainer():
    """``freeze_moe_router='auto'`` (the default) freezes the router for RL, not SFT; explicit values are kept."""
    assert TrainerConfig.model_validate({}).model.freeze_moe_router is True
    assert SFTConfig.model_validate({}).model.freeze_moe_router is False

    for config_cls in (TrainerConfig, SFTConfig):
        for freeze in (True, False):
            assert config_cls.model_validate({"model": {"freeze_moe_router": freeze}}).model.freeze_moe_router is freeze


@pytest.mark.parametrize("config_cls", [TrainerConfig, SFTConfig])
def test_full_optimizer_offload_disables_gradient_clipping(config_cls):
    with pytest.warns(UserWarning, match="Gradient clipping prevents optimizer-in-backward"):
        config = config_cls.model_validate(
            {
                "model": {"offload": "full"},
                "optim": {"max_norm": 1.0},
            }
        )

    assert config.optim.max_norm is None


@pytest.mark.parametrize("config_cls", [TrainerConfig, SFTConfig])
def test_full_optimizer_offload_keeps_muon_gradient_clipping(config_cls):
    config = config_cls.model_validate(
        {
            "model": {"offload": "full"},
            "optim": {"type": "muon", "max_norm": 1.0},
        }
    )
    assert config.optim.max_norm == 1.0


@pytest.mark.parametrize("config_cls", [TrainerConfig, SFTConfig])
def test_full_optimizer_offload_accepts_sign_sgd(config_cls):
    config = config_cls.model_validate(
        {
            "model": {"offload": "full"},
            "optim": {"type": "sign_sgd", "max_norm": None},
        }
    )
    assert config.model.offload == "full"
    assert config.optim.type == "sign_sgd"


def test_resolved_json_roundtrips_explicit_none(tmp_path):
    """An explicit None override survives the write/re-parse round-trip used by launches:
    resolved configs are JSON, which keeps nulls (TOML cannot)."""
    import json

    config = cli(TrainerConfig, args=["--model.compile", "None", "--optim.max_norm", "None"])
    assert config.model.compile is None
    assert config.optim.max_norm is None

    path = tmp_path / "cfg.json"
    path.write_text(json.dumps(dump_resolved_config(config)))
    reloaded = cli(TrainerConfig, args=["@", str(path)])
    assert reloaded.model.compile is None
    assert reloaded.optim.max_norm is None
    assert reloaded == config


@pytest.mark.parametrize(
    "config_class,source_args,expected_url,expected_key",
    [
        (
            EvalConfig,
            ["--source", '[{"env":{"id":"single_agent"}}]'],
            "https://configured.pinference.ai/api/v1",
            "PRIME_API_KEY",
        ),
        (
            SFTOnlineEvalConfig,
            ["--source", '[{"env":{"id":"single_agent"}}]'],
            "http://localhost:8000/v1",
            "VLLM_API_KEY",
        ),
        (OrchestratorModelConfig, [], "http://localhost:8000/v1", "VLLM_API_KEY"),
    ],
)
@pytest.mark.parametrize("overrides", [[], ["--client.skip-model-check"], ["--client.wait-for-ready-timeout", "10"]])
def test_client_defaults_survive_partial_overrides(
    monkeypatch, config_class, source_args, expected_url, expected_key, overrides
):
    monkeypatch.setenv("PRIME_INFERENCE_URL", "https://configured.pinference.ai/api/v1")
    config = cli(config_class, args=source_args + overrides)
    assert config.client.base_url == expected_url
    assert config.client.api_key_var == expected_key
    reloaded = config_class.model_validate_json(config.model_dump_json())
    assert reloaded.client == config.client


def test_env_algo_inherits_the_group_algo():
    config = OrchestratorConfig.model_validate(
        {
            "renderer": {"name": "qwen3"},  # echo needs the renderer's role attribution
            "train": {
                "algo": {"type": "echo", "roles": {"user": {"alpha": 0.1}}},
                "source": [
                    {"env": {"taskset": {"id": "reverse-text"}}, "algo": {"type": "grpo"}},
                    {"env": {"taskset": {"id": "reverse-text"}}, "name": "b"},
                    {"env": {"taskset": {"id": "reverse-text"}}, "name": "c", "algo": {"roles": {"tool": {}}}},
                ],
            },
        }
    )
    env_a, env_b, env_c = config.train.source
    # A different type is the env's own algorithm; no type keeps the group's.
    assert env_a.algo.type == "grpo"
    assert env_b.algo.type == "echo" and env_b.algo.roles.user.alpha == 0.1
    assert env_c.algo.type == "echo" and env_c.algo.roles.user.alpha == 0.1 and env_c.algo.roles.tool is not None

    # Resolved configs round-trip.
    dumped = config.model_dump(exclude_none=True)
    reloaded = OrchestratorConfig.model_validate(dumped)
    assert [env.algo.type for env in reloaded.train.source] == ["grpo", "echo", "echo"]


@pytest.mark.parametrize("group_token_key", ["max_tokens", "max_completion_tokens"])
@pytest.mark.parametrize("source_token_key", ["max_tokens", "max_completion_tokens"])
@pytest.mark.parametrize("source_token_limit", [200, None])
@pytest.mark.parametrize("nested_sampling", [False, True])
def test_sources_inherit_the_group_fields_they_leave_unset(
    group_token_key, source_token_key, source_token_limit, nested_sampling
):
    overrides = {source_token_key: source_token_limit, "top_k": 20}
    config = EvalConfig.model_validate(
        {
            "r": 4,
            "sampling": {
                group_token_key: 100,
                "temperature": 3.0,
                "reasoning_effort": "xhigh",
                "top_k": 40,
                "frequency_penalty": 0.5,
                "extra_body": {"a": 1},
            },
            "select": {"limit": 8, "include": {"idx": [":100"]}},
            "env": {"retries": {"max_retries": 3}},
            "source": [
                {"env": {"taskset": {"id": "gsm8k"}}},
                {
                    "name": "b",
                    "env": {"taskset": {"id": "gsm8k"}},
                    "group_size": 2,
                    "sampling": {
                        **({} if nested_sampling else overrides),
                        "reasoning_effort": "max",
                        "extra_body": {"b": 2, **(overrides if nested_sampling else {})},
                    },
                    "select": {"include": {"names": ["x"]}},
                },
            ],
        }
    )
    a, b = config.source
    assert (a.group_size, b.group_size) == (4, 2)
    assert isinstance(a.sampling, vf.SamplingConfig) and isinstance(b.sampling, vf.SamplingConfig)
    assert a.sampling.max_tokens == 100 and b.sampling.max_tokens == source_token_limit
    assert a.sampling.reasoning_effort == "xhigh" and getattr(a.sampling, "top_k") == 40
    assert b.sampling.model_dump(exclude_none=True) == {
        **({"max_tokens": source_token_limit} if source_token_limit is not None else {}),
        "temperature": 3.0,
        "reasoning_effort": "max",
        "top_k": 20,
        "frequency_penalty": 0.5,
        "a": 1,
        "b": 2,
    }
    assert b.select.limit == 8 and b.select.include.idx == [":100"] and b.select.include.names == ["x"]
    assert a.env.retries.max_retries == 3 and b.env.retries.max_retries == 3
    reloaded = EvalConfig.model_validate(config.model_dump(mode="json"))
    assert reloaded.source[1].model_dump() == b.model_dump()

    online = RLOnlineEvalConfig.model_validate(
        {
            "interval": 5,
            "source": [
                {"env": {"taskset": {"id": "gsm8k"}}},
                {"name": "b", "env": {"taskset": {"id": "gsm8k"}}, "interval": 2},
            ],
        }
    )
    assert online.intervals == {"gsm8k": 5, "b": 2}


def test_train_sources_can_use_their_own_group_sizes():
    def orchestrator(batch_size: int, **concurrency) -> OrchestratorConfig:
        return OrchestratorConfig.model_validate(
            {
                "batch_size": batch_size,
                "concurrency": concurrency,
                "train": {
                    "group_size": 16,
                    "source": [
                        {"env": {"taskset": {"id": "reverse-text"}}},
                        {"env": {"taskset": {"id": "reverse-text"}}, "name": "b", "group_size": 8},
                    ],
                },
            }
        )

    assert [source.group_size for source in orchestrator(64).train.source] == [16, 8]
    with pytest.raises(ValidationError, match="divisible by every train source"):
        orchestrator(40)
    with pytest.raises(ValidationError, match="largest train group_size"):
        orchestrator(64, max_inflight=8)


@pytest.mark.parametrize(
    "group", [TrainConfig, EvalSourcesConfig, ScheduledEvalConfig, EvalConfig, SFTOnlineEvalConfig]
)
def test_group_defaults_match_source_defaults(group):
    # An unset group field is not layered, so its default must be the source's.
    def default(field):
        value = field.get_default(call_default_factory=True)
        return value.model_dump() if isinstance(value, BaseModel) else value

    (source,) = get_args(group.model_fields["source"].annotation)
    for name, field in group.model_fields.items():
        if name not in ("source", "env") and name in source.model_fields:
            assert default(field) == default(source.model_fields[name]), f"{group.__name__}.{name}"


def test_only_truncated_policy_sources_request_replay():
    config = OrchestratorConfig.model_validate(
        {
            "renderer": {"name": "qwen3"},
            "train": {
                "source": [
                    {"name": "full", "env": {"taskset": {"id": "reverse-text"}}},
                    {"name": "nucleus", "env": {"taskset": {"id": "reverse-text"}}, "sampling": {"top_p": 0.95}},
                ]
            },
        }
    )

    full, nucleus = config.train.source
    assert "extra_args" not in full.sampling.extra_body
    assert nucleus.sampling.extra_body["extra_args"] == {"prl_replay": True}
    assert OrchestratorConfig.model_validate(config.model_dump(mode="json")) == config


def test_policy_sources_accept_different_top_p_values():
    config = OrchestratorConfig.model_validate(
        {
            "renderer": {"name": "qwen3"},
            "train": {
                "source": [
                    {
                        "name": "top-p-95",
                        "env": {"taskset": {"id": "reverse-text"}},
                        "sampling": {"top_p": 0.95},
                    },
                    {
                        "name": "top-p-97",
                        "env": {"taskset": {"id": "reverse-text"}},
                        "sampling": {"top_p": 0.97},
                    },
                ]
            },
        }
    )

    assert [source.sampling.top_k for source in config.train.source] == [10000, 10000]
    assert all(source.sampling.extra_body["extra_args"]["prl_replay"] for source in config.train.source)
    data = config.model_dump(mode="json")
    data["eval"] = {
        "source": [
            {"name": "nucleus", "env": {"taskset": {"id": "reverse-text"}}, "sampling": {"top_p": 0.95}},
            {"name": "greedy", "env": {"taskset": {"id": "reverse-text"}}, "sampling": {"temperature": 0}},
        ]
    }
    mixed = OrchestratorConfig.model_validate(data)
    assert mixed.eval is not None
    for source in mixed.eval.source:
        assert getattr(source.sampling, "top_k") == -1
        assert getattr(source.sampling, "logprobs") is None
    assert OrchestratorConfig.model_validate_json(mixed.model_dump_json()) == mixed


@pytest.mark.parametrize("frozen", [False, True])
@pytest.mark.parametrize(
    "sampling,agent_sampling,rejected",
    [
        ({}, {}, False),
        ({"top_p": 0.9}, {"max_completion_tokens": 200, "reasoning_effort": "high"}, False),
        ({}, {"extra_body": {"chat_template_kwargs": {"enable_thinking": True}}}, False),
        ({}, {"temperature": 1.0}, True),
        ({}, {"temperature": None}, True),
        ({}, {"extra_body": {"top_k": 20}}, True),
        ({}, {"frequency_penalty": 0.5}, True),
        ({}, {"extra_body": {"frequency_penalty": 0.5}}, True),
        ({"extra_body": {"frequency_penalty": 0.5}}, {}, True),
    ],
)
def test_policy_sampling_is_validated_before_rollouts(sampling, agent_sampling, rejected, frozen):
    source = {
        "env": {"taskset": {"id": "reverse-text"}, "agent": {"sampling": agent_sampling}},
        "sampling": sampling,
    }
    if frozen:
        source["algo"] = {
            "type": "sft",
            "teacher": {"name": "teacher", "base_url": "http://localhost:8000/v1"},
        }
    if rejected and not frozen:
        with pytest.raises(ValidationError, match="sampling"):
            TrainSourceConfig.model_validate(source)
    else:
        config = TrainSourceConfig.model_validate(source)
        assert TrainSourceConfig.model_validate_json(config.model_dump_json()) == config


def test_single_node_auto_inference_ports_follow_server_port():
    config = RLConfig.model_validate(
        {
            "trainer": {},
            "orchestrator": {},
            "inference": {"server": {"port": 8001}, "vllm": {"tensor_parallel_size": 1}},
            "deployment": {
                "type": "single_node",
                "gpus_per_node": 4,
                "num_train_gpus": 2,
                "num_infer_gpus": 2,
            },
        }
    )

    assert config.inference is not None
    assert config.engine_configs()["engine"].vllm.data_parallel_size == 2
    trainer_wb = config.trainer_config().weight_broadcast
    orch_wb = config.orchestrator_config().weight_broadcast
    assert isinstance(trainer_wb, NCCLWeightBroadcastConfig) and trainer_wb.inference_world_size == 2
    assert isinstance(orch_wb, NCCLWeightBroadcastConfig) and orch_wb.inference_world_size == 2
    assert config.inference.backend_port == 8101
    client, _ = wire_inference_client(
        config.orchestrator_config().model.client, None, config.orchestrator_config().inference, Wiring()
    )
    assert (client.base_url, client.admin_base_url) == ("http://localhost:8001/v1", ["http://localhost:8101/v1"])


@pytest.mark.parametrize(
    "client",
    [
        {"model": {"client": {"base_url": "http://localhost:8001/v1"}}},
        {"model": {"client": {"admin_base_url": ["http://localhost:8100/v1"]}}},
        {"model": {"client": {"admin_base_url": ["http://localhost:8100/v1"]}}, "inference_metrics_roles": ["decode"]},
    ],
)
def test_a_run_that_starts_inference_rejects_hand_set_endpoints(client):
    """The processes find the servers the run starts, so a hand-set URL can only disagree with them."""
    with pytest.raises(ValidationError, match=r"cannot be set with \[inference\]"):
        rl_config(inference={}, orchestrator=client)
    eval_client = {"client": client["model"]["client"], **{k: v for k, v in client.items() if k != "model"}}
    with pytest.raises(ValidationError, match=r"cannot be set with \[inference\]"):
        SFTConfig.model_validate({"eval": {**SFT_ONLINE_EVAL, **eval_client}, "inference": {}})
    multi_node = {"type": "multi_node", "num_train_nodes": 1, "num_infer_nodes": 1}
    with pytest.raises(ValidationError, match=r"cannot be set with \[inference\]"):
        SFTConfig.model_validate(
            {"eval": {**SFT_ONLINE_EVAL, **eval_client}, "inference": {}, "deployment": multi_node, "slurm": {}}
        )
    # Without [inference] they point at a server that the run does not start.
    rl_config(orchestrator={"model": {"client": {"base_url": "http://pool:8000/v1"}}})


def test_rl_warns_about_servers_it_does_not_start():
    with pytest.warns(UserWarning, match="does not start the policy inference server"):
        rl_config()
    teacher = {"name": "teacher", "base_url": "http://teacher:9000/v1"}
    source = {"env": {"taskset": {"id": "reverse-text"}}, "algo": {"type": "opd", "teacher": teacher}}
    with pytest.warns(UserWarning, match=r"does not start frozen models.*teacher \(http://teacher:9000/v1\)"):
        rl_config(inference={}, orchestrator={"train": {"source": [source]}})
    trainer_only = {"type": "multi_node", "num_train_nodes": 1}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        rl_config(
            deployment=trainer_only,
            slurm={},
            trainer={"data": {"fake": {}}},
            orchestrator={"train": {"source": [source]}},
        )


def test_rl_components_send_or_check_the_admin_token_by_their_config():
    from prime_rl.configs.base import AdminTokenUse, Launch, dump_launch

    def launch(config) -> Launch:
        return Launch.model_validate_json(dump_launch(config)["launch.json"])

    config = RLConfig.model_validate(
        {
            "trainer": {"control": {}},
            "orchestrator": {"control": {}},
            "inference": {"vllm": {"tensor_parallel_size": 1}},
            "deployment": {"type": "single_node", "gpus_per_node": 4, "num_train_gpus": 2, "num_infer_gpus": 2},
        }
    )
    uses = {key: component.admin_token_use() for key, component in config.components().items()}
    token = "PRIME_RL_ADMIN_TOKEN"
    assert uses["trainer"] == AdminTokenUse(checks=token)
    assert uses["engine"] == AdminTokenUse(checks=token, optional=True)
    assert uses["orchestrator"] == AdminTokenUse(sends=token, checks=token)
    assert uses["router"] == AdminTokenUse()
    assert {key: component.admin_token for key, component in launch(config).components.items()} == uses
    # An orchestrator that only sends the token still keeps it from the other processes of its run.
    sends_only = rl_config(inference=None)
    assert launch(sends_only).admin_token_vars == [token]
    # A standalone server checks only a token that its operator supplies: the launcher makes none, and keeps the
    # one supplied from the router.
    standalone = launch(InferenceConfig())
    assert (standalone.admin_token_vars, standalone.makes_admin_token) == ([token], False)
    assert launch(config).makes_admin_token


def test_sft_components_send_or_check_the_admin_token_by_their_config():
    from prime_rl.configs.base import AdminTokenUse

    config = SFTConfig.model_validate(
        {
            "control": {},
            "eval": {"source": [{"name": "reverse-text", "env": {"taskset": {"id": "reverse-text"}}}]},
            "inference": {},
            "deployment": {"num_train_gpus": 1, "num_infer_gpus": 1},
        }
    )
    uses = {key: component.admin_token_use() for key, component in config.components().items()}
    token = "PRIME_RL_ADMIN_TOKEN"
    assert uses["online-eval"].sends == token
    assert uses["trainer"] == AdminTokenUse(checks=token)
    assert uses["engine"] == AdminTokenUse(checks=token, optional=True)


SFT_ONLINE_EVAL = {"source": [{"name": "reverse-text", "env": {"taskset": {"id": "reverse-text"}}}]}


def test_sft_single_node_takes_no_inference_gpus_by_default():
    config = SFTConfig.model_validate({})

    assert isinstance(config.deployment, SupervisedSingleNodeDeploymentConfig)
    assert config.deployment.num_infer_gpus == 0
    assert {name: p.gpus_per_node for name, p in config.placement().items()} == {"trainer": 1}


def test_sft_online_evals_with_inference_require_inference_gpus():
    with pytest.raises(ValidationError, match="set deployment.num_infer_gpus"):
        SFTConfig.model_validate({"eval": SFT_ONLINE_EVAL, "inference": {}})


@pytest.mark.parametrize("transport", ["nccl", "modelexpress"])
def test_sft_online_evals_size_the_in_memory_transfer_group(transport):
    config = SFTConfig.model_validate(
        {
            "weight_broadcast": {"type": transport},
            "eval": SFT_ONLINE_EVAL,
            "inference": {},
            "deployment": {"num_train_gpus": 1, "num_infer_gpus": 2},
        }
    )

    trainer_wb = config.trainer_config().weight_broadcast
    assert isinstance(trainer_wb, (NCCLWeightBroadcastConfig, ModelExpressWeightBroadcastConfig))
    assert trainer_wb.inference_world_size == 2
    assert config.engine_configs()["engine"].weight_broadcast.type == transport
    online_eval = config.online_eval_config()
    assert online_eval is not None and online_eval.weight_broadcast == trainer_wb

    config = SFTConfig.model_validate(
        {
            "weight_broadcast": {"type": transport},
            "eval": SFT_ONLINE_EVAL,
            "inference": {},
            "deployment": {"type": "multi_node", "num_train_nodes": 1, "num_infer_nodes": 2},
            "max_steps": 10,
            "slurm": {},
        }
    )

    trainer_wb = config.trainer_config().weight_broadcast
    online_eval = config.online_eval_config()
    assert isinstance(trainer_wb, (NCCLWeightBroadcastConfig, ModelExpressWeightBroadcastConfig))
    assert online_eval is not None
    eval_wb = online_eval.weight_broadcast
    assert isinstance(eval_wb, (NCCLWeightBroadcastConfig, ModelExpressWeightBroadcastConfig))
    assert trainer_wb.inference_world_size == 16
    assert eval_wb.inference_world_size == 16


@pytest.mark.parametrize(
    "weight_broadcast",
    [
        {"type": "nccl", "host": "trainer"},
        {"type": "nccl", "inference_world_size": 2},
        {"type": "modelexpress", "inference_world_size": 2},
    ],
)
def test_weight_broadcast_section_rejects_the_fields_the_launcher_fills(weight_broadcast):
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        rl_config(weight_broadcast=weight_broadcast)
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        SFTConfig.model_validate({"weight_broadcast": weight_broadcast, "eval": SFT_ONLINE_EVAL, "inference": {}})


@pytest.mark.parametrize("launch", [True, False])
def test_multi_node_sft_online_evals_reach_the_modelexpress_server(tmp_path, monkeypatch, launch):
    from prime_rl.entrypoints.launcher import write_slurm_script
    from prime_rl.entrypoints.node_agent import LaunchComponent, node_map

    config = SFTConfig.model_validate(
        {
            "weight_broadcast": {"type": "modelexpress", "host": "mx-host"},
            "eval": SFT_ONLINE_EVAL,
            "inference": {},
            "deployment": {"type": "multi_node", "num_train_nodes": 1, "num_infer_nodes": 1},
            "max_steps": 10,
            "slurm": {"launch_modelexpress": launch},
            "output_dir": tmp_path,
        }
    )
    monkeypatch.setenv("PRL_RUN_ID", "run-id")
    script = write_slurm_script(config).read_text()

    # A job-scoped server is a component of the launch, on the trainer's first node (after the engine node).
    launch_path = config.run_dir / "launcher" / "bundles" / "run-id" / "resolved" / "launch.json"
    components = {
        key: LaunchComponent.model_validate(value)
        for key, value in json.loads(launch_path.read_text())["components"].items()
    }
    assert ("modelexpress-server" in components) == launch
    if launch:
        assert node_map(components, 2)["modelexpress-server"] == [1]
    # The trainer and the online evals find a job-scoped server in PRL_HOSTS, and an external one in their config.
    assert "--weight-broadcast.host" not in script
    components = config.components()
    assert ("modelexpress-server" in components) == launch
    trainer_comp, eval_comp = components["trainer"], components["online-eval"]
    assert isinstance(trainer_comp, SFTTrainerConfig) and isinstance(eval_comp, SFTOnlineEvalConfig)
    assert isinstance(trainer_comp.weight_broadcast, ModelExpressWeightBroadcastConfig)
    assert isinstance(eval_comp.weight_broadcast, ModelExpressWeightBroadcastConfig)
    hosts = {trainer_comp.weight_broadcast.host, eval_comp.weight_broadcast.host}
    assert hosts == {None if launch else "mx-host"}


def test_single_node_nccl_resolved_json_roundtrips(tmp_path):
    """The resolved rl.json re-parses (as a SLURM launch does) to the same config."""
    import json

    config = RLConfig.model_validate(
        {
            "trainer": {},
            "orchestrator": {},
            "inference": {"vllm": {"tensor_parallel_size": 1}},
            "deployment": {"type": "single_node", "gpus_per_node": 4, "num_train_gpus": 2, "num_infer_gpus": 2},
        }
    )
    path = tmp_path / "rl.json"
    path.write_text(json.dumps(dump_resolved_config(config)))
    reloaded = cli(RLConfig, args=["@", str(path)])
    reloaded_wb = reloaded.trainer_config().weight_broadcast
    assert isinstance(reloaded_wb, NCCLWeightBroadcastConfig) and reloaded_wb.inference_world_size == 2
    assert reloaded == config


def test_rl_nccl_broadcast_needs_two_gpus():
    with pytest.raises(ValidationError, match="at least 2 GPUs"):
        RLConfig.model_validate(
            {
                "trainer": {"data": {"fake": {}}},
                "orchestrator": {},
                "weight_broadcast": {"type": "nccl"},
                "deployment": {"type": "single_node", "gpus_per_node": 1, "num_train_gpus": 1, "num_infer_gpus": 0},
            }
        )


def test_multi_node_auto_inference_parallelism():
    config = RLConfig.model_validate(
        {
            "trainer": {},
            "orchestrator": {},
            "inference": {"vllm": {"tensor_parallel_size": 4}},
            "deployment": {
                "type": "multi_node",
                "gpus_per_node": 8,
                "num_train_nodes": 1,
                "num_infer_nodes": 2,
            },
            "slurm": {},
        }
    )

    assert config.inference is not None
    engine = config.engine_configs()["engine"]
    assert engine.vllm.data_parallel_size_local == 2
    assert engine.vllm.data_parallel_size == 2


def test_disaggregated_inference_inherits_deployment_gpus_per_node():
    inf_deployment: dict[str, Any] = {"type": "disaggregated"}
    config: dict[str, Any] = {
        "trainer": {},
        "orchestrator": {},
        "inference": {"vllm": {"tensor_parallel_size": 2}, "deployment": inf_deployment},
        "deployment": {"type": "multi_node", "gpus_per_node": 4, "num_train_nodes": 1},
        "slurm": {},
    }
    resolved = RLConfig.model_validate(config)
    assert resolved.inference is not None
    assert resolved.inference.deployment.gpus_per_node == 4
    assert resolved.inference.vllm.data_parallel_size_local == 2

    config["deployment"].pop("gpus_per_node")
    inf_deployment["gpus_per_node"] = 4
    with pytest.raises(ValidationError, match="gpus_per_node must match"):
        RLConfig.model_validate(config)


def test_modelexpress_under_pd_transfers_to_every_prefill_and_decode_gpu():
    config = RLConfig.model_validate(
        {
            "weight_broadcast": {"type": "modelexpress"},
            "trainer": {},
            "orchestrator": {},
            "inference": {"deployment": {"type": "disaggregated"}},
            "deployment": {"type": "multi_node", "num_train_nodes": 1, "num_infer_nodes": 2},
            "slurm": {},
        }
    )

    trainer_wb = config.trainer_config().weight_broadcast
    orch_wb = config.orchestrator_config().weight_broadcast
    assert isinstance(trainer_wb, ModelExpressWeightBroadcastConfig) and trainer_wb.inference_world_size == 16
    assert isinstance(orch_wb, ModelExpressWeightBroadcastConfig) and orch_wb.inference_world_size == 16
    orchestrator = config.orchestrator_config()
    _, roles = wire_inference_client(orchestrator.model.client, None, orchestrator.inference, Wiring())
    assert roles == ["prefill"] * 8 + ["decode"] * 8


def test_ac_none_disables_ac_offloading():
    config = TrainerModelConfig.model_validate({"ac": None})
    assert config.ac is None
    assert config.ac_offloading is None


def test_shared_model_name_propagates_to_subconfigs():
    model_name = "PrimeIntellect/test-model"
    config = RLConfig.model_validate(
        {
            "model": {"name": model_name},
            "trainer": {},
            "orchestrator": {"renderer": {"name": "qwen3"}},
            "inference": {},
        }
    )
    assert config.trainer.model.name == model_name
    assert config.orchestrator.model.name == model_name
    assert config.inference is not None and config.inference.vllm.model == model_name
    assert config.trainer.tokenizer.name == model_name


def test_shared_tokenizer_propagates_when_subconfigs_unset():
    config = RLConfig.model_validate(
        {
            "model": {"name": "my-model"},
            "tokenizer": {"name": "my-tokenizer"},
            "trainer": {},
            "orchestrator": {"renderer": {"name": "qwen3"}},
        }
    )
    assert config.trainer.tokenizer.name == "my-tokenizer"


def test_shared_and_sub_tokenizer_name_conflict_raises():
    """Setting tokenizer.name in both [tokenizer] and [trainer.tokenizer]
    is a config conflict — the sub-config would silently win, and any later
    CLI override of [tokenizer].name would silently no-op for the trainer."""
    with pytest.raises(ValidationError, match=r"tokenizer.name.*trainer.tokenizer.name"):
        RLConfig.model_validate(
            {
                "model": {"name": "my-model"},
                "tokenizer": {"name": "shared-tok"},
                "trainer": {"tokenizer": {"name": "trainer-tok"}},
                "orchestrator": {"renderer": {"name": "qwen3"}},
            }
        )


def test_tokenizer_name_falls_back_to_model_name_when_unset():
    config = RLConfig.model_validate(
        {
            "model": {"name": "my-model"},
            "tokenizer": {"trust_remote_code": True},
            "trainer": {},
            "orchestrator": {"renderer": {"name": "qwen3"}},
        }
    )
    assert config.trainer.tokenizer.name == "my-model"
    assert config.trainer.tokenizer.trust_remote_code is True


def test_explicit_subconfig_tokenizer_name_survives_shared_model_propagation():
    """Shared ``[model] name = "M"`` must not clobber an explicit
    ``[trainer.tokenizer] name = "T"``: the propagator fills only absent values."""
    config = RLConfig.model_validate(
        {
            "model": {"name": "M"},
            "trainer": {"tokenizer": {"name": "explicit-trainer-tok"}},
            "orchestrator": {"renderer": {"name": "qwen3"}},
        }
    )
    assert config.trainer.model.name == "M"
    assert config.orchestrator.model.name == "M"
    assert config.trainer.tokenizer.name == "explicit-trainer-tok"


def test_tokenizer_chat_template_mismatch_raises():
    with pytest.raises(ValidationError, match="chat_template"):
        RLConfig.model_validate(
            {
                "trainer": {"tokenizer": {"chat_template": "A"}},
                "orchestrator": {"renderer": {"name": "qwen3"}},
                "inference": {"vllm": {"chat_template": "B"}},
            }
        )


def test_shared_seq_len_propagates_to_subconfigs():
    config = RLConfig.model_validate(
        {
            "seq_len": 4096,
            "trainer": {},
            "orchestrator": {"renderer": {"name": "qwen3"}},
        }
    )
    assert config.trainer.model.seq_len == 4096
    assert config.orchestrator.seq_len == 4096


def test_shared_and_sub_seq_len_conflict_raises():
    """Setting seq_len at the shared level and on a sub-config is a conflict —
    forces the user to pick one place to express the value rather than
    relying on the silent 'sub wins' rule."""
    with pytest.raises(ValidationError, match=r"seq_len.*trainer.model.seq_len"):
        RLConfig.model_validate(
            {
                "seq_len": 4096,
                "trainer": {"model": {"seq_len": 8192}},
                "orchestrator": {"renderer": {"name": "qwen3"}},
            }
        )


def test_shared_and_sub_model_name_conflict_raises():
    """Setting model.name at the shared level and on a sub-config is a conflict."""
    with pytest.raises(ValidationError, match=r"model.name.*trainer.model.name"):
        RLConfig.model_validate(
            {
                "model": {"name": "X"},
                "trainer": {"model": {"name": "Y"}},
                "orchestrator": {"renderer": {"name": "qwen3"}},
            }
        )


@pytest.mark.parametrize("component", ["trainer", "orchestrator"])
@pytest.mark.parametrize(
    "field",
    [
        {"max_steps": 10},
        {"resume": {}},
        {"ckpt": {"interval": 5}},
        {"monitors": {"wandb": {}}},
        {"rollout_transport": {}},
    ],
)
def test_run_level_fields_are_set_once_for_the_run(component, field):
    """The trainer and the orchestrator always share these, so ``rl`` takes them only at the top level."""
    sections = {"trainer": {}, "orchestrator": {"renderer": {"name": "qwen3"}}}
    sections[component] = {**sections[component], **field}
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        RLConfig.model_validate(sections)


def test_run_level_fields_reach_trainer_and_orchestrator():
    config = RLConfig.model_validate(
        {
            "max_steps": 7,
            "resume": {"step": 3},
            "rollout_transport": {"port": 6000},
            "monitors": {"wandb": {"project": "p", "entity": "e", "group": "g", "tags": ["a"]}},
            "trainer": {},
            "orchestrator": {"renderer": {"name": "qwen3"}},
        }
    )
    for component in (config.trainer_config(), config.orchestrator_config()):
        assert component.max_steps == 7
        assert component.resume is not None and component.resume.step == 3
        assert component.rollout_transport.port == 6000
        assert component.monitors.wandb == config.monitors.wandb


def test_trainer_chat_template_cascades_to_inference():
    """``[trainer.tokenizer] chat_template`` set directly (no shared
    ``[tokenizer] chat_template``) must still reach
    ``inference.vllm.chat_template`` so vLLM's ``--chat-template`` is wired
    up. Regression: the original ``auto_setup_tokenizer`` cascaded this; the
    refactored propagator must keep doing it."""
    config = RLConfig.model_validate(
        {
            "model": {"name": "Qwen/Qwen3-0.6B"},
            "trainer": {"tokenizer": {"chat_template": "TPL"}},
            "orchestrator": {"renderer": {"name": "qwen3"}},
            "inference": {},
        }
    )
    assert config.trainer.tokenizer.chat_template == "TPL"
    assert config.inference is not None
    assert config.inference.vllm.chat_template == "TPL"


def test_rl_monitors_disable_and_name_both_components():
    """CLI ``--no-monitors.wandb`` lands as the string "None" and turns the monitor off for both components."""
    config = RLConfig.model_validate(
        {
            "monitors": {"wandb": "None", "file": "None", "prime": {"name": "shared-prime"}},
            "trainer": {},
            "orchestrator": {"renderer": {"name": "qwen3"}},
        }
    )
    for component in (config.trainer_config(), config.orchestrator_config()):
        assert component.monitors.wandb is None and component.monitors.file is None
        assert component.monitors.prime is not None and component.monitors.prime.name == "shared-prime"


def test_an_explicit_wandb_name_also_names_the_prime_run():
    config = RLConfig.model_validate(
        {
            "monitors": {"wandb": {"name": "w"}, "prime": {}},
            "trainer": {},
            "orchestrator": {"renderer": {"name": "qwen3"}},
        }
    )
    prime = config.orchestrator_config().monitors.prime
    assert prime is not None and prime.name == "w"


def test_shared_and_subconfig_disjoint_fields_coexist():
    """Per-field mutex only forbids conflicts on the SAME field — disjoint
    fields in [model] vs [trainer.model] are fine."""
    config = RLConfig.model_validate(
        {
            "model": {"name": "Qwen/Qwen3-0.6B"},
            "trainer": {"model": {"attn": "flash_attention_3"}},
            "orchestrator": {"renderer": {"name": "qwen3"}},
        }
    )
    assert config.trainer.model.name == "Qwen/Qwen3-0.6B"
    assert config.trainer.model.attn == "flash_attention_3"


def test_run_dir_propagates_through_cli(tmp_path):
    """Sub-configs receive the run directory (output_dir / run.name) resolved from the CLI."""
    toml_path = tmp_path / "cfg.toml"
    write_toml(
        toml_path,
        {
            "max_steps": 1,
            "seq_len": 128,
            "model": {"name": "Qwen/Qwen3-0.6B"},
            "monitors": {"wandb": {}},
            "trainer": {},
            "orchestrator": {"batch_size": 16, "train": {"group_size": 1}},
            "inference": {},
        },
    )
    shared_out = tmp_path / "shared"
    config = cli(RLConfig, args=["@", str(toml_path), "--output-dir", str(shared_out), "--run.name", "my-exp"])
    assert config.run_dir == shared_out / "my-exp"
    assert config.trainer_config().output_dir == shared_out / "my-exp"
    assert config.orchestrator_config().output_dir == shared_out / "my-exp"
    # Unset monitor names inherit run.name
    assert config.monitors.wandb is not None and config.monitors.wandb.name == "my-exp"
    trainer_wandb = config.trainer_config().monitors.wandb
    orch_wandb = config.orchestrator_config().monitors.wandb
    assert trainer_wandb is not None and orch_wandb is not None
    assert trainer_wandb.name == orch_wandb.name == "my-exp"


def test_orchestrator_renderer_auto_rejects_unmapped_model():
    """Default ``renderer`` (AutoRendererConfig) must reject models not in MODEL_RENDERER_MAP."""
    with pytest.raises(ValidationError, match="no renderer is registered"):
        OrchestratorConfig.model_validate({"model": {"name": "not-a-real-org/not-a-real-model"}})


def test_orchestrator_renderer_auto_accepts_mapped_model():
    """The default Qwen model is in MODEL_RENDERER_MAP and should validate cleanly."""
    config = OrchestratorConfig.model_validate({"model": {"name": "Qwen/Qwen3-0.6B"}})
    assert config.renderer is not None
    assert config.renderer.name == "auto"


def test_sft_renderer_auto_accepts_prime_qwen_model():
    config = SFTConfig.model_validate({"model": {"name": "PrimeIntellect/Qwen3-0.6B"}})
    assert config.renderer.name == "auto"


def test_sft_rejects_model_without_renderer_for_real_data():
    with pytest.raises(ValidationError, match="requires a typed renderer"):
        SFTConfig.model_validate({"model": {"name": "not-a-real-org/not-a-real-model"}})


def test_sft_allows_model_without_renderer_for_fake_data():
    config = SFTConfig.model_validate({"model": {"name": "not-a-real-org/not-a-real-model"}, "data": {"fake": {}}})
    assert config.renderer.name == "auto"


def test_sft_source_columns_override_data_columns():
    config = SFTDataConfig.model_validate(
        {
            "columns": {"tools": "schemas"},
            "source": [{"name": "a", "dataset": "x", "columns": {"messages": "chat"}}, {"name": "b", "dataset": "y"}],
        }
    )
    assert [
        (source.columns.messages, source.columns.tools) for source in config.source if source.columns is not None
    ] == [
        ("chat", "schemas"),
        ("messages", "schemas"),
    ]


@pytest.mark.parametrize(
    ("sources", "message"),
    [
        ([{"name": "a", "dataset": "x"}, {"name": "a", "dataset": "y"}], "names must be unique"),
        ([{"name": "a", "dataset": "x", "weight": 1}, {"name": "b", "dataset": "y"}], "on every source or on none"),
        ([{"name": "a", "dataset": "x", "weight": 0}], "sum to more than 0"),
    ],
)
def test_sft_sources_reject_invalid_mixtures(sources, message):
    with pytest.raises(ValidationError, match=message):
        SFTDataConfig.model_validate({"source": sources})


def test_sft_val_rejects_fake_data():
    with pytest.raises(ValidationError, match="not fake data"):
        SFTConfig.model_validate({"val": {"data": {"fake": {}}}})


def test_orchestrator_explicit_renderer_skips_unmapped_check():
    """Explicit renderer.name bypasses the auto-resolution check — user opted in."""
    config = OrchestratorConfig.model_validate(
        {
            "model": {"name": "not-a-real-org/not-a-real-model"},
            "renderer": {"name": "qwen3"},
        }
    )
    assert config.renderer is not None
    assert config.renderer.name == "qwen3"


def test_orchestrator_renderer_none_rejected():
    """A renderer is required (training is renderer-only): the non-optional type rejects None."""
    with pytest.raises(ValidationError, match="renderer"):
        OrchestratorConfig.model_validate(
            {
                "model": {"name": "not-a-real-org/not-a-real-model"},
                "renderer": None,
            }
        )


def test_orchestrator_explicit_renderer_with_unmapped_model():
    """An explicit renderer name is enough for a model that isn't registered."""
    config = OrchestratorConfig.model_validate(
        {"model": {"name": "not-a-real-org/not-a-real-model"}, "renderer": {"name": "qwen3"}}
    )
    assert config.renderer.name == "qwen3"


def test_shared_model_name_resolves_inference_parsers():
    """Shared [model] name must reach inference.vllm BEFORE VllmConfig's after-validator
    runs auto_resolve_parsers — i.e. the parsers resolve from the propagated name, not
    from an empty default.
    """
    config = RLConfig.model_validate(
        {
            "model": {"name": "Qwen/Qwen3-Coder-30B-A3B-Instruct"},
            "trainer": {},
            "orchestrator": {"renderer": {"name": "qwen3"}},
            "inference": {},
        }
    )
    assert config.inference is not None
    assert config.inference.vllm.model == "Qwen/Qwen3-Coder-30B-A3B-Instruct"
    assert config.inference.vllm.tool_call_parser == "qwen3_coder"


def test_explicit_inference_parser_wins_over_auto():
    """Explicit inference.vllm.tool_call_parser is preserved even when the shared model
    name would otherwise auto-resolve to something else."""
    config = RLConfig.model_validate(
        {
            "model": {"name": "Qwen/Qwen3-Coder-30B-A3B-Instruct"},
            "trainer": {},
            "orchestrator": {"renderer": {"name": "qwen3"}},
            "inference": {"vllm": {"tool_call_parser": "hermes"}},
        }
    )
    assert config.inference is not None
    assert config.inference.vllm.tool_call_parser == "hermes"


def test_pd_role_connectors():
    mooncake = {"type": "mooncake", "cpu": {"num_bytes": 1000}}
    deployment: dict[str, Any] = {
        "type": "disaggregated",
        "decode_kv_cache_offload": {**mooncake, "cpu": {"num_bytes": 0}},
    }
    config = InferenceConfig(deployment=deployment, slurm={}, kv_cache_offload=mooncake)
    prefill_kv = config.engine_config(role="prefill").build_kv_transfer_config()
    decode_kv = config.engine_config(role="decode").build_kv_transfer_config()
    assert prefill_kv is not None and decode_kv is not None
    prefill = prefill_kv["kv_connector_extra_config"]["connectors"]
    decode = decode_kv["kv_connector_extra_config"]["connectors"]
    assert [c["kv_connector"] for c in prefill] == ["NixlConnector", "MooncakeStoreConnector"]
    assert [c["kv_connector"] for c in decode] == ["NixlConnector", "MooncakeStoreConnector"]
    # The store lookup runs off the scheduler thread.
    assert prefill[1]["kv_connector_extra_config"]["lookup_async"] is True
    assert decode[1]["kv_connector_extra_config"]["save_decode_cache"]

    with pytest.raises(ValidationError, match="decode_kv_cache_offload"):
        InferenceConfig(deployment=deployment, slurm={}, kv_cache_offload=mooncake, hisparse={"host_pool_gib": 160})
    deployment["decode_kv_cache_offload"] = None
    config = InferenceConfig(
        deployment=deployment, slurm={}, kv_cache_offload=mooncake, hisparse={"host_pool_gib": 160}
    )
    decode_kv = config.engine_config(role="decode").build_kv_transfer_config()
    assert decode_kv is not None
    decode = decode_kv["kv_connector_extra_config"]["connectors"]
    assert [c["kv_connector"] for c in decode] == ["NixlConnector", "HiSparseConnector"]
    assert config.engine_config(role="prefill").hisparse is None

    native = {"type": "native", "cpu": {"num_bytes": 1000}}
    config = InferenceConfig(deployment=deployment, slurm={}, kv_cache_offload=native, hisparse={"host_pool_gib": 160})
    prefill_offload = config.engine_config(role="prefill").kv_cache_offload
    assert prefill_offload is not None and prefill_offload.type == "native"
    assert config.engine_config(role="decode").kv_cache_offload is None

    with pytest.raises(ValidationError, match="native KV cache offload"):
        InferenceConfig(
            kv_cache_offload={"type": "native", "cpu": {"num_bytes": 1000}}, hisparse={"host_pool_gib": 160}
        )


def test_pd_bidirectional_kv_transfer():
    deployment = {"type": "disaggregated", "bidirectional_kv_transfer": {"decode_blocks_ttl_s": 600}}
    config = InferenceConfig(deployment=deployment, slurm={})
    assert isinstance(config.deployment, DisaggregatedInferenceDeploymentConfig)
    assert config.deployment.bidirectional_kv_transfer is not None
    assert config.deployment.bidirectional_kv_transfer.effective_router_ttl_s == 570

    for role in ("prefill", "decode"):
        connector = config.engine_config(role=role).build_kv_transfer_config()
        assert connector is not None
        assert connector["kv_connector"] == "NixlConnector"
        assert connector["kv_connector_extra_config"] == {
            "num_threads": 1,
            "bidirectional_kv_xfer": True,
            "decoder_kv_blocks_ttl": 600,
        }

    # The per-role engine configs drop `deployment`; bidirectional transfer survives through the persisted TTL.
    role = EngineConfig(**dump_resolved_config(config.engine_config(role="decode")))
    role_kv = role.build_kv_transfer_config()
    assert role_kv is not None and role_kv["kv_connector_extra_config"]["decoder_kv_blocks_ttl"] == 600

    with pytest.raises(ValidationError, match="shorter than decode_blocks_ttl_s"):
        InferenceConfig(
            deployment={**deployment, "bidirectional_kv_transfer": {"decode_blocks_ttl_s": 60, "router_ttl_s": 60}},
            slurm={},
        )
    with pytest.raises(ValidationError, match="requires the vllm-router"):
        InferenceConfig(deployment=deployment, slurm={}, router={"type": "llm-d"})
    with pytest.raises(ValidationError, match="HiSparse"):
        InferenceConfig(deployment=deployment, slurm={}, hisparse={"host_pool_gib": 160})

    # One-way P/D is unchanged: no bidirectional flags.
    config = InferenceConfig(deployment={"type": "disaggregated"}, slurm={})
    decode = config.engine_config(role="decode").build_kv_transfer_config()
    assert decode is not None and decode["kv_connector_extra_config"] == {"num_threads": 1}


def test_pd_spill_to_store_runs_the_store_connector_in_capacity_only_mode():
    store = {"type": "mooncake", "cpu": {"num_bytes": 1000}}
    deployment = {
        "type": "disaggregated",
        "bidirectional_kv_transfer": {"decode_blocks_ttl_s": 20, "spill_to_store": {}},
    }
    config = InferenceConfig(deployment=deployment, kv_cache_offload=store, slurm={})
    # The router keeps handles past the lease, so a late turn reaches prefill and is fetched from the store.
    assert isinstance(config.deployment, DisaggregatedInferenceDeploymentConfig)
    assert config.deployment.bidirectional_kv_transfer is not None
    assert config.deployment.bidirectional_kv_transfer.effective_router_ttl_s == 3600

    for role in ("prefill", "decode"):
        role_config = EngineConfig(**dump_resolved_config(config.engine_config(role=role)))
        role_kv = role_config.build_kv_transfer_config()
        assert role_kv is not None
        nixl, mooncake = role_kv["kv_connector_extra_config"]["connectors"]
        assert nixl["kv_connector_extra_config"] == {
            "num_threads": 1,
            "bidirectional_kv_xfer": True,
            "decoder_kv_blocks_ttl": 20,
            "prime_rl_spill_lead_s": 10.0,
            "prime_rl_spill_fetch_wait_s": 6.0,
        }
        # vLLM's store connector only mounts the client: no lookups, no loads, no saves (not even decode's).
        assert mooncake == {
            "kv_connector": "MooncakeStoreConnector",
            "kv_role": "kv_consumer",
            "kv_connector_extra_config": {"lookup_async": True, "enable_lookup": False},
        }

    with pytest.raises(ValidationError, match="needs a Mooncake kv_cache_offload"):
        InferenceConfig(deployment=deployment, slurm={})
    with pytest.raises(ValidationError, match="longer than"):
        InferenceConfig(
            deployment={
                **deployment,
                "bidirectional_kv_transfer": {"decode_blocks_ttl_s": 10, "spill_to_store": {}},
            },
            kv_cache_offload=store,
            slurm={},
        )

    # Without the spill the store connector keeps its usual role under P/D.
    plain = InferenceConfig(
        deployment={"type": "disaggregated", "bidirectional_kv_transfer": {"decode_blocks_ttl_s": 480}},
        kv_cache_offload=store,
        slurm={},
    )
    plain_kv = plain.engine_config(role="decode").build_kv_transfer_config()
    assert plain_kv is not None
    mooncake = plain_kv["kv_connector_extra_config"]["connectors"][1]
    assert mooncake["kv_role"] == "kv_both" and mooncake["kv_connector_extra_config"]["save_decode_cache"] is True
    assert "enable_lookup" not in mooncake["kv_connector_extra_config"]


def test_pd_role_engines_bake_in_their_role_vllm_and_env():
    from prime_rl.configs.base import dump_components

    deployment = {
        "type": "disaggregated",
        "prefill_port": 8100,
        "decode_port": 8200,
        "prefill_env_vars": {"UCX_TLS": "cuda_ipc,rc"},
        "decode_env_vars": {"UCX_TLS": "rc"},
        "decode_vllm_overrides": {"max_num_seqs": 64},
    }
    config = InferenceConfig(
        deployment=deployment,
        slurm={},
        vllm={"tensor_parallel_size": 1, "enable_expert_parallel": True},
        env_vars={"COMMON_VAR": "1"},
    )

    components = dump_components(config)
    prefill = EngineConfig(**components["engine-prefill"])
    decode = EngineConfig(**components["engine-decode"])

    assert prefill.server.port == 8100
    assert prefill.vllm.data_parallel_size == 8
    assert prefill.vllm.data_parallel_size_local == 8
    assert prefill.vllm.api_server_count == 8
    assert prefill.vllm.enable_expert_parallel is True
    assert prefill.to_namespace().all2all_backend == "deepep_high_throughput"
    assert prefill.env_vars == {
        "COMMON_VAR": "1",
        "VLLM_USE_BREAKABLE_CUDAGRAPH": "0",
        "UCX_TLS": "cuda_ipc,rc",
    }

    assert decode.server.port == 8200
    assert decode.to_namespace().all2all_backend == "deepep_low_latency"
    assert decode.to_namespace().compilation_config == {"cudagraph_mode": "FULL_DECODE_ONLY"}
    assert decode.to_namespace().max_num_seqs == 64
    assert decode.env_vars == {"COMMON_VAR": "1", "UCX_TLS": "rc"}

    custom = InferenceConfig(
        deployment={**deployment, "prefill_vllm_overrides": {"all2all_backend": "flashinfer_nvlink_one_sided"}},
        slurm={},
    )
    assert "VLLM_USE_BREAKABLE_CUDAGRAPH" not in custom.engine_config(role="prefill").env_vars


def test_rl_components_carry_the_router_and_one_engine_per_pd_role():
    from prime_rl.configs.base import dump_components

    config = RLConfig(
        trainer={},
        orchestrator={},
        deployment={"type": "multi_node", "num_train_nodes": 1, "num_infer_nodes": 2, "gpus_per_node": 8},
        inference={
            "deployment": {"type": "disaggregated", "num_prefill_replicas": 1, "num_decode_replicas": 1},
            "router": {"type": "vllm-router", "policy": "consistent_hash", "request_timeout_secs": 600},
            "vllm": {"tensor_parallel_size": 1},
        },
        slurm={},
    )
    components = dump_components(config)
    assert components["router"]["router"]["policy"] == "consistent_hash"
    assert components["router"]["router"]["request_timeout_secs"] == 600
    assert {"engine-prefill", "engine-decode"} <= components.keys() and "engine" not in components
    assert components["engine-prefill"]["pd_kv_transfer"] == {"bidirectional": None, "nic_affinity": True}
    assert components["engine-prefill"]["server_per_rank"] and components["engine-decode"]["server_per_rank"]
    # The launcher hands each engine the run's admin token, so none may serve its admin routes open.
    assert components["engine-prefill"]["server"]["require_admin_token"]
    assert components["engine-decode"]["server"]["require_admin_token"]


def test_default_moe_backend_env_applies_only_when_unset(monkeypatch):
    monkeypatch.delenv("PRL_DEFAULT_MOE_BACKEND", raising=False)
    assert not hasattr(EngineConfig().to_namespace(), "moe_backend")

    monkeypatch.setenv("PRL_DEFAULT_MOE_BACKEND", "triton")
    assert EngineConfig().to_namespace().moe_backend == "triton"
    assert EngineConfig(vllm={"moe_backend": "flashinfer_trtllm"}).to_namespace().moe_backend == "flashinfer_trtllm"


def test_pd_role_engines_set_multi_node_dp_sizes():
    from prime_rl.configs.base import dump_components

    config = InferenceConfig(
        deployment={
            "type": "disaggregated",
            "prefill_nodes_per_replica": 2,
            "decode_nodes_per_replica": 8,
            "num_prefill_replicas": 4,
            "num_decode_replicas": 1,
        },
        slurm={},
        vllm={"tensor_parallel_size": 1},
    )
    components = dump_components(config)
    prefill = EngineConfig(**components["engine-prefill"])
    decode = EngineConfig(**components["engine-decode"])

    assert (prefill.vllm.data_parallel_size, prefill.vllm.data_parallel_size_local, prefill.vllm.api_server_count) == (
        16,
        8,
        8,
    )
    assert (decode.vllm.data_parallel_size, decode.vllm.data_parallel_size_local, decode.vllm.api_server_count) == (
        64,
        8,
        8,
    )


def test_served_eval_accepts_uniform_per_rank_roles_for_internal_dp():
    from prime_rl.configs.components.online_eval import ServedEvalConfig

    source = [{"env": {"taskset": {"id": "harbor"}}}]
    cfg = ServedEvalConfig(
        source=source,
        client={"admin_base_url": ["http://p0:8100/v1", "http://p1:8100/v1", "http://d0:8200/v1"]},
        inference_metrics_roles=["prefill"] * 16 + ["decode"] * 8,
    )
    assert cfg.inference_metrics_roles is not None and len(cfg.inference_metrics_roles) == 24

    with pytest.raises(ValidationError, match="inference_metrics_roles"):
        ServedEvalConfig(
            source=source,
            client={"admin_base_url": ["http://p0:8100/v1", "http://d0:8200/v1"]},
            inference_metrics_roles=["prefill", "decode", "prefill", "decode"],
        )


CUSTOM_RENDERER_SOURCE = """
from typing import Literal

from renderers.configs import BaseRendererConfig


class InstructedRendererConfig(BaseRendererConfig):
    name: Literal["instructed"] = "instructed"
    _template_fields = frozenset({"instruction"})

    instruction: str = "Think step by step."


class InstructedRenderer:
    config_class = InstructedRendererConfig
"""


@pytest.fixture
def custom_renderer_import_path(tmp_path):
    path = tmp_path / "instructed_renderer.py"
    path.write_text(CUSTOM_RENDERER_SOURCE)
    return f"{path}:InstructedRenderer"


def test_sft_config_accepts_custom_renderer(tmp_path, custom_renderer_import_path):
    config_file = tmp_path / "sft.toml"
    config_file.write_text(
        tomli_w.dumps(
            {
                "model": {"name": "PrimeIntellect/Qwen3-0.6B"},
                "data": {"source": [{"name": "reverse", "dataset": "willcb/R1-reverse-wikipedia-paragraphs-v1-1000"}]},
                "renderer": {"name": "custom", "import_path": custom_renderer_import_path, "instruction": "Be brief."},
            }
        )
    )

    config = cli(SFTConfig, args=["@", str(config_file)])

    assert config.renderer.name == "custom"
    custom_cfg: Any = custom_renderer_config(config.renderer)
    assert custom_cfg.name == "instructed"
    assert custom_cfg.instruction == "Be brief."


def test_orchestrator_config_accepts_custom_renderer(tmp_path, custom_renderer_import_path):
    config_file = tmp_path / "orch.toml"
    config_file.write_text(
        tomli_w.dumps(
            {
                "model": {"name": "PrimeIntellect/Qwen3-0.6B-Reverse-Text-SFT"},
                "renderer": {"name": "custom", "import_path": custom_renderer_import_path},
            }
        )
    )

    config = cli(OrchestratorConfig, args=["@", str(config_file)])

    assert config.renderer.name == "custom"
    custom_cfg: Any = custom_renderer_config(config.renderer)
    assert custom_cfg.instruction == "Think step by step."


def test_custom_renderer_rejects_unknown_fields(tmp_path, custom_renderer_import_path):
    config_file = tmp_path / "sft.toml"
    config_file.write_text(
        tomli_w.dumps(
            {
                "model": {"name": "PrimeIntellect/Qwen3-0.6B"},
                "renderer": {"name": "custom", "import_path": custom_renderer_import_path, "depth": 3},
            }
        )
    )

    with pytest.raises(ConfigFileError, match="depth"):
        cli(SFTConfig, args=["@", str(config_file)])


@pytest.mark.parametrize("top_k", [32, 256])
@pytest.mark.parametrize("top_p", [0.9, 1.0])
def test_score_centering_captures_complete_bounded_support(top_k, top_p):
    config = RLConfig.model_validate(
        {
            "trainer": {"loss": {"type": "icepop", "score_centering": True}},
            "orchestrator": {
                "train": {
                    "source": [
                        {
                            "env": {"taskset": {"id": "reverse-text"}},
                            "sampling": {"top_k": top_k, "top_p": top_p},
                        }
                    ]
                }
            },
            "inference": {},
        }
    )
    assert config.orchestrator_config().train.source[0].sampling.logprobs == 1
    assert config.engine_configs()["engine"].enable_return_sampling_mask
    assert RLConfig.model_validate_json(config.model_dump_json()) == config


@pytest.mark.parametrize(
    ("config_cls", "default_type"),
    [(PretrainConfig, "scratch"), (SFTConfig, "pretrained"), (TrainerConfig, "pretrained")],
)
def test_model_init_type_defaults_per_entrypoint(tmp_path, config_cls, default_type: str):
    data = {"data": {"source": [{"name": "tokens", "path": str(tmp_path)}]}} if config_cls is PretrainConfig else {}
    assert config_cls.model_validate(data).model.init.type == default_type
    # A [model.init] table without a type keeps the entrypoint's default.
    assert config_cls.model_validate({**data, "model": {"init": {}}}).model.init.type == default_type


def test_model_init_seed_belongs_to_scratch():
    init = SFTConfig.model_validate({"model": {"init": {"type": "scratch", "seed": 1}}}).model.init
    assert isinstance(init, ScratchInit) and init.seed == 1
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        SFTConfig.model_validate({"model": {"init": {"seed": 1}}})


@pytest.mark.parametrize("init_type", ["hf", "ckpt"])
def test_model_init_types_of_earlier_versions_fail(init_type: str):
    with pytest.raises(ValidationError, match="does not match any of the expected tags: 'scratch', 'pretrained'"):
        SFTConfig.model_validate({"model": {"init": {"type": init_type}}})


def test_model_init_scratch_rejects_lora():
    with pytest.raises(ValidationError, match='model.init.type = "scratch" does not load'):
        SFTConfig.model_validate({"model": {"init": {"type": "scratch"}, "lora": {}}})


@pytest.mark.parametrize("merge", [False, True])
def test_rl_lora_serves_the_adapter_unless_merged_on_the_trainer(merge: bool):
    config = RLConfig.model_validate(
        {
            "trainer": {"model": {"lora": {"merge_for_inference": merge}}},
            "orchestrator": {},
            "inference": {"vllm": {"tensor_parallel_size": 1}},
            "deployment": {"type": "single_node", "gpus_per_node": 4, "num_train_gpus": 2, "num_infer_gpus": 2},
        }
    )

    assert config.weight_broadcast is not None and config.weight_broadcast.type == ("nccl" if merge else "filesystem")
    resolved_inf = config.resolved_inference()
    assert resolved_inf is not None and resolved_inf.vllm.enable_lora is not merge


def test_merged_lora_rejects_modelexpress_in_place_staging():
    with pytest.raises(ValidationError, match="IN_PLACE"):
        TrainerConfig.model_validate(
            {
                "model": {"lora": {"merge_for_inference": True}},
                "weight_broadcast": {"type": "modelexpress", "staging_mode": "IN_PLACE"},
            }
        )


@pytest.mark.parametrize("tokenizer", [None, "Qwen/Qwen3-0.6B"])
def test_inference_parsers_resolve_from_the_tokenizer_name(tokenizer: str | None):
    data = {
        "model": {"name": "runs/sft/checkpoints/step_500"},
        "trainer": {},
        "orchestrator": {
            "train": {"source": [{"env": {"taskset": {"id": "reverse-text"}}}]},
            "renderer": {"name": "qwen3"},
        },
        "inference": {},
    }
    if tokenizer is None:
        with pytest.warns(UserWarning, match="set tokenizer.name"):
            config = RLConfig.model_validate(data)
        assert config.inference is not None and config.inference.vllm.tool_call_parser is None
    else:
        config = RLConfig.model_validate({**data, "tokenizer": {"name": tokenizer}})
        assert config.inference is not None and config.inference.vllm.tool_call_parser == "hermes"


def test_rl_shared_model_init_reaches_the_trainer():
    config = RLConfig.model_validate(
        {
            "model": {"init": {"type": "scratch", "seed": 3}},
            "trainer": {},
            "orchestrator": {
                "train": {"source": [{"env": {"taskset": {"id": "reverse-text"}}}]},
                "renderer": {"name": "qwen3"},
            },
        }
    )
    assert config.trainer.model.init.type == "scratch" and config.trainer.model.init.seed == 3


@pytest.mark.parametrize(
    ("init_type", "explicit", "load_format"),
    [("pretrained", None, None), ("scratch", None, "dummy"), ("scratch", "auto", "auto")],
)
def test_inference_loads_dummy_weights_for_a_scratch_init(
    init_type: str, explicit: str | None, load_format: str | None
):
    vllm = {"speculative_config": {"method": "eagle3", "model": "drafts/eagle3"}}
    if explicit is not None:
        vllm["load_format"] = explicit
    config = RLConfig.model_validate(
        {
            "model": {"init": {"type": init_type}},
            "trainer": {},
            "orchestrator": {
                "train": {"source": [{"env": {"taskset": {"id": "reverse-text"}}}]},
                "renderer": {"name": "qwen3"},
            },
            "inference": {"vllm": vllm},
        }
    )
    namespace = config.engine_configs()["engine"].to_namespace()
    assert getattr(namespace, "load_format", None) == load_format
    draft_load_config = {"load_format": "auto"} if load_format == "dummy" else None
    assert namespace.speculative_config.get("draft_load_config") == draft_load_config
    assert RLConfig.model_validate_json(config.model_dump_json()) == config


def test_modelexpress_serves_a_draft_and_swaps_it():
    config = RLConfig.model_validate(
        {
            "weight_broadcast": {"type": "modelexpress"},
            "trainer": {},
            "orchestrator": {
                "train": {"source": [{"env": {"taskset": {"id": "reverse-text"}}}]},
                "renderer": {"name": "qwen3"},
            },
            "inference": {"vllm": {"speculative_config": {"method": "eagle3", "model": "drafts/eagle3"}}},
        }
    )
    spec = config.orchestrator_config().speculative_decoding
    assert spec is not None and spec.draft == Path("drafts/eagle3")


@pytest.mark.parametrize(
    ("init_type", "vllm", "match"),
    [
        ("scratch", {"speculative_config": {"method": "mtp"}}, "reads its draft weights from model.name"),
        ("scratch", {"speculative_config": {"model": "drafts/qwen3-0.6b"}}, "with the target's load format"),
        ("pretrained", {"load_format": "dummy", "speculative_config": {"method": "mtp"}}, "reads its draft weights"),
    ],
)
def test_a_draft_without_its_own_weights_fails_under_a_dummy_target(init_type: str, vllm: dict, match: str):
    with pytest.raises(ValidationError, match=match):
        RLConfig.model_validate(
            {
                "model": {"init": {"type": init_type}},
                "trainer": {},
                "orchestrator": {
                    "train": {"source": [{"env": {"taskset": {"id": "reverse-text"}}}]},
                    "renderer": {"name": "qwen3"},
                },
                "inference": {"vllm": vllm},
            }
        )


def test_score_centering_replays_top_p_alone():
    config = RLConfig.model_validate(
        {
            "trainer": {"loss": {"type": "icepop", "score_centering": True}},
            "orchestrator": {
                "train": {"source": [{"env": {"taskset": {"id": "reverse-text"}}, "sampling": {"top_p": 0.95}}]}
            },
            "inference": {},
        }
    )
    sampling = config.orchestrator_config().train.source[0].sampling
    assert sampling.top_k == 10000 and sampling.logprobs == 1
    assert sampling.extra_body["extra_args"]["prl_replay"]
    assert config.engine_configs()["engine"].enable_return_sampling_mask


def test_rl_nvfp4_experts_set_up_matching_engines():
    def rl(vllm, env_vars=None):
        return RLConfig.model_validate(
            {
                "trainer": {"model": {"moe": {"compute": {"type": "nvfp4", "four_over_six": True}}}},
                "orchestrator": {},
                "inference": {"vllm": {"tensor_parallel_size": 1, **vllm}, "env_vars": env_vars or {}},
                "deployment": {"type": "single_node", "gpus_per_node": 2, "num_train_gpus": 1, "num_infer_gpus": 1},
            }
        )

    nvfp4 = {"quantization": "online", "quantization_config": {"linear": "mxfp8", "moe": "nvfp4_per_token"}}
    engine = rl(nvfp4).engine_configs()["engine"]
    assert engine.env_vars["FLASHINFER_NVFP4_4OVER6"] == "1"
    assert engine.env_vars["FLASHINFER_DISABLE_FP4_QUANT_FAST_MATH"] == "1"
    assert engine.vllm.moe_backend == "flashinfer_trtllm"
    with pytest.raises(ValueError, match="moe_backend"):
        rl({**nvfp4, "moe_backend": "flashinfer_cutedsl"})
    with pytest.raises(ValueError, match="nvfp4_per_token"):
        rl({"quantization": "mxfp8"})
    with pytest.raises(ValueError, match="FLASHINFER_NVFP4_4OVER6"):
        rl(nvfp4, {"FLASHINFER_NVFP4_4OVER6": "0"})


@pytest.mark.parametrize(
    ("kv_cache_dtype", "kv_precision", "resolved"),
    [(None, "auto", "auto"), ("bfloat16", "auto", "bf16"), ("fp8", "auto", "auto"), ("bfloat16", "fp8", "fp8")],
)
def test_rl_kv_precision_follows_a_bf16_kv_cache(kv_cache_dtype, kv_precision, resolved):
    vllm = {"tensor_parallel_size": 1} | ({"kv_cache_dtype": kv_cache_dtype} if kv_cache_dtype else {})
    config = RLConfig.model_validate(
        {
            "trainer": {"model": {"kv_precision": kv_precision}},
            "orchestrator": {},
            "inference": {"vllm": vllm},
            "deployment": {"type": "single_node", "gpus_per_node": 2, "num_train_gpus": 1, "num_infer_gpus": 1},
        }
    )
    assert config.trainer.model.kv_precision == resolved


@pytest.mark.parametrize("rollouts", [False, True])
def test_ckpt_rollouts_reaches_the_orchestrator(rollouts):
    config = RLConfig.model_validate(
        {
            "ckpt": {"interval": 5},
            "trainer": {},
            "orchestrator": {"renderer": {"name": "qwen3"}, "ckpt": {"rollouts": rollouts}},
        }
    )
    orch_ckpt, trainer_ckpt = config.orchestrator_config().ckpt, config.trainer_config().ckpt
    assert orch_ckpt is not None and trainer_ckpt is not None
    assert orch_ckpt.rollouts is rollouts
    assert orch_ckpt.interval == trainer_ckpt.interval == 5
    assert RLConfig.model_validate_json(config.model_dump_json()) == config


def test_ckpt_rollouts_is_off_by_default():
    config = RLConfig.model_validate({"ckpt": {}, "trainer": {}, "orchestrator": {"renderer": {"name": "qwen3"}}})
    orch_ckpt = config.orchestrator_config().ckpt
    assert orch_ckpt is not None
    assert orch_ckpt.rollouts is False
    assert orch_ckpt.rollouts_save_timeout == 120


def test_ckpt_rollouts_save_timeout_reaches_the_orchestrator():
    config = RLConfig.model_validate(
        {
            "ckpt": {},
            "trainer": {},
            "orchestrator": {"renderer": {"name": "qwen3"}, "ckpt": {"rollouts": True, "rollouts_save_timeout": 900}},
        }
    )
    orch_ckpt = config.orchestrator_config().ckpt
    assert orch_ckpt is not None and orch_ckpt.rollouts_save_timeout == 900
    assert RLConfig.model_validate_json(config.model_dump_json()) == config
    with pytest.raises(ValueError):
        RLConfig.model_validate(
            {
                "ckpt": {},
                "trainer": {},
                "orchestrator": {"renderer": {"name": "qwen3"}, "ckpt": {"rollouts_save_timeout": 0}},
            }
        )


def test_ckpt_takes_shared_settings_at_the_top_and_component_settings_in_the_sections():
    """``[ckpt]`` holds what the trainer and the orchestrator must agree on. Each component section holds the
    settings that only it reads, so every field has one place."""
    config = RLConfig.model_validate(
        {
            "ckpt": {"output_dir": "/ckpts", "keep_last": 3, "keep_interval": 100},
            "trainer": {"ckpt": {"skip_optimizer": True}},
            "orchestrator": {"renderer": {"name": "qwen3"}, "ckpt": {"rollouts": True}},
        }
    )
    trainer, orchestrator = config.trainer_config().ckpt, config.orchestrator_config().ckpt
    assert trainer is not None and orchestrator is not None
    for ckpt in (trainer, orchestrator):
        assert (ckpt.output_dir, ckpt.keep_last, ckpt.keep_interval) == (Path("/ckpts"), 3, 100)
    assert trainer.skip_optimizer and orchestrator.rollouts
    for component_field in ("skip_optimizer", "rollouts"):
        with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
            rl_config(ckpt={component_field: True})
    with pytest.raises(ValidationError, match=r"\[trainer.ckpt\] needs \[ckpt\]"):
        rl_config(trainer={"ckpt": {"skip_optimizer": True}})


def test_trace_options_reach_only_the_orchestrator():
    """Only the orchestrator logs episodes, so it alone takes the file monitor's trace options."""
    config = rl_config(
        monitors={"file": {"compress": False}},
        orchestrator={"monitors": {"file": {"trace_sample": 0.1, "live": False}}},
    )
    orchestrator, trainer = config.orchestrator_config().monitors.file, config.trainer_config().monitors.file
    assert orchestrator is not None and trainer is not None
    assert (orchestrator.trace_sample, orchestrator.live, orchestrator.compress) == (0.1, False, False)
    assert (trainer.trace_sample, trainer.live, trainer.compress) == (1.0, True, False)
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        rl_config(monitors={"file": {"trace_sample": 0.1}})
    off = rl_config(monitors={"file": None}, orchestrator={"monitors": {"file": {"live": False}}})
    assert off.orchestrator_config().monitors.file is None


def test_env_worker_pool_uses_ckpt_output_dir_as_save_root(tmp_path):
    from prime_rl.entrypoints.attempt import write_bundle

    ckpt_dir = tmp_path / "external_ckpts"
    config = RLConfig.model_validate(
        {
            "output_dir": str(tmp_path / "run"),
            "ckpt": {"output_dir": str(ckpt_dir)},
            "trainer": {},
            "orchestrator": {
                "renderer": {"name": "qwen3"},
                "ckpt": {"rollouts": True},
                "train": {"source": [{"env": {"taskset": {"id": "harbor"}}}]},
            },
        }
    )
    cfg_dir = write_bundle(config, config.run_dir)
    pool_configs = list((cfg_dir / "envs" / "train").glob("*.json"))
    assert pool_configs
    data = json.loads(pool_configs[0].read_text())
    assert Path(data["output_dir"]) == ckpt_dir.resolve()


def _rl_config_with_env_sources(tmp_path) -> RLConfig:
    """A run with a launcher-managed train source, an eval source, and an externally served one."""
    return RLConfig.model_validate(
        {
            "output_dir": str(tmp_path / "run"),
            "trainer": {},
            "orchestrator": {
                "renderer": {"name": "qwen3"},
                "train": {
                    "source": [
                        {"env": {"taskset": {"id": "harbor"}}},
                        {
                            "name": "remote",
                            "env": {"taskset": {"id": "harbor"}},
                            "serve": {"address": "tcp://pool:5000"},
                        },
                    ]
                },
                "eval": {"source": [{"env": {"taskset": {"id": "harbor"}}}]},
            },
        }
    )


@pytest.mark.parametrize(
    "limit,group_size,control,cap,expected",
    [
        (57, 2, {}, 128, 1),
        (58, 2, {}, 128, 1),  # would grow only after forwarding the last rollout
        (117, 1, {}, 128, None),
        (117, 1, None, 116, None),  # a cap permits refill after the threshold is reached
        (None, 1, None, 64, 1),
        (None, 1, {}, 64, None),
    ],
)
def test_eval_pool_skips_the_broker_only_if_growth_cannot_serve_work(limit, group_size, control, cap, expected):
    config = EvalConfig(
        source=[{"env": {"id": "single_agent"}}],
        select={"limit": limit},
        group_size=group_size,
        concurrency={"min_inflight": cap, "max_inflight": cap},
        control=control,
    )
    (component,) = config.components().values()
    assert isinstance(component, EnvWorkerPoolConfig)
    assert isinstance(component.serve.pool, ElasticPoolConfig)
    assert component.eval_only and component.serve.pool.max_workers == expected
    assert isinstance(config.source[0].serve.pool, ElasticPoolConfig)
    assert config.source[0].serve.pool.max_workers is None


def test_rl_launcher_writes_exactly_the_components(tmp_path):
    from prime_rl.configs.base import dump_components
    from prime_rl.entrypoints.attempt import write_bundle
    from prime_rl.utils.pathing import env_worker_pool_command, env_worker_pool_names

    config = _rl_config_with_env_sources(tmp_path)
    cfg_dir = write_bundle(config, config.run_dir)
    keys = list(config.components())

    components = dump_components(config)
    assert keys == list(components)
    # The externally served source gets no pool.
    assert sorted(name for name in components if name.startswith("envs/")) == ["envs/eval/harbor", "envs/train/harbor"]
    assert components["envs/eval/harbor"]["eval_only"]
    assert not components["envs/train/harbor"]["eval_only"]
    assert env_worker_pool_names(keys, "train") == env_worker_pool_names(keys, "eval") == ["harbor"]
    for name, component in components.items():
        assert json.loads((cfg_dir / f"{name}.json").read_text()) == component
    # Each pool listens on a fixed port, which the orchestrator connects to on each of the pool's hosts.
    assert components["envs/train/harbor"]["port"] != components["envs/eval/harbor"]["port"]
    assert components["orchestrator"]["env_worker_pool_ports"] == {
        key: components[key]["port"] for key in ("envs/train/harbor", "envs/eval/harbor")
    }
    assert env_worker_pool_command(cfg_dir, "train", "harbor") == [
        "env-worker-pool",
        "@",
        (cfg_dir / "envs" / "train" / "harbor.json").as_posix(),
    ]


def test_sft_launcher_writes_exactly_the_components(tmp_path):
    from prime_rl.configs.base import dump_components
    from prime_rl.entrypoints.attempt import write_bundle

    config = SFTConfig.model_validate(
        {
            "eval": SFT_ONLINE_EVAL,
            "inference": {},
            "deployment": {"num_infer_gpus": 1},
            "resume": {"step": 5},
            "output_dir": tmp_path,
        }
    )
    cfg_dir = write_bundle(config, config.run_dir)

    components = dump_components(config)
    assert {"trainer", "online-eval", "engine"} <= components.keys()
    for name, component in components.items():
        assert json.loads((cfg_dir / f"{name}.json").read_text()) == component
    assert components["online-eval"]["resume"] == {"step": 5, "dir": None}
    assert components["engine"]["server"]["require_admin_token"]


def test_env_worker_pool_config_keeps_paths_as_given_and_adds_only_what_is_set(tmp_path):
    from prime_rl.configs.components.env_worker_pool import env_worker_pool_config

    config = _rl_config_with_env_sources(tmp_path)
    source = config.orchestrator.train.source[0]

    bare = env_worker_pool_config(source, config.orchestrator.log, Path("outputs/run"), 7400)
    stored = env_worker_pool_config(
        source, config.orchestrator.log, Path("outputs/run"), 7400, store_dir=Path("/tmp/store")
    )

    assert bare.output_dir == Path("outputs/run")
    assert bare.port == 7400 and bare.store_dir is None
    assert stored.store_dir == Path("/tmp/store")


def _dynamo_orchestrator(sampling: dict, dynamo: bool = True) -> dict:
    return {
        "model": {"client": {"dynamo": {"enabled": dynamo, "discovery_url": "http://frontend:8001"}}},
        "train": {"source": [{"env": {"taskset": {"id": "reverse-text"}}, "sampling": sampling}]},
        "renderer": {"name": "qwen3"},
    }


@pytest.mark.parametrize(
    ("sampling", "match"),
    [
        ({"top_p": 0.9}, "truncated sampling"),
        ({"top_k": 20}, "truncated sampling"),
        ({"logprobs": 5}, "a logprob head"),
    ],
)
def test_dynamo_rejects_sampling_its_sidecar_cannot_serve(sampling: dict, match: str):
    with pytest.raises(ValidationError, match=f"Dynamo engines cannot serve {match}"):
        OrchestratorConfig.model_validate(_dynamo_orchestrator(sampling))


def test_dynamo_serves_plain_sampling_and_other_engines_serve_truncated_sampling():
    OrchestratorConfig.model_validate(_dynamo_orchestrator({"temperature": 0.7}))
    OrchestratorConfig.model_validate(_dynamo_orchestrator({"top_p": 0.9}, dynamo=False))


def test_dynamo_rejects_score_centering_at_launch():
    with pytest.raises(ValidationError, match="Dynamo engines cannot serve a logprob head"):
        RLConfig.model_validate(
            {
                "trainer": {"loss": {"type": "icepop", "score_centering": True}},
                "orchestrator": _dynamo_orchestrator({}),
            }
        )


RL_MINIMAL = {"trainer": {}, "orchestrator": {"renderer": {"name": "qwen3"}}}


def rl_config(**data) -> RLConfig:
    merged = copy.deepcopy({**RL_MINIMAL, **data})
    merged["orchestrator"] = {**copy.deepcopy(RL_MINIMAL["orchestrator"]), **merged.get("orchestrator", {})}
    return RLConfig.model_validate(merged)


def test_rl_sections_keep_the_values_the_user_wrote():
    """The builders derive what the run implies for each process, so the sections, and the rl.json they dump to,
    keep the user's values and re-parse to the same components."""
    config = rl_config(
        trainer={
            "model": {"lora": {"rank": 8}},
            "enable_router_replay": True,
            "loss": {"type": "icepop", "score_centering": True},
        },
        inference={},
        deployment={"num_train_gpus": 1, "num_infer_gpus": 2},
    )
    assert config.inference is not None
    assert config.inference == InferenceSection.model_validate({"vllm": {"model": config.inference.vllm.model}})
    assert config.orchestrator.policy_samplings[0].logprobs is None
    assert config.orchestrator.model.client.admin_base_url is None

    engine = config.engine_configs()["engine"]
    assert engine.vllm.enable_lora and engine.vllm.enable_return_routed_experts and engine.enable_return_sampling_mask
    assert (engine.vllm.max_lora_rank, engine.vllm.data_parallel_size) == (8, 2)
    orchestrator = config.orchestrator_config()
    assert orchestrator.policy_samplings[0].logprobs and orchestrator.inference is not None

    reloaded = RLConfig.model_validate_json(config.model_dump_json())
    assert dump_components(reloaded) == dump_components(config)


def test_sft_sections_keep_the_values_the_user_wrote():
    config = SFTConfig.model_validate(
        {
            "model": {"lora": {"rank": 8}},
            "eval": SFT_ONLINE_EVAL,
            "inference": {"server": {"port": 8001}},
            "deployment": {"num_train_gpus": 1, "num_infer_gpus": 2},
        }
    )
    assert config.inference is not None and config.eval is not None
    assert not config.inference.vllm.enable_lora and config.eval.client.admin_base_url is None
    engine = config.engine_configs()["engine"]
    assert (engine.vllm.enable_lora, engine.vllm.max_lora_rank, engine.vllm.data_parallel_size) == (True, 8, 2)
    online_eval = config.online_eval_config()
    assert online_eval is not None
    client, _ = wire_inference_client(online_eval.client, None, online_eval.inference, Wiring())
    assert (client.base_url, client.admin_base_url) == ("http://localhost:8001/v1", ["http://localhost:8101/v1"])

    scratch = SFTConfig.model_validate(
        {
            "model": {"init": {"type": "scratch"}},
            "eval": SFT_ONLINE_EVAL,
            "inference": {},
            "deployment": {"num_infer_gpus": 1},
        }
    )
    assert scratch.inference is not None and scratch.inference.vllm.load_format is None
    assert scratch.engine_configs()["engine"].vllm.load_format == "dummy"


PD_INFERENCE: dict[str, Any] = {
    "deployment": {"type": "disaggregated", "num_prefill_replicas": 1, "num_decode_replicas": 1},
    "router": {"type": "vllm-router"},
    "vllm": {"tensor_parallel_size": 1},
}
MULTI_NODE_PD = {"type": "multi_node", "num_train_nodes": 1, "num_infer_nodes": 2, "gpus_per_node": 8}
SCORE_CENTERING = {"loss": {"type": "icepop", "score_centering": True}}


def test_components_share_no_run_level_instance():
    config = rl_config(resume={"step": 3})
    trainer, orchestrator = config.trainer_config(), config.orchestrator_config()
    assert (trainer.resume, trainer.rollout_transport) == (config.resume, config.rollout_transport)
    for field in ("monitors", "resume", "rollout_transport"):
        assert getattr(trainer, field) is not getattr(config, field)
        assert getattr(trainer, field) is not getattr(orchestrator, field)


def test_a_component_error_names_the_component():
    with pytest.raises(
        ValidationError,
        match=r"The TrainerConfig that this config builds is invalid: config: rollout_transport.retain needs ckpt.interval",
    ):
        rl_config(rollout_transport={"retain": True})


def test_rl_checks_settings_that_must_agree_on_the_built_configs():
    """A setting that reaches an engine through a P/D role override is checked like one set on [inference]."""
    with pytest.raises(ValidationError, match="Score centering requires stochastic sampling"):
        rl_config(trainer=SCORE_CENTERING, orchestrator={"train": {"sampling": {"temperature": 0.0}}})

    draft = {"speculative_config": {"method": "eagle3", "model": "drafts/eagle3"}}
    with pytest.raises(ValidationError, match="With speculative decoding, sampler logprobs"):
        rl_config(trainer=SCORE_CENTERING, inference={"vllm": draft})
    pd = copy.deepcopy(PD_INFERENCE)
    pd["deployment"]["decode_vllm_overrides"] = draft
    with pytest.raises(ValidationError, match="With speculative decoding, sampler logprobs"):
        rl_config(trainer=SCORE_CENTERING, inference=pd, deployment=MULTI_NODE_PD, slurm={})

    with pytest.raises(ValidationError, match="llm-d router backend does not support routed-expert return"):
        rl_config(
            trainer={"enable_router_replay": True},
            inference={
                "router": {"type": "llm-d"},
                "deployment": {"type": "multi_node", "num_nodes": 2},
                "vllm": {"tensor_parallel_size": 2},
            },
            deployment=MULTI_NODE_TP2,
            slurm={},
        )


def test_rl_keeps_a_larger_max_lora_rank_and_rejects_a_smaller_one():
    lora = {"model": {"lora": {"rank": 16}}}

    def max_lora_rank(inference):
        return rl_config(trainer=lora, inference=inference).engine_configs()["engine"].vllm.max_lora_rank

    assert max_lora_rank({}) == 16
    assert max_lora_rank({"vllm": {"max_lora_rank": 64}}) == 64
    with pytest.raises(ValidationError, match="below the trainer's LoRA rank"):
        rl_config(trainer=lora, inference={"vllm": {"max_lora_rank": 8}})


def test_rl_fills_inference_gpus_with_data_parallelism_unless_the_size_is_explicit():
    deployment = {"num_train_gpus": 1, "num_infer_gpus": 2}
    assert rl_config(deployment=deployment, inference={}).engine_configs()["engine"].vllm.data_parallel_size == 2
    with pytest.raises(ValidationError, match=r"data_parallel_size \(1\) does not fill the engine's GPUs"):
        rl_config(deployment=deployment, inference={"vllm": {"data_parallel_size": 1}})


MULTI_NODE_TP2 = {"type": "multi_node", "num_train_nodes": 1, "num_infer_nodes": 2, "gpus_per_node": 8}


@pytest.mark.parametrize(
    ("deployment", "inference", "layout", "extra"),
    [
        # One engine fills a node's inference GPUs.
        ({"num_train_gpus": 2, "num_infer_gpus": 6}, {"vllm": {"tensor_parallel_size": 2}}, (3, None, 3), {}),
        # Each inference node runs an engine of its own.
        (MULTI_NODE_TP2, {"vllm": {"tensor_parallel_size": 2}}, (4, 4, 4), {}),
        # An expert-parallel engine spans the replica's inference nodes.
        (
            MULTI_NODE_TP2,
            {
                "deployment": {"type": "multi_node", "num_nodes": 2},
                "vllm": {"tensor_parallel_size": 2, "enable_expert_parallel": True},
            },
            (8, 4, 4),
            {},
        ),
        # LoRA runs one API server, also when the trainer turns it on.
        ({"num_train_gpus": 1, "num_infer_gpus": 4}, {"vllm": {"enable_lora": True}}, (4, None, 1), {}),
        ({"num_train_gpus": 1, "num_infer_gpus": 4}, {}, (4, None, 1), {"trainer": {"model": {"lora": {"rank": 8}}}}),
        # An explicit API server count stays.
        (
            {"num_train_gpus": 1, "num_infer_gpus": 4},
            {"vllm": {"api_server_count": 2}},
            (4, None, 2),
            {"weight_broadcast": {"type": "filesystem"}},
        ),
    ],
)
def test_rl_engine_layout(deployment, inference, layout, extra):
    slurm = {"slurm": {}} if deployment.get("type") == "multi_node" else {}
    config = rl_config(deployment=deployment, inference=inference, **extra, **slurm)
    resolved_inf = config.resolved_inference()
    assert resolved_inf is not None
    for vllm in (resolved_inf.vllm, config.engine_configs()["engine"].vllm):
        assert (vllm.data_parallel_size, vllm.data_parallel_size_local, vllm.api_server_count) == layout


@pytest.mark.parametrize("broadcast", ["nccl", "modelexpress"])
def test_in_memory_weight_transfer_needs_an_api_server_per_rank(broadcast):
    deployment = {"num_train_gpus": 1, "num_infer_gpus": 4}
    with pytest.raises(ValidationError, match=r"api_server_count \(2\) is below the engine's 4 local data parallel"):
        rl_config(
            deployment=deployment, weight_broadcast={"type": broadcast}, inference={"vllm": {"api_server_count": 2}}
        )


def test_engine_layout_rejects_a_local_size_that_does_not_fill_the_node():
    with pytest.raises(ValidationError, match=r"data_parallel_size_local \(2\) does not fill"):
        rl_config(
            deployment=MULTI_NODE_TP2,
            slurm={},
            inference={
                "vllm": {"tensor_parallel_size": 2, "enable_expert_parallel": True, "data_parallel_size_local": 2}
            },
        )


def test_engine_layout_rejects_gpus_that_tensor_parallelism_does_not_divide():
    with pytest.raises(ValidationError, match=r"3 GPUs per node must be divisible"):
        rl_config(
            deployment={"num_train_gpus": 1, "num_infer_gpus": 3}, inference={"vllm": {"tensor_parallel_size": 2}}
        )


TYPED_VLLM_ARGS = {
    "tokenizer": "Qwen/Qwen3-0.6B",
    "load_format": "dummy",
    "speculative_config": {"method": "eagle3", "model": "draft"},
    "quantization_config": {"moe": "nvfp4_per_token"},
    "moe_backend": "flashinfer_trtllm",
    "pipeline_parallel_size": 2,
    "headless": True,
    "data_parallel_rank": 4,
    "data_parallel_address": "10.0.0.1",
}


def test_the_vllm_args_prime_rl_reads_are_typed():
    engine = EngineConfig(vllm={key.replace("_", "-"): value for key, value in TYPED_VLLM_ARGS.items()})
    assert not engine.vllm.model_extra
    namespace = vars(engine.to_namespace())
    assert {key: namespace[key] for key in TYPED_VLLM_ARGS} == TYPED_VLLM_ARGS
    unset = vars(EngineConfig().to_namespace())
    assert not {key for key in TYPED_VLLM_ARGS if unset.get(key) is None} & unset.keys()
    with pytest.raises(ValidationError):
        EngineConfig(vllm={"pipeline_parallel_size": 0})


def test_a_standalone_engine_runs_the_sizes_of_its_config():
    vllm = EngineConfig().vllm
    assert (vllm.data_parallel_size, vllm.data_parallel_size_local, vllm.api_server_count) == (1, None, 1)
    assert InferenceConfig().engine_config().vllm.data_parallel_size == 1
    vllm = InferenceConfig(vllm={"data_parallel_size": 2, "data_parallel_size_local": 1}).engine_config().vllm
    assert (vllm.data_parallel_size, vllm.data_parallel_size_local, vllm.api_server_count) == (2, 1, 1)


SFT_INFERENCE_RUN = {"eval": SFT_ONLINE_EVAL, "deployment": {"num_train_gpus": 1, "num_infer_gpus": 1}}


@pytest.mark.parametrize(
    ("entrypoint", "data"),
    [
        (RLConfig, {**RL_MINIMAL, "orchestrator": {**RL_MINIMAL["orchestrator"], "env_worker_pool_replicas": 2}}),
        (RLConfig, {**RL_MINIMAL, "trainer": {"output_dir": "x"}}),
        (RLConfig, {**RL_MINIMAL, "trainer": {"weight_broadcast": {"type": "nccl"}}}),
        (RLConfig, {**RL_MINIMAL, "orchestrator": {**RL_MINIMAL["orchestrator"], "output_dir": "x"}}),
        (RLConfig, {**RL_MINIMAL, "orchestrator": {**RL_MINIMAL["orchestrator"], "weight_broadcast": {}}}),
        (RLConfig, {**RL_MINIMAL, "inference": {"weight_broadcast": {"type": "nccl"}}}),
        (RLConfig, {**RL_MINIMAL, "inference": {"slurm": {}}}),
        (RLConfig, {**RL_MINIMAL, "inference": {"dry_run": True}}),
        (RLConfig, {**RL_MINIMAL, "inference": {"pd_kv_transfer": {}}}),
        (SFTConfig, {**SFT_INFERENCE_RUN, "inference": {"weight_broadcast": {"type": "nccl"}}}),
        (SFTConfig, {**SFT_INFERENCE_RUN, "inference": {"slurm": {}}}),
        (SFTConfig, {**SFT_INFERENCE_RUN, "inference": {"dry_run": True}}),
    ],
)
def test_entrypoints_reject_component_fields_their_launcher_fills(entrypoint, data):
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        entrypoint.model_validate(data)


RL_RUN_FIELDS = {"max_steps", "resume", "rollout_transport"}


@pytest.mark.parametrize(
    ("config_cls", "section_cls", "added"),
    [
        (
            EngineConfig,
            EngineSection,
            {"weight_broadcast", "pd_kv_transfer", "pd_sidecar", "server_per_rank"},
        ),
        (InferenceConfig, InferenceSection, {"weight_broadcast", "slurm", "output_dir", "dry_run"}),
        (InferenceSection, ServingSection, {"deployment"}),
        (
            OrchestratorConfig,
            OrchestratorSection,
            {
                "inference",
                "env_worker_pool_ports",
                "env_worker_pool_owner",
                "output_dir",
                "run_name",
                "weight_broadcast",
                *RL_RUN_FIELDS,
            },
        ),
        (TrainerConfig, TrainerSection, {"output_dir", "weight_broadcast", "monitors", *RL_RUN_FIELDS}),
        (SFTTrainerConfig, SFTTrainerSection, set()),
        (PretrainTrainerConfig, PretrainTrainerSection, set()),
        (
            SFTConfig,
            SFTTrainerSection,
            {"inference", "deployment", "slurm", "dashboard", "dry_run", "clean", "mode", "env_worker_pool_port"},
        ),
    ],
)
def test_component_configs_extend_their_public_sections(config_cls, section_cls, added):
    """A component config inherits every field of its section, so the two cannot drift apart."""
    assert issubclass(config_cls, section_cls)
    assert config_cls.model_fields.keys() - section_cls.model_fields.keys() == added


def _nested_models(annotation) -> set[type]:
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return {annotation}
    return {model for arg in get_args(annotation) for model in _nested_models(arg)}


@pytest.mark.parametrize("entrypoint", [RLConfig, SFTConfig, PretrainConfig, EvalConfig, InferenceConfig])
def test_entrypoints_nest_no_component_configs(entrypoint):
    """An entrypoint nests sections; a launcher builds the component configs from them."""
    seen, todo = set(), [entrypoint]
    while todo:
        model = todo.pop()
        for name, field in model.model_fields.items():
            for nested in _nested_models(field.annotation) - seen:
                assert not issubclass(nested, ComponentConfig), f"{model.__name__}.{name} is a {nested.__name__}"
                seen.add(nested)
                todo.append(nested)


def test_rl_nccl_rendezvous_takes_its_host_from_the_wiring():
    config = rl_config(
        deployment={"type": "multi_node", "num_train_nodes": 1, "num_infer_nodes": 2},
        inference={},
        slurm={},
        weight_broadcast={"type": "nccl"},
    )
    assert "host" not in dump_resolved_config(config.trainer_config().weight_broadcast)
    assert "host" not in dump_resolved_config(config.orchestrator_config().weight_broadcast)
    trainer_wb = config.trainer_config().weight_broadcast
    assert isinstance(trainer_wb, NCCLWeightBroadcastConfig) and trainer_wb.inference_world_size == 16


def test_sft_inference_takes_its_deployment_from_the_run():
    """The sft launcher starts inference on the run's inference nodes, behind either router backend."""
    inference = {"router": {"type": "llm-d"}}
    multi_node = {"type": "multi_node", "num_train_nodes": 1, "num_infer_nodes": 2}
    config = SFTConfig.model_validate(
        {**SFT_INFERENCE_RUN, "inference": inference, "slurm": {}, "deployment": multi_node}
    )
    assert (config.placement()["engine"].replicas, config.placement()["engine"].nodes) == (2, 1)
    router = config.components()["router"]
    assert isinstance(router, RouterConfig)
    assert router.router.type == "llm-d"
    assert [engine.servers_per_node for engine in router.engines] == [8]
    local = SFTConfig.model_validate({**SFT_INFERENCE_RUN, "inference": inference})
    local_router = local.components()["router"]
    assert isinstance(local_router, RouterConfig)
    assert [engine.servers_per_node for engine in local_router.engines] == [1]


EP = {"vllm": {"enable_expert_parallel": True}}


def replica_inference(nodes: int, **inference) -> dict:
    deployment = {"type": "multi_node", "num_nodes": nodes} if nodes > 1 else {"type": "single_node"}
    return {**inference, "deployment": deployment}


def four_infer_nodes(entrypoint: str, inference: dict):
    deployment = {"type": "multi_node", "num_train_nodes": 1, "num_infer_nodes": 4}
    if entrypoint == "rl":
        sources = {"train": {"source": [{"env": {"taskset": {"id": "reverse-text"}}}]}}
        return rl_config(orchestrator=sources, deployment=deployment, inference=inference, slurm={})
    return SFTConfig.model_validate(
        {**SFT_INFERENCE_RUN, "inference": inference, "slurm": {}, "deployment": deployment, "max_steps": 10}
    )


@pytest.mark.parametrize("entrypoint", ["rl", "sft"])
@pytest.mark.parametrize("nodes", [1, 2])
def test_an_expert_parallel_engine_spans_the_nodes_of_its_replica(entrypoint, nodes):
    """deployment.num_infer_nodes is the total and inference.deployment.num_nodes one replica, in rl as in sft.
    The engine of a replica fills every GPU of the replica's nodes, and the launch places a copy per replica."""
    config = four_infer_nodes(entrypoint, replica_inference(nodes, **EP))
    vllm = config.components()["engine"].vllm
    assert (vllm.data_parallel_size, vllm.data_parallel_size_local) == (nodes * 8, 8)
    placement = config.placement()["engine"]
    assert (placement.replicas, placement.nodes) == (4 // nodes, nodes)


@pytest.mark.parametrize(("nodes", "replicas"), [(2, 1), (1, 2), (2, 2)])
def test_inference_spans_an_expert_parallel_engine_over_the_nodes_of_its_replica(nodes, replicas):
    """The inference entrypoint runs deployment.num_replicas replicas of deployment.num_nodes nodes. Only an
    expert-parallel engine spans the nodes of its replica; otherwise each node runs an engine of its own."""
    deployment = {"type": "multi_node", "num_nodes": nodes, "num_replicas": replicas}
    for inference, size in ((EP, nodes * 8), ({}, 8)):
        config = InferenceConfig.model_validate({**inference, "deployment": deployment, "slurm": {}})
        engine = config.components()["engine"]
        assert isinstance(engine, EngineConfig)
        vllm = engine.vllm
        assert (vllm.data_parallel_size, vllm.data_parallel_size_local) == (size, 8)
        assert (config.placement()["engine"].replicas, config.placement()["engine"].nodes) == (replicas, nodes)


@pytest.mark.parametrize("entrypoint", ["rl", "sft"])
def test_runs_take_their_inference_replicas_from_the_inference_nodes(entrypoint):
    inference = {**EP, "deployment": {"type": "multi_node", "num_nodes": 1, "num_replicas": 2}}
    with pytest.raises(ValidationError, match="num_replicas is for the inference entrypoint only"):
        four_infer_nodes(entrypoint, inference)
    with pytest.raises(ValidationError, match="num_replicas is for the inference entrypoint only"):
        if entrypoint == "rl":
            rl_config(inference=inference)
        else:
            SFTConfig.model_validate({**SFT_INFERENCE_RUN, "inference": inference})


@pytest.mark.parametrize("entrypoint", ["rl", "sft"])
@pytest.mark.parametrize("nodes", [1, 2])
def test_env_worker_pools_run_a_replica_on_each_inference_node(entrypoint, nodes):
    """rl and sft place their engines and env worker pools the same way: one pool replica on each node of the
    engines of every inference replica."""
    config = four_infer_nodes(entrypoint, replica_inference(nodes, **EP))
    pools = [where for key, where in config.placement().items() if key.startswith("envs/")]
    assert pools and all((where.replicas, where.colocate) == (4, ["engine"]) for where in pools)


def test_sft_online_eval_replicas_must_fit_the_inference_nodes():
    with pytest.raises(ValidationError, match=r"num_infer_nodes \(4\) must be divisible"):
        four_infer_nodes("sft", replica_inference(3, **EP))
    with pytest.raises(ValidationError, match="do not support a disaggregated inference.deployment"):
        four_infer_nodes("sft", {"deployment": {"type": "disaggregated"}})


@pytest.mark.parametrize("entrypoint", ["rl", "sft"])
def test_a_single_node_run_rejects_an_inference_replica_of_several_nodes(entrypoint):
    with pytest.raises(ValidationError, match="num_nodes > 1 needs deployment.type = 'multi_node'"):
        if entrypoint == "rl":
            rl_config(inference=replica_inference(2))
        else:
            SFTConfig.model_validate({**SFT_INFERENCE_RUN, "inference": replica_inference(2)})


def test_rl_validates_the_component_configs_it_builds():
    with pytest.raises(ValidationError, match="retain needs ckpt.interval"):
        rl_config(rollout_transport={"retain": True})


def test_rl_places_an_env_worker_pool_replica_per_inference_node():
    sources = {"train": {"source": [{"env": {"taskset": {"id": "reverse-text"}}}]}}
    local = rl_config(orchestrator=sources, inference={})
    assert {where.replicas for key, where in local.placement().items() if key.startswith("envs/")} == {1}
    config = rl_config(
        orchestrator=sources,
        deployment={"type": "multi_node", "num_train_nodes": 1, "num_infer_nodes": 2},
        inference={},
        slurm={},
    )
    pools = {key: where for key, where in config.placement().items() if key.startswith("envs/")}
    assert pools and {where.replicas for where in pools.values()} == {2}

    from prime_rl.configs.base import dump_components

    components = dump_components(config)
    assert components["orchestrator"]["env_worker_pool_ports"] == {key: components[key]["port"] for key in pools}
    assert config.weight_broadcast is not None
    assert components["engine"]["weight_broadcast"]["type"] == config.weight_broadcast.type


@pytest.mark.parametrize("transport", ["filesystem", "nccl"])
def test_launchers_give_inference_the_shared_weight_transport(transport):
    rl = rl_config(weight_broadcast={"type": transport}, inference={})
    assert rl.engine_configs()["engine"].weight_broadcast.type == transport
    sft = SFTConfig.model_validate({**SFT_INFERENCE_RUN, "weight_broadcast": {"type": transport}, "inference": {}})
    assert sft.engine_configs()["engine"].weight_broadcast.type == transport


def test_backend_port_follows_the_server_port_unless_set():
    assert InferenceConfig(server={"port": 9000}).backend_port == 9100
    assert InferenceConfig(server={"port": 9000}, backend_port=9500).backend_port == 9500


@pytest.mark.parametrize("field", ["model", "max_steps", "output_dir", "broadcasts_dir", "log", "monitors"])
def test_sft_eval_block_has_no_fields_the_launcher_fills(field):
    with pytest.raises(ValidationError, match=field):
        SFTConfig.model_validate(
            {
                "eval": {**SFT_ONLINE_EVAL, field: SFTOnlineEvalConfig.model_fields[field].default},
                "inference": {},
                "deployment": {"num_train_gpus": 1, "num_infer_gpus": 1},
            }
        )


@pytest.mark.parametrize(
    "config_cls, field, accepted",
    [
        (OrchestratorConfig, "interval", True),
        (EvalConfig, "interval", True),
        (SFTConfig, "log_data", True),
        (TrainerConfig, "interval", False),
        (TrainerConfig, "log_data", False),
        (SFTConfig, "interval", False),
        (EngineConfig, "interval", False),
        (EnvWorkerPoolConfig, "log_data", False),
    ],
)
def test_log_blocks_hold_only_the_fields_their_process_reads(config_cls, field, accepted):
    assert (field in config_cls.model_fields["log"].annotation.model_fields) is accepted


def test_rl_rejects_offline_wandb():
    with pytest.raises(ValidationError, match="offline"):
        rl_config(monitors={"wandb": {"offline": True}})


MULTI_NODE_RL = {"type": "multi_node", "num_train_nodes": 1, "num_infer_nodes": 2, "gpus_per_node": 8}
PD_INFERENCE = {"deployment": {"type": "disaggregated", "num_prefill_replicas": 1, "num_decode_replicas": 1}}


RL_EVAL = {"eval": {"source": [{"name": "reverse-text", "env": {"taskset": {"id": "reverse-text"}}}]}}
PRETRAIN_DATA = {"data": {"source": [{"name": "a", "path": "a"}]}}
MODELEXPRESS = {"type": "modelexpress", "port": 9000}
ENTRYPOINTS = {
    "rl": lambda: rl_config(),
    "rl-inference-eval": lambda: rl_config(inference={}, orchestrator=RL_EVAL),
    "rl-control": lambda: rl_config(inference={}, trainer={"control": {}}, orchestrator={"control": {}}),
    "rl-multi-node": lambda: rl_config(deployment=MULTI_NODE_RL, inference={}, slurm={}),
    "rl-multi-node-pd": lambda: rl_config(deployment=MULTI_NODE_RL, inference=PD_INFERENCE, slurm={}),
    "rl-modelexpress": lambda: rl_config(inference={}, weight_broadcast=MODELEXPRESS),
    "rl-multi-node-modelexpress": lambda: rl_config(
        deployment=MULTI_NODE_RL, inference={}, slurm={}, weight_broadcast=MODELEXPRESS
    ),
    "sft": lambda: SFTConfig(),
    "sft-online-eval": lambda: SFTConfig.model_validate({**SFT_INFERENCE_RUN, "inference": {}}),
    "sft-online-eval-modelexpress": lambda: SFTConfig.model_validate(
        {**SFT_INFERENCE_RUN, "inference": {}, "weight_broadcast": MODELEXPRESS}
    ),
    "pretrain": lambda: PretrainConfig.model_validate(PRETRAIN_DATA),
    "inference": lambda: InferenceConfig(),
    "inference-pd": lambda: InferenceConfig(deployment=PD_INFERENCE["deployment"], slurm={}),
    "eval": lambda: EvalConfig.model_validate(SFT_ONLINE_EVAL),
}


PD_BIDIRECTIONAL = {
    "deployment": {
        "type": "disaggregated",
        "num_prefill_replicas": 1,
        "num_decode_replicas": 1,
        "bidirectional_kv_transfer": {},
    }
}


@pytest.mark.parametrize("policy", [None, "fail"])
def test_bidirectional_prefill_recomputes_unless_a_policy_is_set(policy):
    inference = {**PD_BIDIRECTIONAL, "kv_load_failure_policy": policy}
    config = rl_config(deployment=MULTI_NODE_RL, inference=inference, slurm={})
    assert config.engine_configs()["engine-prefill"].kv_load_failure_policy == (policy or "recompute")
    assert config.engine_configs()["engine-decode"].kv_load_failure_policy == policy


ROUND_TRIPS = {
    **ENTRYPOINTS,
    "rl-pd-bidirectional": lambda: rl_config(deployment=MULTI_NODE_RL, inference=PD_BIDIRECTIONAL, slurm={}),
    "rl-llep": lambda: rl_config(trainer={"model": {"moe": {"dispatch": {"type": "mega_moe", "llep": {}}}}}),
    "rl-lora": lambda: rl_config(inference={}, trainer={"model": {"lora": {"rank": 8}}}),
    "rl-kv-offload": lambda: rl_config(inference={"kv_cache_offload": {"type": "native", "cpu": {"num_bytes": 1000}}}),
    "rl-inference-port": lambda: rl_config(inference={"server": {"port": 8001}}),
    "sft-online-eval-port": lambda: SFTConfig.model_validate(
        {**SFT_INFERENCE_RUN, "inference": {"server": {"port": 8001}}}
    ),
}


@pytest.mark.parametrize("name", ROUND_TRIPS)
def test_resolved_configs_parse_to_the_same_components(name):
    """A resolved config (``configs/<entrypoint>.json``, or a pod's CLI flags) counts every field as set. Parsing
    it again must give the components of the first parse, so no default may depend on whether a field was set."""
    config = ROUND_TRIPS[name]()
    again = type(config).model_validate(json.loads(json.dumps(dump_resolved_config(config))))
    assert dump_components(again) == dump_components(config)


@pytest.mark.parametrize("build", ENTRYPOINTS.values(), ids=ENTRYPOINTS.keys())
def test_entrypoints_place_every_component_they_launch(build):
    config = build()
    assert config.components().keys() == config.placement().keys()


@pytest.mark.parametrize("build", ENTRYPOINTS.values(), ids=ENTRYPOINTS.keys())
def test_component_dumps_parse_back_into_their_configs(build):
    """A component process reads its JSON with ``extra="forbid"``, so each dump must validate as its own class."""
    from prime_rl.configs.base import dump_components

    config = build()
    components = config.components()
    for name, data in dump_components(config).items():
        cls = type(components[name])
        assert issubclass(cls, ComponentConfig), name
        assert cls.model_validate(json.loads(json.dumps(data))) == components[name], name


@pytest.mark.parametrize("transport", ["nccl", "modelexpress"])
def test_sft_in_memory_weight_broadcast_requires_inference(transport):
    with pytest.raises(ValidationError, match="requires launcher-managed inference"):
        SFTConfig.model_validate({"weight_broadcast": {"type": transport}})


def test_every_engine_runs_behind_a_router_on_the_backend_port():
    config = InferenceConfig(server={"port": 9000})
    assert config.engine_config().server.port == 9100
    router = config.components()["router"]
    assert isinstance(router, RouterConfig)
    assert router.port == 9000
    assert [engine.urls(["localhost"]) for engine in router.engines] == [["http://localhost:9100"]]
    with pytest.raises(ValidationError, match="router"):
        InferenceConfig.model_validate({"router": None})


def test_modelexpress_server_reads_its_own_config_not_the_trainers(tmp_path):
    """The server is a component: its builder gives it the broadcast's port, and the trainer's JSON is not its
    config. A SLURM job that uses an external server starts none."""
    from prime_rl.configs.base import dump_components
    from prime_rl.configs.components.modelexpress_server import ModelExpressServerConfig

    config = ENTRYPOINTS["rl-modelexpress"]()
    dumps = dump_components(config)
    parsed = cli(ModelExpressServerConfig, args=["@", write_json(tmp_path / "mx.json", dumps["modelexpress-server"])])
    assert parsed.port == 9000
    with pytest.raises(ConfigFileError, match="--optim\\n  Extra inputs are not permitted"):
        cli(ModelExpressServerConfig, args=["@", write_json(tmp_path / "trainer.json", dumps["trainer"])])

    external = rl_config(
        deployment=MULTI_NODE_RL, inference={}, slurm={"launch_modelexpress": False}, weight_broadcast=MODELEXPRESS
    )
    assert "modelexpress-server" not in external.components()


def write_json(path, data) -> str:
    path.write_text(json.dumps(data))
    return path.as_posix()


@pytest.mark.parametrize(
    ("dispatch", "reserved"),
    [({}, 16), ({"llep": {}}, 32), ({"llep": {}, "num_reserved_sms": 8}, 8)],
)
def test_mega_moe_reserves_more_sms_for_llep_unless_set(dispatch, reserved):
    config = rl_config(trainer={"model": {"moe": {"dispatch": {"type": "mega_moe", **dispatch}}}})
    assert isinstance(config.trainer.model.moe.dispatch, MegaMoeMoEDispatchConfig)
    assert config.trainer.model.moe.dispatch.num_reserved_sms == reserved


ENGINE_BUILDS = {
    **ROUND_TRIPS,
    "rl-pd-prefill-overrides": lambda: rl_config(
        deployment=MULTI_NODE_RL,
        slurm={},
        inference={
            "deployment": {
                **PD_INFERENCE["deployment"],
                "prefill_vllm_overrides": {"enable_lora": True, "max-lora-rank": 24},
            }
        },
    ),
}


@pytest.mark.parametrize("name", ENGINE_BUILDS)
def test_engines_and_routers_are_built_whole(name):
    """The builders validate each engine and router once with every value: reloading its JSON changes nothing,
    so no value bypassed a validator."""
    config = ENGINE_BUILDS[name]()
    for key, component in config.components().items():
        if isinstance(component, EngineConfig | RouterConfig):
            dumped = dump_resolved_config(component)
            assert dump_resolved_config(type(component).model_validate(dumped)) == dumped, key


def test_a_pd_role_draft_without_its_own_weights_fails_under_a_dummy_target():
    deployment = {**PD_INFERENCE["deployment"], "prefill_vllm_overrides": {"speculative-config": {"method": "mtp"}}}
    with pytest.raises(ValidationError, match="reads its draft weights from model.name"):
        rl_config(
            model={"init": {"type": "scratch"}},
            deployment=MULTI_NODE_RL,
            slurm={},
            inference={"deployment": deployment},
        )


def test_pd_role_overrides_pass_the_vllm_validators():
    config = ENGINE_BUILDS["rl-pd-prefill-overrides"]()
    assert isinstance(config, RLConfig)
    prefill = config.engine_configs()["engine-prefill"]
    assert prefill.vllm.max_lora_rank == 32
    assert prefill.vllm.api_server_count == 1


def test_a_run_takes_its_env_worker_pool_ports_from_its_base_port():
    sources = [{"name": name, "env": {"taskset": {"id": "reverse-text"}}} for name in ("a", "b")]
    eval_config = EvalConfig.model_validate({"source": sources, "env_worker_pool_port": 7500})
    assert eval_config.env_worker_pool_ports == {"envs/eval/a": 7500, "envs/eval/b": 7501}
    rl = rl_config(env_worker_pool_port=7600, orchestrator={"train": {"source": sources}})
    assert rl.orchestrator_config().env_worker_pool_ports == {"envs/train/a": 7600, "envs/train/b": 7601}


@pytest.mark.parametrize("var", ["MOONCAKE_MASTER_HOST", "MOONCAKE_CONFIG_PATH"])
def test_a_run_on_an_external_mooncake_store_starts_no_master(monkeypatch, var):
    # A master of the run's own could not take the ports of the store, and would fail the run.
    mooncake = {"type": "mooncake", "cpu": {"num_bytes": 1000}}
    monkeypatch.delenv("MOONCAKE_MASTER_HOST", raising=False)
    monkeypatch.delenv("MOONCAKE_CONFIG_PATH", raising=False)
    assert "mooncake" in InferenceConfig(slurm={}, kv_cache_offload=mooncake).components()
    monkeypatch.setenv(var, "store")
    assert "mooncake" not in InferenceConfig(slurm={}, kv_cache_offload=mooncake).components()
    assert "mooncake" not in rl_config(inference={"kv_cache_offload": mooncake}).components()


@pytest.mark.parametrize("name", ["PRL_HOSTS", "PRL_NODE_RANK", "PRL_ADMIN_TOKEN", "PRL_ATTEMPT_CONFIG_DIR"])
def test_env_vars_cannot_replace_what_the_launcher_gives_a_process(name):
    with pytest.raises(ValidationError, match="cannot set launcher-managed vars"):
        SFTConfig.model_validate({"env_vars": {name: "x"}})


@pytest.mark.parametrize("vllm", [{"enable_expert_parallel": True}, {"tensor_parallel_size": 8}])
def test_num_infer_nodes_total_scales_single_node_replicas(vllm):
    from prime_rl.configs.base import Placement

    cfg = rl_config(deployment={**MULTI_NODE_RL, "num_infer_nodes": 12}, inference={"vllm": vllm}, slurm={})
    assert isinstance(cfg.deployment, RLMultiNodeDeploymentConfig)
    assert (cfg.deployment.total_infer_nodes, cfg.infer_nodes_per_replica, cfg.num_infer_replicas) == (12, 1, 12)
    assert cfg.placement()["engine"] == Placement(replicas=12, nodes=1, gpus_per_node=8)


def test_num_infer_nodes_total_disaggregated_and_zero():
    from prime_rl.configs.base import Placement

    pd3 = {"deployment": {"type": "disaggregated", "num_prefill_replicas": 1, "num_decode_replicas": 2}}
    cfg = rl_config(deployment={**MULTI_NODE_RL, "num_infer_nodes": 6}, inference=pd3, slurm={})
    assert (cfg.infer_nodes_per_replica, cfg.num_infer_replicas) == (3, 2)
    assert cfg.placement()["engine-prefill"] == Placement(replicas=2, nodes=1, gpus_per_node=8)
    assert cfg.placement()["engine-decode"] == Placement(replicas=4, nodes=1, gpus_per_node=8)
    from prime_rl.orchestrator.clients import wire_inference_client
    from prime_rl.utils.wiring import Wiring

    orchestrator = cfg.orchestrator_config()
    _, roles = wire_inference_client(
        orchestrator.model.client,
        orchestrator.inference_metrics_roles,
        orchestrator.inference,
        Wiring.local(cfg.placement()),
    )
    assert roles is not None and (len(roles), roles.count("prefill"), roles.count("decode")) == (48, 16, 32)

    with pytest.raises(ValidationError, match="divisible"):
        rl_config(deployment={**MULTI_NODE_RL, "num_infer_nodes": 5}, inference=pd3, slurm={})
    with pytest.raises(ValidationError, match="divisible"):
        mn2 = {"deployment": {"type": "multi_node", "num_nodes": 2}}
        rl_config(deployment={**MULTI_NODE_RL, "num_infer_nodes": 3}, inference=mn2, slurm={})

    z = rl_config(deployment={**MULTI_NODE_RL, "num_infer_nodes": 0}, trainer={"data": {"fake": {}}}, slurm={})
    assert isinstance(z.deployment, RLMultiNodeDeploymentConfig)
    assert (z.deployment.total_infer_nodes, z.infer_nodes_per_replica, z.num_infer_replicas) == (0, 0, 0)
    assert not z.launches_orchestrator and list(z.placement()) == ["trainer"]


def launch_of(config):
    from prime_rl.configs.base import LAUNCH_FILE, Launch, dump_launch

    return Launch.model_validate_json(dump_launch(config)[LAUNCH_FILE])


# ``eval`` runs its components itself: it writes no launch files.
LAUNCHED = {name: build for name, build in ENTRYPOINTS.items() if name != "eval"}


@pytest.mark.parametrize("build", LAUNCHED.values(), ids=LAUNCHED.keys())
def test_components_on_one_node_list_no_port_twice(build):
    """A launcher opens each listed port on the nodes of its component, so two components that share a node must
    not list the same port."""
    from prime_rl.entrypoints.node_agent import node_map

    config = build()
    launch = launch_of(config)
    own = [where for where in launch.components.values() if not where.colocate]
    deployment = getattr(config, "deployment", None)
    single_node = deployment is None or deployment.type == "single_node"
    num_nodes = 1 if single_node else sum(where.replicas * where.nodes for where in own)
    by_node: dict[int, dict[int, str]] = {}
    for key, nodes in node_map(launch.components, num_nodes).items():
        component = launch.components[key]
        assert len({port.name for port in component.ports}) == len(component.ports)
        for index, node in enumerate(nodes):
            for port in component.ports:
                if port.nodes == "first" and index % component.nodes != 0:
                    continue
                for number in range(port.port, port.port + port.count):
                    other = by_node.setdefault(node, {}).setdefault(number, f"{key}/{port.name}")
                    assert other == f"{key}/{port.name}", f"{key} and {other} both list port {number} on node {node}"


def test_launch_lists_the_ports_that_peers_reach():
    config = rl_config(
        deployment={**MULTI_NODE_RL, "num_train_nodes": 2},
        inference=PD_INFERENCE,
        trainer={"control": {}},
        orchestrator={"train": {"source": [{"env": {"taskset": {"id": "reverse-text"}}}]}},
        weight_broadcast={"type": "nccl"},
        slurm={},
    )
    launch = launch_of(config)
    components = config.components()
    ports = {key: {port.name: port for port in where.ports} for key, where in launch.components.items()}

    router_comp = components["router"]
    assert isinstance(router_comp, RouterConfig)
    for engine in router_comp.engines:
        http = ports[engine.component]["http"]
        assert (http.port, http.count, http.metrics) == (engine.port, engine.servers_per_node, True)
        assert ports[engine.component]["nixl-side-channel"].count == engine.servers_per_node
    trainer = components["trainer"]
    assert isinstance(trainer, TrainerConfig)
    assert ports["orchestrator"]["rollouts"].port == trainer.rollout_transport.port
    assert isinstance(trainer.weight_broadcast, NCCLWeightBroadcastConfig)
    assert ports["trainer"]["weight-broadcast"].port == trainer.weight_broadcast.port
    assert trainer.control is not None and ports["trainer"]["control"].port == trainer.control.port
    assert ports["trainer"]["rendezvous"].nodes == "first"
    pools = {key: ports[key]["broker"].port for key in components if key.startswith("envs/")}
    orch_comp = components["orchestrator"]
    assert isinstance(orch_comp, OrchestratorConfig)
    assert pools and pools == orch_comp.env_worker_pool_ports


ATTEMPT_VARS = ("PRL_ATTEMPT_CONFIG_DIR", "PRL_ATTEMPT_LOG_DIR", "PRL_ATTEMPT_FILE", "PRL_LOG_FILE")


@pytest.mark.parametrize("build", LAUNCHED.values(), ids=LAUNCHED.keys())
def test_components_start_from_a_read_only_config_dir(build, tmp_path, monkeypatch):
    """A Kubernetes operator mounts the launch files read-only, outside any run dir, and runs no init step. Each
    component then parses its config and starts without an attempt, and writes nothing next to its config or to
    its working dir."""
    from prime_rl.configs.base import dump_launch
    from prime_rl.utils.startup import start_component

    config = build()
    mount = tmp_path / "configmap"
    mount.mkdir()
    for name, content in dump_launch(config).items():
        (mount / name).parent.mkdir(parents=True, exist_ok=True)
        (mount / name).write_text(content)
        (mount / name).chmod(0o444)
    dirs = [mount, *(path for path in mount.rglob("*") if path.is_dir())]
    for path in dirs:
        path.chmod(0o555)
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    for var in ATTEMPT_VARS:
        monkeypatch.delenv(var, raising=False)
    before = sorted(mount.rglob("*"))
    environ = dict(os.environ)
    try:
        for key, component in config.components().items():
            path = str(mount / f"{key}.json")
            parsed = cli(type(component), args=["@", path])
            os.environ["PRL_COMPONENT"] = key
            start_component(key, parsed, argv=[*type(component).command, "@", path])
            assert not any(var in os.environ for var in ATTEMPT_VARS), key
    finally:
        os.environ.clear()
        os.environ.update(environ)
        for path in dirs:
            path.chmod(0o755)
    assert sorted(mount.rglob("*")) == before
    assert list(work.iterdir()) == []


def test_launch_lists_the_metrics_ports_of_the_services():
    from prime_rl.configs.base import Placement

    mooncake = {"type": "mooncake", "cpu": {"num_bytes": 1000}}
    llmd = InferenceConfig(slurm={}, kv_cache_offload=mooncake, router={"type": "llm-d"})
    launch = launch_of(llmd)
    metrics = {key: [port.port for port in where.ports if port.metrics] for key, where in launch.components.items()}
    llmd_router = llmd.components()["router"]
    assert isinstance(llmd_router, RouterConfig)
    assert metrics["router"] == [llmd_router.prometheus_port]
    assert metrics["mooncake"] == [9003]
    assert metrics["engine"] == [llmd.engine_config().server.port]
    # Peer engines reach the prefixes stored on a node through its Mooncake clients.
    client = next(port for port in launch.components["engine"].ports if port.name == "mooncake-client")
    assert (client.port, client.count) == (50052, 8)
    # Without a configured port, the llm-d EPP serves its metrics on its default.
    router = llmd.components()["router"].model_copy(update={"prometheus_port": None})
    assert [port.port for port in router.ports(Placement()) if port.metrics] == [9090]
