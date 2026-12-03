# prime-rl-configs

Slim config schema for [`prime-rl`](https://github.com/PrimeIntellect-ai/prime-rl), with no GPU or ML deps.

`pip install prime-rl-configs` gives you `prime_rl.configs.*` (RL/SFT/inference/orchestrator/trainer/env-worker-pool schemas) without pulling in `torch`, `vllm`, `transformers`, `wandb`, etc. The full training stack lives in `prime-rl`, which depends on this package.

## Install

```sh
pip install git+https://github.com/PrimeIntellect-ai/prime-rl.git#subdirectory=packages/prime-rl-configs
```

## Usage

The pip *distribution name* (`prime-rl-configs`) and the *import path* (`prime_rl.configs.*`) are different on purpose: this package contributes submodules to the shared `prime_rl` namespace.

```python
from pydantic_config import cli
from prime_rl.configs.entrypoints.rl import RLConfig

config = cli(RLConfig, args=["@", "path/to/rl.toml"])
```

## Config rules

Configs are split by who writes them:

- `prime_rl.configs.entrypoints.*` (`rl`, `sft`, `pretrain`, `eval`, `inference`): the public entrypoint configs that users write.
- `prime_rl.configs.components.*` (`trainer`, `orchestrator`, `engine`, `router`, `env_worker_pool`, `online_eval`): the configs that each component process reads, and the blocks that only one component uses. An entrypoint builds them, or an external launcher (e.g. a Kubernetes operator) writes them.
- `prime_rl.configs.*` (`shared`, `monitors`, `algorithm`, ...): the blocks that several components use.

Each entrypoint (outer box) launches component processes (inner nodes). A node shows the public section the entrypoint nests, and the component config the process reads. Arrows show the main data flow.

```mermaid
flowchart LR
  subgraph rl["uv run rl · RLConfig"]
    subgraph rl_inference["inference · InferenceSection → InferenceConfig"]
      rl_router["router · RouterConfig"] --> rl_engine["engine ×N · EngineConfig"]
    end
    rl_orchestrator["orchestrator · OrchestratorSection → OrchestratorConfig"]
    rl_trainer["trainer · TrainerSection → TrainerConfig"]
    rl_env["env-worker-pool ×source · EnvWorkerPoolConfig"]
    rl_orchestrator -- requests --> rl_router
    rl_orchestrator -- episodes --> rl_env
    rl_orchestrator -- rollouts --> rl_trainer
    rl_trainer -- weights --> rl_engine
  end

  subgraph sft["uv run sft · SFTConfig"]
    sft_trainer["trainer · fields at the top level"]
    subgraph sft_inference["inference · ServingSection → InferenceConfig"]
      sft_router["router · RouterConfig"] --> sft_engine["engine ×N · EngineConfig"]
    end
    sft_eval["online eval · SFTOnlineEvalSection → SFTOnlineEvalConfig"]
    sft_env["env-worker-pool ×eval source · EnvWorkerPoolConfig"]
    sft_trainer -- weights --> sft_engine
    sft_eval -- requests --> sft_router
    sft_eval -- episodes --> sft_env
  end

  subgraph inference["uv run inference · InferenceConfig"]
    inf_router["router · RouterConfig"] --> inf_engine["engine ×N · EngineConfig"]
  end

  subgraph eval["uv run eval · EvalConfig"]
    eval_loop["eval loop"] -- episodes --> eval_env["env-worker-pool ×source · EnvWorkerPoolConfig"]
  end

  subgraph pretrain["uv run pretrain · PretrainConfig"]
    pretrain_trainer["trainer · fields at the top level"]
  end
```

The component scripts (`trainer`, `orchestrator`, `engine`, `router`, `env-worker-pool`) run one process from its component config. External launchers use them.

Follow these rules when you add or move a field:

1. An entrypoint config subclasses `EntrypointConfig`. A component config subclasses `ComponentConfig`. `test_config_layout` checks that each lives in its package.
2. Define each field once. Put a block that one component uses with that component. Put a block that several components use in `prime_rl.configs.*`.
3. An entrypoint nests sections, never component configs. A section (`TrainerSection`, `OrchestratorSection`, `InferenceSection`, `ServingSection`, `EngineSection`) holds the fields that a user can set. The component config adds the fields that a launcher fills: `TrainerConfig(TrainerSection, ComponentConfig)`. The component config inherits the section, so the two cannot drift.
4. A field that a launcher always fills is not public. Do not keep it on the section and reject user values: put it on the component config.
5. A builder makes each component config from its section and the filled fields: `RLConfig.trainer_config()`, `RLConfig.orchestrator_config()`, `RLConfig.inference_config()`, `SFTConfig.inference_config()`. `RLConfig` runs its builders when it validates, so a config that resolves can always launch. `dump_rl_components` dumps the built configs for external launchers.
6. A shared top-level field (e.g. `[model]`, `max_steps`, `[ckpt]`) fills the component fields that the user leaves unset. A different explicit value on a component is an error.
7. Configs reject unknown keys (`extra="forbid"`). `VllmConfig` passes unknown keys to vLLM. `RouterConfig`, `ResumeCleanupConfig` and `ModelExpressServerConfig` ignore unknown keys, because they read the JSON of another component.
8. A renamed or removed field fails as an unknown key. Do not add aliases or import shims.

`import prime_rl` on its own succeeds but is empty — it's a [PEP 420](https://peps.python.org/pep-0420/) namespace package with no top-level attributes. Always import a submodule.
