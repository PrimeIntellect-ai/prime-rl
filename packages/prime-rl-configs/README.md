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

Configs are split by who writes them:

- `prime_rl.configs.entrypoints.*` (`rl`, `sft`, `pretrain`, `eval`, `inference`): the public entrypoint configs that users write.
- `prime_rl.configs.components.*` (`trainer`, `orchestrator`, `engine`, `router`, `env_worker_pool`, `online_eval`, `algorithm`): the configs that each component process reads, and the blocks that only one component uses. An entrypoint resolves them, or an external launcher (e.g. a Kubernetes operator) writes them.
- `prime_rl.configs.*` (`shared`, `monitors`, ...): the blocks that several components use.

An entrypoint nests only the public part of a component config, its section (`OrchestratorSection`, `InferenceSection`, `ServingSection`). The component config extends the section with the fields a launcher fills (`OrchestratorConfig(OrchestratorSection)`), so the two cannot drift. `RLConfig.orchestrator_config()`, `RLConfig.inference_config()` and `SFTConfig.inference_config()` build the component configs; `dump_rl_components` dumps them.

`import prime_rl` on its own succeeds but is empty — it's a [PEP 420](https://peps.python.org/pep-0420/) namespace package with no top-level attributes. Always import a submodule.
