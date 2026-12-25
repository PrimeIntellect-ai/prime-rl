# prime-rl-configs

Slim config schema for [`prime-rl`](https://github.com/PrimeIntellect-ai/prime-rl).

`pip install prime-rl-configs` gives you `prime_rl.configs.*` (RL/SFT/inference/orchestrator/trainer/env-worker-pool schemas) without pulling in `torch`, `vllm`, or `wandb`. Installing the package brings in `transformers` through `verifiers`. Importing the schemas does not load `transformers`. The full training stack lives in `prime-rl`, which depends on this package.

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

## Package layout

```
prime_rl/configs/
  base.py          BaseConfig, EntrypointConfig, ComponentConfig, Placement, build_component_config, dump_components,
                   dump_resolved_config, default_output_dir
  entrypoints/     the configs that users write: rl, sft, pretrain, eval, inference (_supervised: shared by sft and pretrain)
  components/      the configs that one process reads
    trainer/       __init__: TrainerSection, TrainerConfig · sft · pretrain · base · model · moe · optim · loss · data · ckpt
    orchestrator/  __init__: OrchestratorSection, OrchestratorConfig · sources · sampling · curriculum · ckpt
    engine/        __init__: EngineSection, EngineConfig · vllm · kv_cache · deployment
    router.py  env_worker_pool.py  online_eval.py  modelexpress_server.py
  blocks/          the blocks that several modules use: weight_broadcast, deployment, slurm, monitors, log, client,
                   run, ckpt, model, algorithm, length_penalty, transport
```

To find a field, follow its TOML path. `[trainer.optim]` is in `components/trainer/optim.py`. `[orchestrator.train.source]` is in `components/orchestrator/sources.py`. A top-level table that several entrypoints share, such as `[weight_broadcast]` or `[slurm]`, is in `blocks/`. A table that one entrypoint owns, such as the rl `[deployment]`, is in that entrypoint's module.

`test_config_package_follows_its_rules` and `test_config_utils_hold_no_config_logic` enforce these rules:

1. A module in `components/` defines at most one `ComponentConfig`, next to its section. Each entry in `components/` defines at least one. No module outside `components/` defines one.
2. Each class name is unique in the package. Prefix a name with its component when two components need the same concept (`TrainerModelConfig`, `OrchestratorModelConfig`).
3. Imports go one way: `entrypoints` → `components` → `blocks` → `base`. A block never imports a component, and a component never imports an entrypoint.
4. A module stays under about 400 lines. Split a larger module along its TOML sub-tables. `entrypoints/rl.py` is the one exception, because `RLConfig` wires every rl component.
5. Each config class and each field has a docstring. A class docstring says what the block configures. A field docstring says what the field controls, and what `None` or a sentinel such as `"auto"` means. Do not repeat the type, the default or the bounds: `--help` shows them from the annotation. A `type` discriminator needs no docstring, because its class docstring describes the variant.

   ```python
   class TimeoutConfig(BaseConfig):
       """Time limits for one rollout."""

       setup: float | None = Field(None, gt=0)
       """Seconds for task setup (None = no limit)."""
   ```
6. Config logic lives in `prime_rl.configs`. `prime_rl.utils` holds the helpers that do not know any config, such as `cli`, the `mode` checks, config diffs and parser names, and imports nothing from `prime_rl.configs`.

## Config rules

Each entrypoint (outer box) launches component processes (inner nodes). A node shows the public section the entrypoint nests, and the component config the process reads. Arrows show the main data flow.

```mermaid
flowchart LR
  subgraph rl["uv run rl · RLConfig"]
    subgraph rl_inference["inference · InferenceSection"]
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
    sft_trainer["trainer · SFTTrainerSection → SFTTrainerConfig"]
    subgraph sft_inference["inference · ServingSection"]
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
    pretrain_trainer["trainer · PretrainTrainerSection → PretrainTrainerConfig"]
  end
```

Each component config names the command that runs one process from it (`ComponentConfig.command`): a script such as `orchestrator`, `engine`, `router` or `env-worker-pool`, or a module such as `prime_rl.components.torchrun` (the trainers), `prime_rl.components.online_eval` or `prime_rl.entrypoints.modelexpress_server`. The local, SLURM and external launchers start the same processes.

An entrypoint gives every component config through one API:

```python
from prime_rl.configs.base import dump_launch

config.components()  # {"trainer": TrainerConfig, "orchestrator": ..., "engine": EngineConfig, "router": RouterConfig, "envs/train/<source>": EnvWorkerPoolConfig, ...}
config.placement()  # the same keys -> Placement(replicas, nodes, gpus_per_node, colocate, colocate_node)
dump_launch(config)  # {"launch.json": ..., "<entrypoint>.json": ..., "<key>.json": ...}: every file a launcher needs
```

`eval` has no launch files: its own process runs the eval, so `dump_launch` refuses it.

`launch.json` tells a launcher how to start the run:

```json
{
  "version": 1,
  "init": {"command": ["prepare-attempt", "rl"], "config": "rl.json"},
  "components": {
    "trainer": {"role": "trainer", "command": ["python", "-m", "prime_rl.components.torchrun", "prime_rl.trainer.rl.train"],
                "kind": "task", "stop_grace_s": 3600, "admin_token": {"sends": null, "checks": null, "optional": false},
                "ports": [{"name": "rendezvous", "port": 29500, "count": 1, "nodes": "first", "metrics": false}],
                "replicas": 1, "nodes": 2, "gpus_per_node": 8, "colocate": [], "colocate_node": 0},
    "orchestrator": {"role": "orchestrator", "command": ["orchestrator"], "kind": "task",
                     "admin_token": {"sends": "PRIME_RL_ADMIN_TOKEN", "checks": null, "optional": false}, ...},
    "engine": {"role": "engine", "command": ["engine"], "kind": "service", "stop_grace_s": 60,
               "admin_token": {"sends": null, "checks": "PRIME_RL_ADMIN_TOKEN", "optional": true},
               "ports": [{"name": "http", "port": 8100, "count": 8, "nodes": "all", "metrics": true}], "gpus_per_node": 8, ...},
    "router": {"role": "router", "command": ["router"], "kind": "service", "colocate": ["engine"], ...}
  }
}
```

A launcher runs a run in two steps, and adds no flag of its own:

1. Once per start or restart of the run, before any component: `<init.command> @ <dir of the files>/<init.config>`, with `PRL_RUN_ID` set. On the first attempt of a submission (a `PRL_RUN_ID` that the run dir has not seen) it prepares the run dir: it refuses a used run dir unless the run resumes, and with `clean` it empties it. It then allocates the run's next attempt, copies the files to `<run_dir>/configs/attempt_<n>/resolved` (and points `configs/latest` at it), and prepares the run dir for the attempt (drops state past the resume step, downloads the model).
2. On each node of each component: `<command> @ <run_dir>/configs/latest/resolved/<key>.json`. A component with `colocate` runs on the nodes of those components instead of nodes of its own.

**Core assumption: one shared file system.** Every step shares one run dir, `<run_dir>` of the entrypoint config, on a file system that every node mounts. prime-rl keeps the run's state only there (configs, checkpoints, logs, markers), so every launcher must mount it on every node:

- Mount it read-write at the same path in the init step and in every process. A process finds its attempt from the path of its config: `configs/latest/resolved` resolves to `configs/attempt_<n>/resolved` and `logs/attempt_<n>` (`prime_rl.utils.pathing.config_attempt`).
- Components write their state there: checkpoints, rollouts, weight broadcasts, logs. Each process copies its stdout and stderr to `logs/attempt_<n>/<key>.log`, or to `<key>/node_<rank>.log` for a component on several nodes (node 0 links `<key>.log` to its file), and still writes them to its stdout. A launcher does not need to capture output. An engine keeps its FlashInfer autotune results there and finds DeepEP's NVSHMEM libraries there.
- The node agent writes a task's done marker to `configs/attempt_<n>/done/<key>.done`. A launcher that tracks exits itself does not need them.

`role` says what a component is, whatever its key: `trainer`, `orchestrator`, `engine` (also `engine-prefill` and `engine-decode`), `router`, `env_worker_pool`, `online_eval`, `modelexpress` or `mooncake`. A launcher picks networking, metrics and sandboxing by it, never by the key.

`ports` lists what each component listens on, so a launcher can open services, network policies and metrics scrapers without reading the component configs. Each entry is `count` consecutive ports from `port` (one per API server of an engine that runs a server per rank) on every node of the component, or with `nodes = "first"` only on the first node of each replica (e.g. the trainer's rendezvous). `metrics` marks a port that serves Prometheus metrics at `/metrics`. Components that share a node never list the same port. An env worker pool's sample server takes a port from the OS and is not listed: the pool tells its peers the address.

`replicas`, `nodes` and `gpus_per_node` size each component. `colocate` is a hint, never a requirement: it packs a component onto the nodes of other ones, to save nodes. A launcher may give any component nodes of its own instead, e.g. untrusted ones such as the orchestrator and `envs/*` in sandboxed CPU pods: processes find each other through `PRL_HOSTS` either way.

A `task` ends the run when it exits 0 on its first node; a `service` that exits first fails the run. To stop a process, send SIGTERM and give it `stop_grace_s` seconds before SIGKILL (on Kubernetes, `terminationGracePeriodSeconds`; for a pod with several components, the largest). The trainer uses its grace (`trainer.ckpt.stop_grace_s`, 3600 s) to finish the checkpoint it is writing and its upload; the other components get 60 s. On SLURM, `scancel` and the job's time limit leave only the cluster's `KillWait` (30 s by default) before SIGKILL, whatever the grace. The node agents of a run on several nodes stop each other through the shared run dir: the agent that sees the run fail writes its exit code to `configs/attempt_<n>/done/stop`. Each process does its own startup (`prime_rl.utils.startup.start_component`): its env defaults and `env_vars`, its share of the admin token, its file limits. `prime_rl.entrypoints.node_agent` runs the steps for the local and SLURM launchers. `prime_rl.configs.base.Launch` reads and validates `launch.json` without GPU dependencies. A reader ignores fields it does not know, so `version` changes only with a change that breaks a reader.

A launcher gives each process only these environment variables:

| Variable | Value |
| --- | --- |
| `PRL_HOSTS` | JSON object from each key of `components()` to the hosts of its nodes, one per node, replica-major, as `placement()` sizes them. It can also name a component that the run talks to but does not start, such as the orchestrator of a trainer-only run. |
| `PRL_COMPONENT` | The process's own key. |
| `PRL_NODE_RANK` | The index of the process's node in `PRL_HOSTS[PRL_COMPONENT]`. |
| `PRL_RUN_ID` | The run's ID. The launcher creates it, or takes the ID of the platform that registered the run. The init step uses it to tell a new submission from a restart. With the Prime monitor on, it is the run's Prime run id: components attach to it, and read no other run id. A SLURM job registers its Prime run after the init step, so there the init step sees the submission's ID and the processes see the Prime run id. |
| `PRL_ADMIN_TOKEN` | The run's raw admin token, only to a component whose `admin_token.sends` is set. The process moves it to the variables its config names (the token where it sends it, its SHA-256 digest where it checks it) and drops it. A run on several nodes needs the token from its launcher; the node agent creates one only for a run on one node. |
| `PRL_ADMIN_TOKEN_SHA256` | The SHA-256 hex digest of the run's admin token, to a component that only checks it (`admin_token.checks` set, `sends` not). A component that does neither gets no token. With `admin_token.optional`, a launcher makes no token just for this check: the component gets a digest only if the launcher's environment supplies a token or another component needs one. |

A launcher may also set `PRL_OWN_IP`: the address that the other nodes reach the process at (on Kubernetes, the pod's `status.podIP`). Without it, the process finds the address itself.

Each process derives every peer address from them (`prime_rl.utils.wiring`): the router finds its engines, the orchestrator the router, every engine API server and every env worker pool replica, the trainer the orchestrator's rollout socket, and an engine its data parallel head. A process started without them runs every component on `localhost`. A `server_per_rank` engine starts one API server per data parallel rank of its node on `server.port + k`.

A key is the stem of the JSON file that a launcher writes. A disaggregated deployment has `engine-prefill` and `engine-decode` in place of `engine`. SFT online evals add `online-eval`. A run with a `modelexpress` weight broadcast adds `modelexpress-server`, unless a SLURM job uses an external server (`slurm.launch_modelexpress = false`).

Follow these rules when you add or move a field:

1. An entrypoint config subclasses `EntrypointConfig`. A component config subclasses `ComponentConfig`. `test_config_layout` checks that each lives in its package.
2. Define each field once. Put a block that one component uses with that component. Put a block that several modules use in `blocks/`.
3. An entrypoint nests sections, never component configs. A section (`TrainerSection`, `SFTTrainerSection`, `PretrainTrainerSection`, `OrchestratorSection`, `InferenceSection`, `ServingSection`, `EngineSection`) holds the fields that a user can set. The component config adds the fields that a launcher fills: `TrainerConfig(TrainerSection, ComponentConfig)`. The component config inherits the section, so the two cannot drift.
4. A field that a launcher always fills is not public. Do not keep it on the section and reject user values: put it on the component config.
5. One builder makes each component config from its section and the filled fields (e.g. `RLConfig.trainer_config()`, `InferenceSection.engine_config(role=...)`, `SupervisedConfig.online_eval_config()`). `components()` calls the builders. Each entrypoint calls `components()` when it validates, so a config that resolves can always launch. A launcher dumps each component whole, with no excludes, and never rewrites it. A value that is known before the launcher has hosts goes into the component config. Host-dependent wiring (an address, the engine URLs) comes from `PRL_HOSTS` at process start, never from the command line.
6. A run-level field that every component must agree on (`max_steps`, `[ckpt]`, `[monitors]`, `[resume]`, `[rollout_transport]`) exists only at the top level of the entrypoint. The builders pass it in. A setting in such a block that only one component reads goes in that component's section instead (`[trainer.ckpt] skip_optimizer`, `[orchestrator.ckpt] rollouts`, `[orchestrator.monitors.file] trace_sample`), so each field still has one place. A shared field that a component can override (e.g. `[model]`, `seq_len`, `[log]`) fills the component fields that the user leaves unset. A different explicit value on a component is an error.
7. Configs reject unknown keys (`extra="forbid"`). `VllmConfig` passes unknown keys to vLLM. No process reads the JSON of another component.
8. A renamed or removed field fails as an unknown key. Do not add aliases or import shims.

`import prime_rl` on its own succeeds but is empty — it's a [PEP 420](https://peps.python.org/pep-0420/) namespace package with no top-level attributes. Always import a submodule.
