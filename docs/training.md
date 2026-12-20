# Training

This page covers everything you need to launch, observe, checkpoint, and recover a `prime-rl` training run — the RL trainer (and the distillation algorithms that run through it) and the SFT trainer. For multi-node and cluster layouts, see [Scaling](scaling.md). For the loss math and algorithm knobs, see [Algorithms](algorithms.md). For standalone evals, see [Eval](eval.md).

> **AI agents working in this repo:** the equivalent runbooks are at [`skills/training/`](https://github.com/PrimeIntellect-ai/prime-rl/tree/main/skills/training) — top-level routing in [`skills/training/SKILL.md`](https://github.com/PrimeIntellect-ai/prime-rl/blob/main/skills/training/SKILL.md), launch details in [`skills/training/start-run/SKILL.md`](https://github.com/PrimeIntellect-ai/prime-rl/blob/main/skills/training/start-run/SKILL.md), and check-in / restart procedures in [`skills/training/monitor-run/SKILL.md`](https://github.com/PrimeIntellect-ai/prime-rl/blob/main/skills/training/monitor-run/SKILL.md).

## Table of Contents

- [Entrypoints](#entrypoints)
- [RL Trainer](#rl-trainer)
  - [Launch](#launch)
  - [Useful Knobs](#useful-knobs)
  - [Algorithms](#algorithms)
  - [Important Metrics](#important-metrics)
- [SFT Trainer](#sft-trainer)
  - [Dataset Format](#dataset-format)
  - [Launch](#launch-1)
  - [SFT-Specific Knobs](#sft-specific-knobs)
  - [System One Data](#system-one-data)
  - [Important Metrics](#important-metrics-1)
- [Pretraining](#pretraining)
- [Checkpointing](#checkpointing)
  - [Enabling Checkpoints](#enabling-checkpoints)
  - [Resuming a Run](#resuming-a-run)
  - [Model Initialization](#model-initialization)
  - [Pausing or Checkpointing a Live Run](#pausing-or-checkpointing-a-live-run)
  - [Updating the Config Live](#updating-the-config-live)
  - [Serving Checkpoints](#serving-checkpoints)
- [Observability](#observability)
  - [Config Files](#config-files)
  - [Log Files](#log-files)
  - [Dashboard](#dashboard)
- [Monitors](#monitors)
  - [File](#file)
  - [Weights & Biases](#weights--biases)
  - [Prime](#prime)
- [Rules of Thumb](#rules-of-thumb)

## Entrypoints

| Command | Purpose | Notes |
|---|---|---|
| `uv run launch` | Runs the entrypoint named by the config's `mode`. | See [`uv run launch`](#uv-run-launch). |
| `uv run rl` | Wraps the trainer, orchestrator, and inference server in one launch from a merged TOML. | The default for any RL run. Runs locally for single-node experiments; submits to SLURM for single- or multi-node when `[slurm]` is set (see [Scaling § SLURM](scaling.md#slurm)). |
| `uv run sft` | Supervised fine-tuning on a HF dataset. | Launches torchrun internally; never call torchrun directly. |
| `uv run pretrain` | Pretraining from scratch on tokenized shards. | Launches torchrun internally; see [Pretraining](#pretraining). |
| `uv run inference` | vLLM server. | Always use this entrypoint over `vllm serve` — it adds `/update_weights`, `/load_lora_adapter`, and `/init_broadcaster`. |
| `uv run engine` | One vLLM engine without a router. | Launchers start these for multi-node and P/D ranks, from the engine part of the inference config. |
| `uv run orchestrator` | Standalone orchestrator process. | Pair with a separately-launched inference server and one `env-worker-pool` per source. |
| `uv run eval` | Multi-env evals against a live inference server. | One epoch per source, pinned (or adaptive) concurrency, cursor checkpoints + `--resume`, dashboard + optional platform upload; see [Eval](eval.md). |
| `uv run env-worker-pool` | One source's worker pool replica: a broker and its env workers. | Launchers start these automatically. Use this command for standalone pools, including sources whose `serve.address` points to an externally managed pool. |

### `uv run launch`

A config can name its run kind with a top-level `mode`: `rl`, `sft`, `pretrain` or `eval`. `uv run launch` reads it from the config files and runs that entrypoint with the same arguments:

```toml
mode = "pretrain"
```

```bash
uv run launch @ pretrain.toml          # same as: uv run pretrain @ pretrain.toml
uv run launch @ pretrain.toml --help   # pretrain's help
```

`mode` is optional for `uv run rl`, `sft`, `pretrain` and `eval`. When several config files set `mode`, they must set the same one.

### Env worker pools

Each train/eval source has its own env configuration. Two sources can use the same taskset
with different agents or settings. Each source can have multiple worker pool replicas:
single-node runs start one, and multi-node RL runs start one per inference node. An explicit
`serve.address` selects one externally managed pool instead.

```text
Orchestrator
└── Source (env configuration)
    ├── Pool replica 1: PRL::EnvBroker
    │   ├── PRL::SampleServer
    │   ├── PRL::EnvWorker
    │   └── PRL::EnvWorker
    └── Pool replica 2: PRL::EnvBroker
        ├── PRL::SampleServer
        └── PRL::EnvWorker
```

An external orchestrator, such as Kubernetes, can run a run's pools itself instead of the
launcher. `config.components()` (in `prime-rl-configs`) gives the `EnvWorkerPoolConfig` of each
pool the run would start, keyed `envs/<split>/<source name>`, without writing files. Run `env-worker-pool @ <config>` for each with `PRL_ENV_BIND_ADDRESS` set to
where it should listen (e.g. `tcp://0.0.0.0:5000`), and give the orchestrator
`PRL_ENV_ADDRESSES`, a JSON object of the same keys to the addresses peers reach them at. A
source's own `serve.address` still wins, and a source with neither waits on its address file
as under the launcher. One address per source: replicas are the launcher's.

The orchestrator selects the least-loaded replica; its broker dispatches to the least-busy
worker. Each worker loads its own Verifiers env and can execute multiple episodes concurrently.
The orchestrator loads the dataset and sends task data with each request. Even a one-worker
pool has a broker and a separate worker process.

Env workers keep the training samples of the train rollouts they run, and the orchestrator
gets only a short record of each rollout, so its memory does not grow with rollout length.
The samples live in the replica's sample server, which trainer ranks fetch them from. The
orchestrator ships each step's samples by reference to every trainer rank, and each rank
packs them into micro batches of at most `trainer.model.seq_len` tokens, balanced by
training FLOPs across the data ranks, and fetches its own. The sample server also runs the
algorithm's model calls on them, such as `opd`'s teacher prefills, for every env worker of
the replica. `[serve.scoring]` bounds those calls in flight per replica (`max_concurrent`)
and how often each is tried before its rollout fails (`attempts`).

`[serve]` configures the pool's address, static/elastic worker count and per-worker episode
concurrency. Each broker publishes its bound address under
`configs/attempt_N/resolved/envs/<split>/<name>.address` (or `<name>.<replica>.address` for
multiple replicas). Broker and worker logs share the source's log file.

## RL Trainer

### Launch

The minimal RL run trains an SFT-warmed `Qwen3-0.6B` on the `reverse-text` task — the env is bundled with the [`verifiers`](https://github.com/PrimeIntellect-ai/verifiers) submodule, so nothing else needs to be installed:

```bash
uv run rl @ dev/examples/reverse-text/rl.toml
```

### Useful Knobs

A condensed view of the knobs you'll most often tune. For trainer-side parallelism, sampling, optimizer, and loss knobs see [Scaling](scaling.md) and [Algorithms](algorithms.md).

**Data and algorithm:**

| Knob | What it does |
|---|---|
| `orchestrator.batch_size` | Tasks per trainer step. |
| `orchestrator.constant_trainer_batch_size` | Keep trainer batches constant when samples have no training signal, such as zero advantage on all tokens. Enabled by default. Disable it for faster collection with variable trainer batch sizes. |
| `orchestrator.train.group_size` | Rollouts generated per task. |
| `orchestrator.max_staleness` | Maximum token staleness (default 16): the version a batch trains on minus the policy version that sampled the token, queue time included. Staler tokens are masked out of the loss; the rest of the sample still trains. Tokens without a policy label (Dynamo engines) take their rollout's dispatch version. A sample is dropped only when nothing is left to train, and rollouts are cancelled for staleness only when `strict_staleness` is set (the default). The main staleness dial on long agentic rollouts — bump for throughput, lower for tighter on-policyness. Watch `staleness/token/masked`, `staleness/rollout/*` and `mismatch_kl/all/mean` when tuning. |
| `orchestrator.strict_staleness` | Bound the staleness of every KV a trained token attends to (default `true`). A rollout counts as old as its dispatch version, since its earliest KVs come from that version. The orchestrator drops whole rollouts past `max_staleness`, and cancels in-flight groups past it before each weight update. Set it when attention to stale KVs destabilizes training; it trades throughput for strict on-policyness. Watch `staleness/rollout/dropped` and `dispatcher/cancelled/train`. |
| `[orchestrator.train.algo]` | Training algorithm — its `type` names it (`grpo` default, `max_rl`, `rae`, `hierarchical_grpo`, `opd`, `opsd`, `sft`, `echo`). See [Algorithms](#algorithms). |
| `trainer.model.freeze_moe_router` | Freeze MoE router gates (default `true` for RL, `false` for SFT). Router updates in RL shift the trainer's expert choices away from the ones inference sampled, amplifying the train-inference mismatch, so RL keeps the pretrained router. Set `false` to train it. |
| `[[orchestrator.train.source]]` | Training sources. List multiple tables for multi-env training; weight them via `ratio`. See [Configuration § Training sources](configuration.md#training-sources-orchestratortrainsource). |
| `[[orchestrator.eval.source]]` + `orchestrator.eval.interval` | Eval environments and cadence (default every 100 steps). |

**Monitoring:**

| Knob | What it does |
|---|---|
| `log.level` | Process log level for trainer + orchestrator (`info` default; falls back to `$PRIME_LOG_LEVEL`). Set per-process via `trainer.log.level` / `orchestrator.log.level`, or globally on the `rl` entrypoint to propagate to both. The orchestrator's env servers and its [`verifiers`](https://github.com/PrimeIntellect-ai/verifiers) logs use the same level. |
| `--monitors.wandb` (+ `--monitors.wandb.project`, `--monitors.wandb.name`) | Enable Weights & Biases logging. See [Weights & Biases](#weights--biases). |
| `--monitors.prime` | Stream metrics and episodes to the Prime Intellect platform (Prime Lab), off by default. See [Prime](#prime). |

**Run management:**

| Knob | What it does |
|---|---|
| `--output-dir outputs` | Directory that groups related runs. Each run writes its artifacts to its own run directory `<output_dir>/<run_name>` (`<run_dir>` below). Defaults to `$PRL_OUTPUT_DIR` if set, else `outputs`. |
| `--run.name <name>` | Run name, also the run directory name under `<output_dir>` (override the directory separately via `--run.dir`). Auto-generated as `<envs>--<model>--<short-id>` when unset, so every launch gets a fresh, readable run directory. Set an explicit name for a predictable path — required to resume the run later. |
| `--clean` | Wipe the run directory before starting. Useful when re-running a named run during iteration. |
| `--max-steps N` | Stop after `N` trainer steps. Overrides the config value. |
| `--dry-run` | Resolve + validate the full config, write per-process configs to `<run_dir>/configs/latest/resolved/`, and exit without launching. The fastest way to debug a misbehaving config. |

### Algorithms

The RL entrypoint supports several training algorithms, switched via `[orchestrator.train.algo]`'s `type` (see [Algorithms](algorithms.md#the-algorithm-abstraction) for the full reference, model references, and per-algorithm customization):

| `algo.type` | Frozen model | Use case |
|---|---|---|
| `grpo` (default) | None | Standard group-relative RL |
| `max_rl` | None | [MaxRL](https://arxiv.org/abs/2602.02710): GRPO with mean-normalized advantages (maximum-likelihood RL) |
| `rae` | None | [SPIRAL](https://arxiv.org/abs/2506.24119)'s role-conditioned advantage estimation: reward minus a per-agent EMA baseline, for multi-agent self-play envs (e.g. `kuhn-poker`) |
| `hierarchical_grpo` | None | GRPO for proposer-solver envs: compare solvers only with attempts on the same proposed problem, and compare proposers with the other proposals in the group |
| `opd` | Required, must be vLLM (needs `prompt_logprobs`) | [On-policy distillation](https://thinkingmachines.ai/blog/on-policy-distillation/): the policy generates rollouts, the trainer minimizes per-token reverse KL to a reference model |
| `sft` | Required, any OpenAI-compatible endpoint | Hard-distill: a frozen model generates rollouts, the policy trains on its tokens |
| `opsd` | None — the live policy is its own reference (no deployment) | [SDFT](https://arxiv.org/abs/2601.19897): the model is its own reference conditioned on expert demonstrations |
| `echo` | None | GRPO plus cross-entropy on env-observation tokens |

A new algorithm is a named class in code, not a config — see [Algorithms § Authoring an Algorithm](algorithms.md#authoring-an-algorithm).

Frozen models are declared inline on the algorithm, named where the model is used — `[orchestrator.train.algo.teacher]` for `opd` (the frozen model scored against) and `sft` (the model it samples from) — each with `name` + `base_url`. `opsd` declares no frozen model: it self-distills against the live policy. The `rl` entrypoint only manages policy inference — start frozen-model servers yourself and point `base_url` at them:

```bash
CUDA_VISIBLE_DEVICES=1 uv run inference \
  --vllm.model <frozen-model> --server.port 8001
```

The standalone `uv run sft` entrypoint is the more traditional SFT path — pure dataset-based, no orchestrator. Use the `sft` algorithm only when you want a frozen model to generate the supervision on the fly.

### Important Metrics

Pulled from the console logs and mirrored to W&B.

**Progress** (orchestrator):

- `reward/{all,env}/mean` — main signal. Should trend upward over hundreds of steps.
- `seq_len/{all,env}/mean` and `is_truncated/{all,env}/mean` — rollout length and truncation rate.
- `is_timeout/{all,env}/mean` — share of rollouts stopped by a stage deadline (`setup`/`agent`/`finalize`/`scoring` `_timeout`). Training counts a timed-out rollout as an error, so it stays out of the batch; eval scores it.
- `num_turns/{all,env}/mean` — for multi-turn envs.
- `empty_rollouts/{all,env}`, `errored_rollouts/{all,env}` — non-zero is fine in small numbers; sustained > 5% is a smell.
- `eval/{env}/{avg@k,pass@k}` — eval scores when `[orchestrator.eval]` is set.

**Stability** (trainer):

- `mismatch_kl/{all,env}/{mean,std,max}` — KL between trainer's current policy and the (older) inference policy that generated the rollouts. A sustained, growing mean is the early-warning sign for off-policy collapse.
- `mismatch_kl_by_staleness/{bin}/{mean,std,max}` — the same KL per log2 bin of token staleness (`0`, `1`, `2-3`, `4-7`, …, `64+`). Bin `0` is the numerical trainer–inference mismatch alone; the rise across bins is the policy drift that staleness adds.
- `entropy/{all,env}/mean` — too low means mode-collapse; too high means the model isn't committing.
- `is_masked/mean` — fraction of tokens masked by the IPO trust region.
- `optim/grad_norm` — spikes precede divergence; check the loss config or lower the LR.

**Performance** (trainer + orchestrator step independently):

| Source | Metric | Reading |
|---|---|---|
| trainer | `time/wait_for_batch` | **high → orchestrator bottleneck** |
| orchestrator | `time/wait_for_policy` | **high → trainer bottleneck** |
| orchestrator | `staleness/token/mean`, `staleness/token/masked` | mean token staleness of the shipped batch, and the share of its tokens masked past `max_staleness` |
| orchestrator | `staleness/rollout/{mean,max}` | rollout staleness (max token staleness) of the shipped batch |
| orchestrator | `staleness/rollout/{in_flight,in_queue}/{mean,max}` | in-flight and in-queue split of rollout staleness |
| orchestrator | `staleness/rollout/dropped` | queued rollouts dropped because every token passed `max_staleness` (with `strict_staleness`: because the rollout's dispatch version passed it) |

See [Async Training & Staleness](algorithms.md#async-training--staleness) for the token and rollout staleness definitions.

The trainer warns when batch wait time exceeds active trainer time. Add inference nodes when this warning persists. The orchestrator warns when policy wait time exceeds active orchestrator time. Add trainer nodes when this warning persists. The orchestrator also warns when it discards more than half of an episode window. This warning reports stale, errored, and no-signal counts.

## SFT Trainer

`uv run sft` runs supervised fine-tuning from a HF dataset. It shares model loaders, FSDP setup, checkpointing, and the chat-template plumbing with the RL trainer, so a typical workflow is _SFT → RL → SFT → …_ without any reformatting.

### Sources

The run trains on one or more `[[data.source]]` tables, the same shape as [pretraining](#pretraining) sources. A source is one `(dataset, subset, split)` of a HF dataset or local path, with a unique `name` that keys its metrics:

```toml
[data]
seq_len = 4096
batch_size = 32

[[data.source]]
name = "chat"
dataset = "org/sft-release"
subset = "chat"
weight = 3                 # relative to the other weights; leave it out on every source for natural shares

[[data.source]]
name = "reasoning"
dataset = "org/sft-release"
subset = "reasoning"
revision = "abc123"
weight = 1
renderer.reasoning_effort = "high"
columns.messages = "conversation"
```

- **Weights.** A source's share of the drawn samples is its weight over the sum of the weights. Set `weight` on every source or on none. Without weights, a source's share is its share of all rows: every epoch reads each row once.
- **Order.** The sources take turns by due time (weighted fair queuing), so every stretch of samples holds the mixture. A source reads its rows in passes, each in its own seeded order (`data.shuffle`, `data.seed`), and repeats when the other sources still draw. `max_steps` sets the length of the run.
- **Columns and renderer.** `data.columns` applies to every source; a source's `columns` overrides single fields. A source's `renderer` table sets chat-template kwargs for its rows, over `[renderer]` and under a row's `[data.columns.renderer]` values. It needs a typed `[renderer]`.
- **Fake data.** `[data.fake]` replaces the sources with synthetic token sequences of `seq_len` tokens (`length = "variable"` for random lengths, `input_ids = "random"` for random ids), as `[data.fake]` does for the RL trainer. It needs no renderer and is for throughput and plumbing tests.
- **Resume.** The data state is the count of draws of every source. With the same sources, weights, GPUs, model-parallel layout and `num_workers`, a resume continues the draws exactly; `batch_size` may change, since the draws do not depend on it. The sources, their weights, the number of GPUs, the model-parallel layout (e.g. `model.cp`) and `num_workers` may change too. Sources match by name, as in pretraining: a kept source continues its draws, an added one (also a renamed one) starts at its first, and a removed one stops. From a change of the mixture on, the sources take turns by their draws since the change, so the new shares hold at once. Any of these changes starts every dataloader worker of every rank at the furthest draw that any saved worker had reached: a worker that was behind skips its draws up to there (at most the gap between the workers), every worker drops its sample drawn but not yet packed, and the rows of kept sources among them come back in the next pass. A checkpoint from before the mixture was recorded always starts that way and resumes with the configured weights. A resume stops with an error if a kept source's number of rows changed, or if such an older checkpoint has other sources than the configured ones.
- **Validation.** `[val.data]` takes sources in the same shape. Every validation reads one epoch: without weights, every row of every source once.

For shuffled SFT, each worker builds the same seeded NumPy permutation as Hugging Face Datasets at the start of a source pass. Allow temporary space for one native integer per row. With a single source, each worker keeps only the indices it will draw. With a mixture, each worker keeps an index per row of each active source. Indices use four bytes up to 2^32 rows per source and eight bytes above that.

### Dataset Format

Two accepted layouts for chat data (for decision models, see [System One Data](#system-one-data)):

- **Prompt-completion**: a HF dataset with `prompt` and `completion` columns ([TRL format](https://huggingface.co/docs/trl/en/dataset_formats#prompt-completion)). The trainer masks out the prompt and computes loss only over the completion.
- **Messages**: a HF dataset with a single `messages` column containing a list of chat turns. The trainer interprets the whole conversation as one sample, applies role-based loss masking, and trains over all assistant turns.

If both columns are present, `messages` takes precedence. A dataset that stores these under other names maps them in `[data.columns]`, or per source in its `columns`:

```toml
[data.columns]
messages = "conversation"
tools = "schemas"
```

**Per-message loss selection.** An optional `message_loss_mask` column contains one boolean or integer 0/1 per message. For example, `[0, 0, 0, 1]` on a user/assistant/user/assistant conversation trains only the final assistant turn while retaining the full context. For prompt-completion rows, the mask covers the concatenated prompt and completion messages. Zero excludes a message; one preserves the normal role and renderer loss settings. A missing or null mask leaves those settings unchanged. The renderer applies selection without changing token IDs, including ownership of assistant closing tokens. Invalid mask lengths or entries raise an error.

To read a differently named column, set `data.columns.message_loss_mask = "selection"`.

**Tool definitions and renderer controls.** For tool-use SFT, add a `tools` column in OpenAI function-calling format. Each row's value can be either a list of dicts or a JSON-encoded string of a list.

Renderer-backed SFT reads template controls from the typed `[renderer]` config in the SFT TOML. For example:

```toml
[renderer]
name = "qwen3"
enable_thinking = false
```

Dataset columns can set renderer template controls per row, on top of the `[renderer]` config. `[data.columns.renderer]` maps renderer fields to columns and defaults to `reasoning_effort = "reasoning_effort"`, so a `reasoning_effort` column sets that field on renderers that have it (for example `gpt-oss`, `qwen3.8`, `deepseek-v4`). Rows with a null value use the configured renderer unchanged. This lets one run mix reasoning efforts, with the `[renderer]` value as the default for rows that do not set one:

```toml
# The renderer field is reasoning_effort; this dataset stores it in an effort column.
[data.columns.renderer]
reasoning_effort = "effort"
```

If a model needs another template control, add it to that model's renderer config in `renderers` (for example a new field on the relevant `*RendererConfig`) and consume it in the renderer implementation.

**Custom renderers.** A renderer can also live outside the `renderers` package. Set `name = "custom"` and point `import_path` at the class, as `my_module.Class` or `path/to/file.py:Class`; relative file paths resolve against the launch directory. The class sets `config_class` to its own `BaseRendererConfig` subclass, which validates the remaining `[renderer]` keys and declares its template controls:

```toml
[renderer]
name = "custom"
import_path = "my_renderers.glm53_no_thinking.NoThinkingGLM53Renderer"
clear_thinking = true
```

The same config selects the renderer for RL under `[orchestrator.renderer]`. The [`renderers` README](https://github.com/PrimeIntellect-ai/renderers#custom-renderers) shows the class behind this example.

**Renderer-backed tokenization.** Chat SFT tokenization is renderer-only. The [`renderers`](algorithms.md#renderers) package owns message-to-token conversion and loss attribution end-to-end, so position-dependent chat templates (for example templates that strip past `<think>` blocks across user turns) do not corrupt the loss mask. `[renderer]` defaults to `name = "auto"`; set a typed renderer config only when you need model-specific template controls. Hand-coded renderers ship for Qwen3, Qwen3.5, Qwen3.8, Qwen4, GLM-5, GLM-4.5, Kimi K2/K2.5, MiniMax M2, DeepSeek V3, Nemotron 3, GPT-OSS, and VLM families such as Qwen3-VL/Qwen3.5/Qwen3.8/Qwen4.

**VLM training requires a custom PrimeRL implementation.** Training a model with `[model.vlm]` set (SFT or RL) only works for models with a registered PrimeRL VLM class: Qwen3.5 dense and MoE, Qwen3.8 Flash Next (`qwen4_exp`), and Qwen4 MoE (`qwen4_moe`, text and images). See [`dev/examples/color-codeword/`](../dev/examples/color-codeword) for SFT and multi-node image RL configurations.

See [Algorithms § Multi-Turn Trajectories](algorithms.md#multi-turn-trajectories) for the full picture.

### Launch

The minimal SFT run trains `Qwen3-0.6B` on the `reverse-text` SFT dataset:

```bash
uv run sft @ dev/examples/reverse-text/sft.toml --monitors.wandb
```

Multi-GPU and multi-node use torchrun under the hood (the `sft` entrypoint manages this for you — see [Scaling § SFT and Torchrun](scaling.md#sft-and-torchrun) for non-default layouts; multi-node SFT goes through [SLURM](scaling.md#slurm)).

The run streams to the Prime Intellect platform by default — see [Prime](#prime).

### Online Evals

`uv run sft` can evaluate the model on rollout-based envs as it trains, reusing the RL orchestrator's eval machinery. Configure an `[eval]` block — the same shape as `[orchestrator.eval]`: multiple `[[eval.source]]` envs with per-source `interval` / `select` / `group_size` / sampling overrides — plus an `[inference]` block for the vLLM server:

```toml
[eval]
interval = 25

[eval.select]
limit = 32

[[eval.source]]
name = "reverse-text"
env.taskset.id = "reverse-text"
env.agent.harness.id = "null"
env.agent.runtime.type = "subprocess"

[inference]

[deployment]
num_train_gpus = 1  # trainer
num_infer_gpus = 1  # inference
```

`deployment.num_infer_gpus` defaults to 0 for SFT, since only online evals use inference, so a run with an `[inference]` block sets it. The launcher starts the inference server, one env worker pool per eval source, and an online-eval process next to the trainer (it logs to `logs/attempt_<n>/eval.log`). NCCL is the default weight transport; set `[weight_broadcast] type = "modelexpress"` to send the weights through [ModelExpress](model-express.md) instead. The trainer broadcasts weights at startup (fail-fast) and at every step an eval env is due, Every broadcast runs the same four-stage handshake in `broadcasts/step_{n}`: the trainer offers the version (`.sender_ready`) and blocks, the online-eval process acknowledges (`.receiver_ready`), then the trainer transfers (`.started`) and commits (`.finished`). It runs the due envs sequentially per broadcast, so every epoch measures exactly one policy version. Set `[weight_broadcast] type = "filesystem"` to reload weights from disk instead. Externally managed inference, and LoRA without `model.lora.merge_for_inference`, use filesystem broadcast automatically. The base model is evaluated before the first step (disable with `eval.skip_first_step`), and the final broadcast always fires every env. In-flight eval episodes are cancelled by default when the next checkpoint is ready, so stale evals do not delay a weight update. Set `eval.cancel_on_new_checkpoint = false` to drain every triggered epoch instead. The trainer can idle while it waits for slow evals. They are sized by the same adaptive concurrency controller as the orchestrator; bound it with `[eval.concurrency]` (`min_inflight` / `max_inflight`; set them equal for fixed concurrency).

#### Multi-Node Trainer and Inference Pool

On a `multi_node` deployment, one SLURM job reserves `deployment.num_train_nodes + deployment.num_infer_nodes` nodes. The first `num_infer_nodes` run the inference pool, router, env worker pools, and online-eval process. The remaining nodes run the trainer. The inference pool runs one vLLM engine per DP rank behind one router, with `gpus_per_node / inference.vllm.tensor_parallel_size` engines per node:

```toml
[deployment]
type = "multi_node"
num_train_nodes = 2  # trainer nodes
num_infer_nodes = 1  # inference pool + online evals

[inference.vllm]
tensor_parallel_size = 8

[slurm]
job_name = "my-run"
```

The shared script passes the trainer rank-0 hostname directly to the online-eval process for NCCL weight broadcasts. With ModelExpress, it starts the server on the trainer head node and points the trainer and the online-eval process at it. Each transfer is synchronous, but eval rollout execution overlaps with later training steps. The allocation remains active while the final eval finishes. Without `max_steps`, online-eval never sees a final broadcast, so the job remains active until walltime. Trainer and online-eval log to one shared W&B run. The trainer creates it, and online-eval finalizes it.

### SFT-Specific Knobs

| Knob | What it controls |
|---|---|
| `data.type` | `"sft"` (chat rows, the default) or `"system_one"` (decision-model records; see [System One Data](#system-one-data)) |
| `data.source` | The sources to draw samples from; see [Sources](#sources) |
| `data.batch_size` | Tokens per trainer step (packed) |
| `data.seq_len` | Per-sample sequence length |
| `loss_mask.*` | Which roles contribute to loss (system / user / assistant / tool). |
| `loss.type` | `"ce"` (token cross-entropy) or `"decision"`; defaults to `"decision"` with System One data, else `"ce"` |
| `val.interval` | Run validation every N steps; `val.data` mirrors `data` |
| `eval.interval` | Run online evals every N steps; see [Online Evals](#online-evals) |

### System One Data

`[data] type = "system_one"` trains a decision model, which answers typed questions about a state with a distribution over each question's options, read from its final hidden states instead of generated as text. Its strategy turns each record into tokens and reads each question's option logits, and the decision loss trains those on the record's labels. Sources, packing, resume and validation work as for chat data (see [Sources](#sources)), without `[data.fake]` or a source's `renderer`. `[val.data]` takes a missing `type` and `seq_len` from `[data]`, and its `seq_len` must equal `data.seq_len`.

```toml
[data]
type = "system_one"
seq_len = 4096  # a record whose rendering is longer is skipped, never truncated

[[data.source]]
name = "tickets"
dataset = "my-org/tickets-system-one"

[loss]              # optional: "decision" is the default with System One data
brier_weight = 0.1  # weight of the Brier score added to the soft cross-entropy (default 0)
```

**Records.** A row is one record. `state`, `questions`, `label` and `soft_label` are string columns of JSON text (written with `json.dumps`, so a text state is a JSON string), and an optional `id` names the record in errors (default `<source>/<split>/<row index>`). Every record is parsed at startup, before any weights load, so a malformed one stops the run.

```text
state       "Checkout fails."
questions   {"outage":  {"type": "noul",   "instructions": "Is a service down?", "criteria": {"true": "A service is down."}},
             "team":    {"type": "choice", "instructions": "Who handles it?",    "criteria": {"technical": "Bugs", "billing": null}},
             "urgency": {"type": "score",  "instructions": "How urgent?",        "criteria": ["Can wait", "This week", "Today"]}}
label       {"outage": true, "urgency": 2}
soft_label  {"team": {"technical": 0.75, "billing": 0.25}}
```

| `type` | `criteria` | Options, in order | Hard label |
|---|---|---|---|
| `noul` | optional descriptions of `true` and/or `false` | `false`, `true` | `true` or `false` |
| `choice` | option id → description or null, 1 to 255 options | the option ids as given | an option id |
| `score` | 2 to 10 distinct level descriptions, lowest first | `0` … `n-1` | a level |

`instructions` is optional. A soft label gives every option a probability and is rescaled if it sums to 1 within 0.005 per option (at least 0.05). A question's target is its soft label, else its hard label one-hot; a question with neither is not trained, and a record with none is skipped.

**Loss and metrics.** Soft cross-entropy plus `brier_weight` x Brier score per labelled question, in float32, computed inside the forward from the final hidden states in place of the LM head. `loss/mean` and `val/loss` are means per labelled question; `loss/{ce,brier,accuracy}/*` and `val/{ce,brier,accuracy}/*` are per-question stats, where `accuracy` is whether the top logit is a top option of the target. No perplexity is logged, and MFU leaves out the LM head.

**Not supported:** `loss.type = "ce"`, a non-default `[renderer]` (the strategy owns any template), `model.cp > 1`, `[model.vlm]`, `[model.lora]` (a readout next to adapters is undefined and cannot be served) and `[eval]` (vLLM serves a decision model as a pooling model, which generates no text).

**Writing a strategy.** Subclass `SystemOneStrategy` (`src/prime_rl/trainer/sft/system_one/data.py`) and register it in `SYSTEM_ONE_STRATEGIES` (`src/prime_rl/trainer/sft/system_one/strategies.py`) under the first architecture in the checkpoint's `config.json`. The trainer builds it once, as `MyStrategy(tokenizer, model.config)`.

- `render_request(request, max_tokens)` returns a `RenderedRequest` (the tokens, attention segments `seq_lens`, each question's `read_spans` and optionally its option order), or `None` to skip the record. It never sees labels and must be deterministic.
- `option_logits(model, hidden_states, input_ids, questions)` runs once per micro-batch inside the forward and returns every question's option logits, concatenated, 1-D. Under FSDP it calls the model's modules, not their weights, and the same ones on every micro-batch.
- The model class freezes parameters the readout never uses: unless `model.offload = "full"`, the first step raises if a trainable parameter got no gradient.

An example for a model class with a `decision_head` of 255 outputs, which freezes its untied LM head:

```python
class MyStrategy(SystemOneStrategy):
    """One prompt per question; the decision head reads each prompt's last token."""

    def render_request(self, request: SystemOneRequest, max_tokens: int) -> RenderedRequest | None:
        input_ids, seq_lens, read_spans = [], [], []
        for question in request.questions:
            options = ", ".join(question.options)
            prompt = f"State: {json.dumps(request.state)}\nQuestion: {question.instructions}\nOptions: {options}\nAnswer:"
            ids = self.tokenizer.encode(prompt)
            input_ids += ids
            seq_lens.append(len(ids))  # one attention segment per prompt
            read_spans.append([(len(input_ids) - 1, len(input_ids))])
        return RenderedRequest(input_ids=input_ids, seq_lens=seq_lens, read_spans=read_spans)

    def option_logits(
        self, model: nn.Module, hidden_states: Tensor, input_ids: Tensor, questions: list[ReadQuestion]
    ) -> Tensor:
        head = model.decision_head
        positions = torch.tensor([question.reads[0][0] for question in questions], device=hidden_states.device)
        logits = head(hidden_states[positions].to(head.weight.dtype))  # once for the micro-batch
        return torch.cat([row[: len(question.options)] for row, question in zip(logits, questions)])
```

**Scoring outside the trainer.** `model` is built by `setup_model` (`src/prime_rl/trainer/model.py`), as in the trainer:

```python
from prime_rl.trainer.model import forward
from prime_rl.trainer.sft.system_one.data import render_sample
from prime_rl.trainer.sft.system_one.loss import build_decision_loss_inputs, checked_option_logits
from prime_rl.trainer.sft.system_one.record import parse_record
from prime_rl.trainer.sft.system_one.strategies import get_system_one_strategy_cls

strategy = get_system_one_strategy_cls(model.config)(tokenizer, model.config)
source = data_config.source[0]  # the source the row is from
request, _ = parse_record(row, source.columns, source.name, source.split)
sample = render_sample(strategy, request, data_config.seq_len)  # None when skipped
input_ids = torch.from_numpy(sample["input_ids"]).to(device)
inputs = build_decision_loss_inputs([len(input_ids)], [sample["sample_data"]]).to(device)

def read(hidden_states):
    return {"logits": checked_option_logits(strategy, model, hidden_states[0], input_ids, inputs.questions)}

with torch.no_grad():
    logits = forward(
        model,
        input_ids[None],
        torch.from_numpy(sample["position_ids"]).to(device)[None],
        seq_lens=torch.tensor(sample["seq_lens"], device=device),
        hidden_states_fn=read,
    )["logits"]
per_question = logits.split([len(question.options) for question in inputs.questions])
```

`per_question[i]` follows `inputs.questions[i].options`: the strategy's option order, which can differ from the record's own (`request.questions[i].options`).

### Important Metrics

Pulled from the console log and mirrored to W&B.

**Progress and loss:**

- `loss/mean`, `loss/perplexity` — main signal. Should decrease through the run.
- `val/loss`, `val/perplexity` — SFT validation metrics when `[val]` is set, logged every `val.interval` steps. Pretraining logs `val/<name>/loss@<seq_len>` and `val/<name>/bpb@<seq_len>` per validation set; see [Pretraining](#pretraining).
- With the decision loss, see [System One Data](#system-one-data) for what `loss/*` and `val/*` hold.
- `eval/{env}/...` — online eval metrics when `[eval]` is set, logged at each evaluated checkpoint step.
- `progress/epoch`, `progress/num_samples`, `progress/num_tokens` — dataset progress.
- `progress/<name>/{num_samples,epoch}` — SFT: a source's drawn samples over all ranks and its passes over its rows. With several sources, `progress/<name>/ratio_{samples,tokens}` is the realized mixture of rank 0's samples and tokens.
- `progress/<name>/{num_tokens,unique_tokens,repetitions,mean_segment_length}` — pretraining: a source's tokens read, the unique ones among them (at most its subset's), their ratio, and the mean length of its document pieces in the step's rows; `progress/{unique_tokens,repetitions,mean_segment_length}` over all sources. In pretraining, `progress/epoch` is the tokens read over all sources' tokens.

**Stability and optimization:**

- `optim/grad_norm` — spikes precede divergence.
- `optim/grad_norm/{group}` — the same norm per module group, to locate a spike: the block in a decoder layer (`self_attn`, `linear_attn`, `mlp`, or a MoE's `mlp.experts`, `mlp.router`, `mlp.shared_expert`), `norm` for every norm, and `embed_tokens`, `lm_head`. Their squares sum to the square of `optim/grad_norm`. Not logged with gradient offloading.
- `optim/lr` — LR schedule.
- For MoE: `max_vio/mean`, `max_vio/max` — mean and max over the step's microsteps of the largest load-balancing violation across layers and EP groups, computed from expert token counts summed across each EP group. `routing_confidence/mean` — mean routing confidence.
- For MoE: `expert_load/{cv,max_mean,cold_frac}/{mean,max}` — expert load per layer over the whole step, from token counts summed across all ranks, as the mean and max over MoE layers. `cv` is std/mean of the per-expert token counts, `max_mean` the busiest expert's count over the mean, and `cold_frac` the fraction of experts receiving under 0.1x the mean. A trainable router that drifts shows up as a rising `cv`/`cold_frac` (MiMo-V2.6 §5.4).
- For MoE with EP: `ep_imbalance/rank/{mean,max}` — the busiest EP rank's routes over the mean rank's (padding included) in each layer and microstep, which sets the layer's expert time. It takes the max over DP groups at each layer and microstep, then the mean and max over the step's layers and microsteps; `ep_imbalance/rank_dp_mean/{mean,max}` takes the DP mean instead.

**Performance:**

| Metric | Reading |
|---|---|
| `perf/throughput`, `perf/throughput_per_gpu` | tokens/s overall and per GPU |
| `perf/mfu` | MFU, including attention FLOPs |
| `perf/mfu_6dn` | MFU from the plain 6 x active params x tokens estimate (no attention FLOPs) |
| `perf/peak_memory` | peak GPU memory from all sources, max over ranks (GiB) |
| `perf/non_torch_memory` | GPU memory outside PyTorch's caching allocator (symmetric memory such as Mega MoE's buffers, NCCL, CUDA context), max over ranks (GiB) |
| `time/step`, `time/forward_backward`, `time/save_ckpt` | step breakdown |

## Pretraining

`uv run pretrain` trains a model from scratch on tokenized text. It shares the trainer, launcher, checkpointing and monitoring with `uv run sft`. What differs is the data, and that the weights start from the model's own init (`model.init.type = "scratch"`, see [Model Initialization](#model-initialization)): `model.name` only supplies the architecture and the tokenizer. The from-scratch init is tested on dense models. The defaults are SFT's, except `optim.lr = 1e-3` and a 10-step linear learning-rate warmup.

**Tokenize first.** prime-rl does not tokenize; it reads the output of [datatrove](https://github.com/huggingface/datatrove)'s `DocumentTokenizer`: `*.ds` token files, each with its `.ds.index` (document ends) and `.ds.metadata`. datatrove is a separate install (`pip install datatrove`), not a prime-rl dependency. Set `eos_token` to the tokenizer's end-of-text token, which is not always its EOS: for Qwen it is `<|endoftext|>`, not `<|im_end|>`. datatrove adds no separator by default and prime-rl adds none either, so without one the documents run together and the model never learns to stop; the trainer checks at startup that the documents end with one. If a document's text contains the separator string, the tokenizer may encode it as the separator token, and the loss at that position is then masked too.

```python
# Run with datatrove installed. Tokenize held-out documents into another folder for validation.
from datatrove.executor import LocalPipelineExecutor
from datatrove.pipeline.readers import ParquetReader
from datatrove.pipeline.tokens import DocumentTokenizer

LocalPipelineExecutor(
    pipeline=[
        ParquetReader("hf://datasets/HuggingFaceFW/fineweb-edu/sample/10BT"),
        DocumentTokenizer(
            output_folder="data/fineweb-edu",
            tokenizer_name_or_path="Qwen/Qwen3-0.6B",
            eos_token="<|endoftext|>",
        ),
    ],
    tasks=16,
).run()
```

**Configure.** Only `[[data.source]]` (a name and a folder each) is required:

```toml
mode = "pretrain"          # optional; lets `uv run launch` run this config
max_steps = 1000

[model]
name = "Qwen/Qwen3-0.6B"   # only the architecture is read

[data]
seq_len = 2048
batch_size = 256

[[data.source]]
name = "web"
path = "data/fineweb-edu"
weight = 7                 # relative to the other weights; leave it out on every source for natural shares

[[data.source]]
name = "code"
path = "data/code"
weight = 3
repetitions = 4            # optional: every token seen 4 times, so a subset of its share (3/10) x the run's tokens / 4

[val]                      # optional
interval = 100
num_samples = 512          # optional: the first 512 documents of each set; default: all of them

[[val.set]]
type = "documents"
name = "fineweb-edu"
path = "data/fineweb-edu-val"
```

**Mixture.** Weights are relative: a source's share of the training tokens is its weight over the sum of all weights, so `7` and `3` give the same mixture as `0.7` and `0.3`. Set `weight` on every source or on none; without weights, a source's share is its share of all sources' tokens. The sources take turns deterministically, so every step holds the mixture up to about one document per source.

**Repetitions.** `repetitions` is how often every token of a source is seen over the run (`max_steps * batch_size * seq_len` tokens; needs `max_steps`). The source then reads a fixed, seeded subset of `share * run tokens / repetitions` tokens that many times. Without it, a source is read whole, in a new order on every pass.

**Rows.** Documents longer than `seq_len` are cut into `seq_len` pieces. A step's documents fill `batch_size` rows of exactly `seq_len` tokens, without padding and without losing a prediction within a document. Attention and positions restart at every document and piece (`data.document_masking = false` makes a row one sequence). With `data.eod_mask_loss` (on by default), positions whose input is the separator have no loss: their target is the first token of another document.

**Resume.** A resume is exact, also on another number of GPUs or dataloader workers (`num_workers`). The sources, their weights and `batch_size` may change. Sources match by name: a kept source reads on where it stopped, in the same order; an added one (also a renamed one) starts at its beginning; a removed one stops (weight 0 pauses a source and keeps its place). A source may move to another folder. From the change on, the sources take turns by their tokens since the change, so every step holds the new mixture at once, and the `progress/<name>/*` metrics count on. `seq_len` and `seed` may change too. A source with `repetitions` keeps its subset unless `max_steps`, `batch_size`, `seq_len`, `seed`, its share (its weight or the other sources) or its `repetitions` change; then its subset holds the tokens the source reads over the whole run, the ones already read and its share of the remaining steps at the new settings, over its `repetitions`, so the run still reads it that many times on average (the units of the old subset more often, the new ones less). Every source (`seq_len`, `seed`) or a source whose subset changed starts a new pass at the change, without the rest of the unit cut at the step's end. That breaks the passes once: the units the interrupted pass had not read come back in the next pass, and the ones it had read can come back sooner. A resume stops with an error if the files of a kept source (their tokens and documents) change. With `ckpt.skip_dataloader`, the run resumes without the data state: the data starts over from step 0, in the same order as at the run's start (a different `data.seed` gives a different order). `data.batch_size` must be a multiple of dp × `num_workers` × `micro_batch_size`.

**Validation.** `[val]` scores named held-out document sets every `val.interval` steps (also before the first step with `val.eval_on_start`). Each `[[val.set]]` table has `type = "documents"`, a unique `name`, a `path` (a folder of datatrove tokenized shards) and an optional `seq_len` (default: `data.seq_len`). Every document is scored on its own, from its first token, with the tokens as stored, in non-overlapping windows of `seq_len` scored tokens; a longer document continues in the next window, which does not see the tokens before it. Every set logs `val/<name>/loss@<seq_len>`, the mean loss per scored token, and with a byte-level BPE tokenizer `val/<name>/bpb@<seq_len>`, the bits per UTF-8 byte of the scored tokens (special tokens count 0 bytes), e.g. `val/fineweb-edu/bpb@2k`. With another tokenizer (e.g. SentencePiece), the trainer logs one warning and only the loss. The sets are read once at startup. At every validation, the windows of all sets are packed longest first into rows of `val.micro_batch_tokens` tokens (default: the training micro-batch, `data.seq_len * data.micro_batch_size`, or the longest set `seq_len` if that is longer, rounded up to a multiple of `model.cp`), with attention and positions restarting at every window and the rest of a row padded, and the rows are shared out over the data-parallel ranks. The log-probs are computed in fp32. `val.num_samples` limits every validation to the first documents of each set, the same ones every time. `val.save_arrays` writes the per-document arrays of every set (summed loss, scored tokens, greedy hits and bytes) to `<run_dir>/val/step_N/`.

**Launch.**

```bash
uv run pretrain @ pretrain.toml
```

## Checkpointing

Checkpointing is split across processes because the orchestrator and trainer can be on different machines and on different steps at any given time. Inference is stateless.

| Process | What's saved | Where |
|---|---|---|
| Trainer | FSDP-sharded model (DCP), optimizer, progress | `<run_dir>/checkpoints/step_{n}/trainer/` |
| Orchestrator | Progress, per-env data state, and with `orchestrator.ckpt.rollouts` the rollouts | `<run_dir>/checkpoints/step_{n}/orchestrator/` |
| Inference | _nothing_ — re-pushed from the latest checkpoint on restart | n/a |
| Trainer, orchestrator, inference | The model's `config.json` and `generation_config.json`, the tokenizer files and a VLM's processor files | `<run_dir>/checkpoints/step_{n}/` |

### Enabling Checkpoints

Checkpointing is **off by default** to save disk. Enable it with `--ckpt`:

```bash
uv run rl @ rl.toml --ckpt                              # default: end-of-training only
uv run rl @ rl.toml --ckpt.interval 25                  # every 25 steps
uv run rl @ rl.toml --ckpt.interval 25 --ckpt.keep-last 3  # rolling window of 3
uv run rl @ rl.toml --ckpt.interval 25 --ckpt.keep-interval 100  # …plus permanent every 100
```

The master rank deletes past checkpoints in a background thread, so training steps do not wait for the deletion. If the deletions fall behind the saves, the trainer logs a warning and waits for them, and the end of training waits for any deletions still running.

### Asynchronous Checkpoints

By default a trainer step waits until its checkpoint is written to storage. With `async_save` (`--trainer.ckpt.async-save` in `rl`, `--ckpt.async-save` in `sft`), a save only copies each rank's model and optimizer state into pinned host memory. A background thread then writes the copy to storage while training continues, along with the model and tokenizer files, the dataloader state and `mapping.json`:

```bash
uv run rl @ rl.toml --ckpt.interval 2 --trainer.ckpt.async-save
uv run sft @ sft.toml --ckpt.interval 2 --ckpt.async-save
```

The checkpoint holds the same state that a synchronous save at that step would write. It works with every `model.offload` mode:

- With `model.offload = "none"`, the copy from GPU memory runs alongside the next step's forward and backward passes. The trainer waits for it to finish before the optimizer step changes the state. Until then, any temporary GPU tensors the checkpoint is built from, such as gathered entries of fused parameters, stay allocated.
- With `optimizer` or `full` offload, the save copies the CPU optimizer state and returns once the copy is done, because offloaded state changes outside the optimizer step. The copy reads the state where it lives, without moving it through the GPU as a synchronous save does.

Some things to know:

- **Host memory.** Each rank keeps pinned host buffers about the size of its checkpoint shard (model plus optimizer state), and reuses them for every save. On a node, this adds up to the node's share of the full checkpoint. With optimizer offload, this comes on top of the offloaded state itself.
- **Planning once.** DCP plans the first save of a trainer process: rank 0 gathers every rank's plan, then builds and checks the global plan. Later saves, synchronous ones too, reuse that plan while every rank's checkpointed tensors keep their names, shapes, shards and dtypes and the state dict keeps its nesting; a rank whose plan changed in any of these sends it, and rank 0 plans again. At scale the planning takes seconds, which the writer thread would otherwise spend on every save while training runs.
- **One save at a time.** A save first waits for the previous write to finish. If the checkpoint interval is shorter than a write takes, the trainer waits for the write.
- **Completeness.** DCP writes `trainer/.metadata` after every rank has written its shards. A resume skips any step whose trainer checkpoint has no `.metadata`, for example one that was still being written when the job died. `keep_last` and `keep_interval` only count checkpoints that finished writing, so cleanup never deletes the newest finished checkpoint to make room for one that is still in flight.
- **Failures.** If a background write fails, the trainer raises its error at the next optimizer step, the next save or the end of training, and stops. The final checkpoint, and any checkpoint requested through the control API, is written before the trainer exits or reports it as saved.
- **Exiting during a write.** If the trainer fails while a write is in flight, it waits up to 10 minutes for the write to finish before it exits, so the step is kept on local disk. Ctrl-C, SIGTERM and SIGKILL end the trainer without waiting, and a resume skips the step that was being written.

#### Remote Checkpoints

`[ckpt.remote]` mirrors checkpoints to an S3-compatible object store, with a retention policy of its own:

```toml
[ckpt]
keep_last = 2              # disk

[ckpt.remote]
dir = "s3://bucket/run/checkpoints"
keep_last = 10             # remote; both None keeps every step
keep_interval = 500
```

Credentials and the endpoint come from the object store's standard environment (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_ENDPOINT_URL` for S3/R2; `GOOGLE_*` / `AZURE_*` for `gs://` / `az://`). No trainer rank moves checkpoint data: the local rank 0 of each node starts a sync process, which uploads the shards its node's ranks wrote once a step is on disk and pulls remote steps (including external `--resume.dir` forks). Node 0's sync process also uploads the step's model files (`config.json`, tokenizer), and `.metadata` after every node's shards are in, so a remote step is complete exactly when its `.metadata` is. The trainer applies both policies as it does without a remote (not after a pause save, and ignoring steps past `--resume.step`), and queues the deletions on node 0's sync process after the uploads, so a step never leaves the disk before it is uploaded. A run without `--resume` refuses a remote that already has steps.

On resume, the latest complete step on disk or in the remote is picked. A step that is only in the remote is pulled by each node's sync process while the trainer builds its model, each node fetching a share of its files, and the trainer waits for the pull only when it loads the checkpoint. The checkpoint directory must be shared by every node, as for any multi-node checkpoint. The trainer waits for the final upload before it exits, and raises if a sync process failed. In `rl`, the orchestrator also mirrors `step_<N>/orchestrator/` (including its snapshot ledger when enabled) to the same `[ckpt.remote]` store via a non-blocking background worker, committing `orchestrator/progress.pt` last, and `rl --resume` picks the latest step whose trainer and orchestrator checkpoints are both complete (failing fast if the remote holds newer trainer-only steps). You can also fork from an external remote step by passing `--resume.dir s3://bucket/parent/checkpoints/step_<N>` (or `s3a://`, `gs://`, `az://`, `azure://`, `abfs://`, `abfss://`, `file://`), which prefetches the parent step into an isolated local cache and deletes the cached copy immediately after loading.

### Resuming a Run

Re-run the same launch command and pass `--resume` (latest checkpoint) or `--resume.step <N>`. Resuming reuses the run directory, so the run needs a name you can point back at — launch with `--run.name` (or pass the first run's auto-generated name). Make sure `--max-steps` is at least the target final step, not the remaining delta:

```bash
# First run: steps 1–10
uv run rl @ rl.toml --max-steps 10 --ckpt --run.name my-run

# Resume from the latest checkpoint: continue to step 20
uv run rl @ rl.toml --max-steps 20 --ckpt --resume --run.name my-run

# ...or from a specific step
uv run rl @ rl.toml --max-steps 20 --ckpt --resume.step 10 --run.name my-run

# ...or fork another run's checkpoint into a fresh run
uv run rl @ rl.toml --max-steps 20 --ckpt --run.name my-fork \
  --resume.dir outputs/my-run/checkpoints/step_10
```

A resume checks that the checkpoint's `config.json` describes the same architecture as `model.name` and stops on a difference before loading. A checkpoint without a `config.json` resumes after a warning, without the check.

A fork continues the other run, so both runs must be of the same kind. To start a new stage from another run's weights, such as RL from an SFT checkpoint, set `model.name` to the checkpoint's step directory instead (see [Model Initialization](#model-initialization)).

#### The trainer's hyperparameters on resume

A trainer resume loads only state from the checkpoint: the weights, the optimizer's moments and step counts, the training step and the data position. Every hyperparameter and the learning rate schedule come from the resumed run's config, so a changed `optim.lr`, weight decay, betas, eps, `max_steps` or `scheduler.decay_steps` applies from the first resumed step. When the loaded optimizer settings differ from the config's, the trainer logs one warning listing each change as `group <index>: <key> <old> -> <new>`; with `ckpt.skip_optimizer`, which loads no optimizer state, there is nothing to compare and no warning.

A resume that loads the optimizer state stops with an error when the number of param groups or a group's algorithm changed since the checkpoint, since the saved optimizer state no longer fits. Resume such a run with `ckpt.skip_optimizer`.

To start a fresh schedule at a resume, set `scheduler.start_step` to the resume step and keep it in later resumes: the warmup and decay then span the `max_steps - start_step` steps after it. With a bare `--resume`, that is the latest checkpoint's step; with `--resume.dir`, the step in the directory name. The trainer stops at startup if `start_step` is after the resume step or nonzero without a resume, and if the checkpoint's step differs from the resume step (for example, a renamed `--resume.dir`).

#### What a resume restores

- The curriculum of each train source, and the live config (see [Updating the Config Live](#updating-the-config-live)).
- The open train groups: groups that were drawn but not shipped at the checkpoint. The checkpoint saves no partial groups, so a resume re-runs each one whole, before it draws new tasks. A re-run group goes through the curriculum again, with its new rollouts. A group that finished without training (for example, rejected by the curriculum) does not re-run.
- A resume drops the open groups of a removed source or task. It also drops those of a streaming taskset, which cannot find a task by key.

#### Checkpointing rollouts

By default a resumed run starts with an empty pipeline. Set `--orchestrator.ckpt.rollouts` to also checkpoint the train rollouts:

```bash
uv run rl @ rl.toml --ckpt.interval 25 --orchestrator.ckpt.rollouts
```

The orchestrator then saves step N when the trainer publishes the weights of N, before inference applies them. The checkpoint holds the pipeline of that moment, so a resumed run ships the batches that the first run would have shipped.

A resume restores:

- The finished episodes that did not ship: the episodes in the result queue, the groups that still collect episodes, the traces queued for a batch, and a batch that the trainer did not take yet. Their training arrays are in `step_{n}/orchestrator/rollouts/arrays/`.
- The open train groups, with the number of episodes that each group still owes. A resume does not re-run them whole.
- The running episodes. Each env worker takes a memory checkpoint of the sandbox of each running rollout and writes one restore file per episode to `step_{n}/orchestrator/rollouts/`. The resumed run continues each episode before it starts new work: it runs the env's program again, and each agent run of the episode replays. An agent run that had finished returns its saved trace without running again. A running one continues in a new sandbox from its memory checkpoint. One that had not started runs fresh. An env worker pool reads and writes these files only in its `--output-dir`. The launchers set it to the run directory. If you start a pool yourself, set it to the run directory too.
- The tool servers of the running rollouts that run on Prime VMs of their own (a toolset `runtime` of type `prime`). Each such VM takes a memory checkpoint in the same stop as its sandbox. The resumed run continues the VM beside the new sandbox, so the server keeps its memory and files. The checkpoint first waits until no tool call between the sandbox and its tool server VMs is open, for at most 60 seconds.
- The in-flight limit of the concurrency controller.

These start over:

- A running episode with a rollout that cannot take a memory checkpoint. The resumed run runs the episode's task from the start, in the same group. A rollout that has not made its first turn does not count: it runs fresh in the continued episode. These rollouts take no memory checkpoint:
  - A rollout on a runtime without memory snapshots, for example the subprocess runtime.
  - A rollout of a harness that cannot continue from a memory snapshot. The null, bash and ACP harnesses (for example rlm) can.
  - A rollout of an interaction (`agent.interaction()`), for example in a user-simulation env.
  - A rollout whose task has services, shared tools, or tool servers that do not run on Prime VMs of their own. A tool server on the env worker host (the default) cannot take a memory checkpoint.
  - A rollout that has not booted its sandbox yet, or that is in setup.
  - A rollout in scoring, unless a rollout of its scoring is running. For example, an agentic judge runs inside the solver's scoring, in the solver's box (shared scoring) or in the grading box (isolated scoring). The judge's memory checkpoint of that box continues both: the solver scores again from the restored box, and the judge continues in it. A solver with tool server VMs has no restore point in scoring, because the judge's checkpoint holds only the box.
  - A rollout with tool server VMs that had a tool call open for the whole of the 60 seconds that its checkpoint waits.
- A continued episode whose env program asks an agent for another task than at the save. It starts over without using a retry.
- A running rollout that did not take its memory checkpoint within `orchestrator.ckpt.rollouts_save_timeout` seconds (120 by default). The trainer waits in its weight broadcast for the whole save, so a longer timeout trades a longer pause at each checkpoint for fewer rollouts that start over. A rollout's memory checkpoint ends when the sandbox provider accepts the snapshot, not when the sandbox has stopped or runs again.
- A running rollout whose sandbox did not stop for its snapshot, or whose program ended while it stopped. The owner learns this only when it restores the rollout: the snapshot is gone, so the rollout starts over.
- A running rollout whose env worker pool did not answer within 600 seconds after the timeout. The pool's other rollouts start over too, even those whose memory checkpoint was taken.
- All eval rollouts. Eval epochs are not checkpointed.

The orchestrator logs one line per checkpoint with the episode counts, the time of each phase and the size on disk. The same values are in the `ckpt/rollouts/*` metrics.

The memory checkpoints are sandbox snapshots, and the run that takes them owns them. The file `checkpoints/rollout_snapshots.json` records the snapshots of each checkpoint step. After each checkpoint and at a clean shutdown, the orchestrator deletes the snapshots of the steps whose directory is gone (`keep_last` and `keep_interval` remove whole step directories). At a clean shutdown it also deletes the snapshots of the steps that `keep_last` and `keep_interval` remove once the trainer has written its last checkpoint. The snapshots of a checkpoint that stays on disk stay too. If you delete a run directory by hand, delete its snapshots on the sandbox provider as well. A run that forks another run's checkpoint with `--resume.dir` never deletes the snapshots of that run.

A checkpoint that has rollouts resumes without them when `orchestrator.ckpt.rollouts` is off: the open groups re-run whole.

#### Changing sources on resume

A resume can add, remove or change train and eval sources.

- Sources match by name (`name`, else the env id). Renaming a source counts as removing it and adding a new one. A source that you add on resume uses the launch config.
- Tasks match by `Task.key`. The default key hashes the task data without the generated row index (`idx`), so adding, removing or moving rows keeps the state of the other tasks. A change to a task's other data, including a config-level `system_prompt`, makes it a new task. Identical rows need distinct `TaskData.id` values or a custom `Task.key` to keep their state separate.
- A new train source starts with a fresh curriculum. The checkpointed curriculum of a removed train source is dropped.
- When a source's taskset gains or loses tasks, `StandardSampler` keeps the sampling counts of the remaining tasks. New tasks start at the lowest remaining count, so they join the current pass. `DifficultyPoolSampler` drops the rewards of removed tasks, and new tasks start unseen.
- A streaming taskset resumes at the same offset into the stream, so a changed stream does not resume at the same task.
- A changed sampler type starts the sampler fresh. Admission gates match by name: a new gate starts fresh, and the state of a removed gate is dropped.
- Eval sources hold no checkpointed state. A new eval source first runs at the next step that is a multiple of its interval.

### Model Initialization

`[model.init]` sets where the trainer's weights start. A resumed run loads its own checkpoint, whatever the type.

| `model.init.type` | Weights | Architecture and tokenizer | Default for |
|---|---|---|---|
| `scratch` | The model's own random init, seeded with `model.init.seed` | `model.name` | `uv run pretrain` |
| `pretrained` | The weights stored at `model.name`: an HF model (Hub id or local directory), or the trainer checkpoint in a step directory (`.../step_<N>` or remote URL `s3://bucket/.../step_<N>`) of another run | `model.name`; for a step directory, its `config.json` and tokenizer files | `uv run sft`, `uv run rl` |

Both types work with every entrypoint, and a `[model.init]` table without `type` keeps the entrypoint's default. In RL, set `name` and `init` in the shared `[model]`. The trainer recognizes a local step directory by its `trainer/` directory when it loads the weights, and an object-store step URL (e.g. `s3://bucket/.../step_<N>`) by its `step_<N>` suffix. For a remote step URL, every component (trainer, orchestrator, inference) needs credentials for that store; each node caches only the small model files (`config.json`, tokenizer) under `~/.cache/prime-rl/remote_checkpoints/` while weights stream directly from object storage. A step directory supplies only the weights: the run starts at step 0 with a fresh optimizer, scheduler and data. To continue a run with its optimizer state, step and data position, use `[resume]` instead, or `--resume.dir` to fork another run of the same kind (see [Resuming a Run](#resuming-a-run)). A model without a from-scratch init fails at startup with `scratch`, naming the parameters its init does not reach. The renderer cannot be picked from a step directory, so a run from one sets it explicitly; inference's `"auto"` tool-call and reasoning parsers try `tokenizer.name` first, so setting it to the HF model name keeps them. A resumed trainer and the export read the `config.json` and tokenizer from the run's own checkpoint, which holds copies; the RL orchestrator and the inference servers still read `model.name`, so to resume once the source step directory is gone, set `model.name` to one of the run's own step directories.

The trainer sends its weights to inference (RL, SFT online evals) at startup. When those weights are not HF weights stored at `model.name` (`scratch`, or a checkpoint step directory as `model.name`, which the inference server recognizes when it starts), the inference server starts with placeholder weights (`inference.vllm.load_format = "dummy"`) instead of loading them from disk.

- LoRA needs HF weights at `model.name`. Without `model.lora.merge_for_inference`, the trainer sends only the adapter, so inference loads the base weights itself.
- A speculative draft with its own `model` still loads from disk. A `draft_model` draft (vLLM loads it with the target's load format) and a draft that reads its weights from `model.name` (MTP, DSpark without a `model`) are rejected.
- Setting `inference.vllm.load_format` explicitly overrides this.

```bash
# SFT from a pretraining checkpoint
uv run sft @ sft.toml --model.name outputs/my-pretrain/checkpoints/step_5000 --renderer.name qwen3

# RL from an SFT checkpoint
uv run rl @ rl.toml --model.name outputs/my-sft/checkpoints/step_500 --orchestrator.renderer.name qwen3
```

### Pausing or Checkpointing a Live Run

With `--trainer.control` and `--orchestrator.control` (SFT: `--control`), the trainer serves a small control API on port 8040 and the orchestrator on 8041. Each saves only its own state, so a pause asks the trainer first: it accepts the pause at its next step N, trains N, saves it and stops. The orchestrator is then asked to pause at N and saves its state as of shipping N, which it can always do because a paused trainer never requests N + 1. A pause is `committed` on each once that component saved N, and the run continues with `--resume`. Every request needs the run's admin token in the `X-Prime-Admin-Token` header ([Admin Routes](inference.md#admin-routes)); the launcher generates one per run unless `PRIME_RL_ADMIN_TOKEN` is set, so set it to call the API yourself:

```bash
export PRIME_RL_ADMIN_TOKEN=$(openssl rand -hex 32)
uv run rl @ rl.toml --ckpt --trainer.control --orchestrator.control --run.name my-run

AUTH="X-Prime-Admin-Token: $PRIME_RL_ADMIN_TOKEN"
curl -X POST localhost:8040/v1/actions -H "$AUTH" -H 'content-type: application/json' -d '{"type": "pause"}'
# {"id": "3f2a...", "type": "pause", "state": "pending", "step": null, "changes": null}
curl localhost:8040/v1/actions/3f2a... -H "$AUTH"
# {"id": "3f2a...", "type": "pause", "state": "accepted", "step": 12, "changes": null}
curl -X POST localhost:8041/v1/actions -H "$AUTH" -H 'content-type: application/json' -d '{"type": "pause", "step": 12}'
# {"id": "9c41...", "type": "pause", "state": "pending", "step": 12, "changes": null}
```

Once paused, both keep serving the API until the run is stopped, so its owner can read the committed step first.

With `orchestrator.ckpt.rollouts`, the orchestrator saves N with its rollouts when the trainer publishes the weights of N. Send the orchestrator its request before that moment. A later request saves the state as of shipping N, without rollouts.

A `checkpoint` action takes the same two calls and saves step N without stopping the run. Since the trainer keeps going, the orchestrator has to receive its request before the trainer finishes N and requests N + 1; a later request gets a 409 because the orchestrator no longer has the state of N:

```bash
curl -X POST localhost:8040/v1/actions -H 'content-type: application/json' -d '{"type": "checkpoint"}'
curl -X POST localhost:8041/v1/actions -H 'content-type: application/json' -d '{"type": "checkpoint", "step": 12}'
```

The trainer also lists the checkpoints in its checkpoint dir, ascending by step. A step is `complete` once the trainer finished saving it; an incomplete one is still being written (or was interrupted):

```bash
curl localhost:8040/v1/checkpoints
# {"checkpoints": [{"step": 10, "complete": true}, {"step": 12, "complete": false}]}
```

For remote checkpoints, `complete` requires committed trainer metadata in the object store.
A failed upload remains trainer-owned until every node has finished its writes. The trainer then
reports `phase: failed` and relinquishes the step to recovery. A missing transfer or a disconnected
stream never signals a handoff. Later steps can still upload. Flush and shutdown report an error
if the latest upload failed.

### Live progress

`GET /v1/progress` streams server-sent events named `progress` with JSON snapshots from each control server.
Each connection starts with the latest snapshot. Phase and step changes wake readers immediately.
Within a phase, the orchestrator samples batch and evaluation counts at most every 250 ms.
Transfer counters update as files and ranges finish. Slow readers receive the latest snapshot.
FastAPI sends keepalive comments on idle connections. Reconnecting returns the current snapshot.

```bash
curl -NfsS localhost:8040/v1/progress -H "$AUTH"  # trainer and checkpoint transfer
curl -NfsS localhost:8041/v1/progress -H "$AUTH"  # batch, evaluation and in-flight counts
```

Report a phase with `controller.progress.report("training", step=progress.step)`.
Each call replaces the component snapshot in memory. Keep credentials, prompts and configuration out of reports.

### Updating the Config Live

With `--orchestrator.control`, you can also resubmit the full orchestrator config while the run is going. Read the current config, edit it, and submit it back as an `update_config` action:

```bash
curl localhost:8041/v1/config > current.json
# {"revision": 0, "step": 41, "config": {...}}
jq '{type: "update_config", config: (.config | .max_staleness = 4 | .train.source[0].sampling.temperature = 0.8)}' current.json > update.json
curl -X POST localhost:8041/v1/actions -H 'content-type: application/json' -d @update.json
# {"id": "7b0e...", "type": "update_config", "state": "pending", "step": null, "changes": [{"path": "train.source[0].sampling.temperature", "old": 1.0, "new": 0.8}, {"path": "max_staleness", "old": 8, "new": 4}]}
curl localhost:8041/v1/actions/7b0e...
# {"id": "7b0e...", "type": "update_config", "state": "applied", "step": 43, "changes": [...]}
```

The orchestrator validates the config and compares it with the running one when you submit it. A rejected update returns 422 with the changed fields that are frozen in `frozen`, and any validation `errors`. It returns 409 if another update is queued or the run is pausing. The update applies after the orchestrator ships its next step: rollouts dispatched from then on use the new config, while running rollouts, and groups that already started, keep their old settings. Nothing is cancelled. Each applied update bumps the config revision, is logged, and is written to `configs/attempt_<n>/resolved/updates/rev_<k>.json`. Checkpoints record the live config, so `--resume` continues with the updates that were in effect at the checkpoint. The rule is per field: if the launch config still has the value the checkpointed run was launched with, the live value is restored; if you changed the field in the launch config, your value wins. The orchestrator logs the restored fields and writes them to `updates/rev_<k>.json` of the new attempt.

Only these fields are live; every other field is frozen:

| Field | Effect |
|---|---|
| `batch_size`, `max_staleness`, `strict_staleness` | The next batch uses the new size, and queued samples are checked against the new staleness bound. With `strict_staleness`, the next weight update cancels the in-flight groups past the new bound. |
| `concurrency.min_inflight`, `concurrency.max_inflight` | Moves the adaptive concurrency band. A lower limit cancels nothing; new rollouts wait until enough finish. A target set through the concurrency API stays in place. `concurrency.initial_inflight` only seeds the startup cap, so it may change (e.g. to stay below a lower `max_inflight`) without effect. |
| `train.source[*].ratio` | Changes the env mix weights. |
| `train.source[*].group_size` | Changes how many rollouts each new group of the source gets. Groups that already started keep the size they started with. `batch_size` must stay divisible by every source's group size, and `concurrency.max_inflight` must stay at least the largest. Set it per source: the group-level `train.group_size` is only a default for the sources and is frozen. |
| `train.source[*].sampling` | Changes a source's `temperature`, `max_completion_tokens` and `extra_body`. `top_p`, `top_k` and `logprobs` are frozen: they decide sampling replay and top-logprob streams at launch. Set sampling per source: the group-level `train.sampling` is only a default for the sources and is frozen. |
| `eval.source[*].interval` | Changes eval cadence from the next policy update. |
| `train.source[*].algo.length_penalty` | Changes a GRPO source's length penalty: its weights, its type, or turning it on (a config) or off (`null`). It applies to every group scored from the next step on, including groups already running, since a group is scored when its last rollout finishes. Set it per source: the group-level `train.algo` is only a default for the sources and is frozen. |

Frozen fields include the model, tokenizer, renderer, transports, monitors, logging, checkpointing, output directory, padding and the trainer topology, which are fixed at launch. `seq_len` and `max_steps` are frozen because the trainer depends on them. Eval group sizes, algorithms (except the length penalty), curricula, eval sampling and task selection are frozen, as are adding, removing, renaming or reordering sources and turning eval on or off. In the config, a live field is annotated with `Annotated[T, Live()]` (from `prime_rl.utils.diff`); every other field is frozen.

### Exporting Checkpoints

Trainer checkpoints are DCP-sharded; export them to HF-format safetensors with `tools/convert_dcp_to_bf16.py`. The script reads the model config from the run's resolved config and writes sharded safetensors plus config/tokenizer assets to `<ckpt_dir>/weights` (or a second positional arg). It exports full fine-tunes only — LoRA checkpoints are rejected.

```bash
# stream one decoder layer at a time on CPU
uv run python tools/convert_dcp_to_bf16.py outputs/my-run/checkpoints/step_10

# load and write up to four decoder layers concurrently on CPU
uv run python tools/convert_dcp_to_bf16.py outputs/my-run/checkpoints/step_10 --workers 4
```

The export tools run a model's or tokenizer's custom code (`auto_map` in its config) only with `--trust-remote-code`: exporting a run whose config sets `trust_remote_code` without the flag fails and asks for it, so an export runs no code from the checkpoint unless asked.

N-gram tables are read one stored DCP chunk at a time (one per training rank) and written as their HF table shards. `--workers` bounds how many decoder layers or tables are in flight; peak host memory is each in-flight decoder layer with its conversion buffers, plus, for each in-flight table, about twice its largest DCP storage chunk in the stored dtype (PyTorch holds the raw bytes while decoding a chunk).

The export is staged in a hidden directory next to the output directory and renamed into place when complete, so the output's parent must be writable, a mount point cannot itself be the output directory, and replacing an existing export needs disk for both until the old one is removed. A failed or interrupted publish restores the previous export. An existing non-empty directory other than the default export dir is only replaced with `--overwrite`.

The exported directory loads directly into `uv run inference --vllm.model <dir>` or any HF consumer. Quantize it to blockwise FP8 (DeepSeek/GLM format, loads natively in vLLM) with `tools/convert_bf16_to_fp8.py <dir>`, or go straight from the checkpoint with `tools/convert_dcp_to_fp8.py <ckpt_dir>` (streams decoder layers on CPU and writes only `<ckpt_dir>/weights-FP8`, with no intermediate BF16 export; `--workers` controls concurrency, and `--device cuda` enables GPU quantization instead of the default CPU); dequantize an fp8-only release (e.g. GLM-5-FP8) for training with `tools/convert_fp8_to_bf16.py <dir>`.

## Observability

### Config Files

Each launch writes its command, input TOML, and resolved JSON files to
`<run_dir>/configs/attempt_<n>/`. Resumed runs keep the earlier configs.
`command.txt` uses shell-safe quoting.
`configs/latest` points to the current attempt.

### Log Files

The launcher tees every process's stdout/stderr into `<run_dir>/logs/attempt_<n>/` — every launch (fresh or resumed) gets its own numbered attempt directory, and `logs/latest` symlinks to the current one. The full layout (single-node runs skip the `node_*.log` and `router.log` files — there the router logs into `inference.log`):

```
<run_dir>/logs/latest/     # symlink -> attempt_<n>, one per launch
├── trainer.log                  # rank 0 only; symlink → trainer/node_0.log on multi-node
├── orchestrator.log             # single instance, single file
├── eval.log                     # `uv run eval` process, or the SFT online-eval process
├── inference.log                # symlink → inference/node_0.log on multi-node
├── trainer/
│   ├── node_*.log               # per-node trainer stdout (multi-node only)
│   └── torchrun/<rdzv>/attempt_0/<rank>/{stdout,stderr}.log   # per-rank
├── inference/
│   ├── node_*.log               # per-node inference stdout (multi-node only)
│   └── router.log               # the single global router (multi-node only)
└── envs/{train,eval}/<env_name>.log # source's worker pool (broker + worker processes)
```

Env logs are the first place to look for env-side errors (most user code lives there). Verbosity is controlled by `orchestrator.log.level`. For multi-rank trainer debugging, drop into `logs/latest/trainer/torchrun/<rdzv>/attempt_0/<rank>/{stdout,stderr}.log` — verbose and per-rank.

Live tailing from a single point (works on the head node for multi-node runs over a shared filesystem):

```bash
tail -F <run_dir>/logs/latest/{trainer,orchestrator,eval,inference}.log
tail -F <run_dir>/logs/latest/trainer/node_*.log   # multi-node only
tail -F <run_dir>/logs/latest/inference/router.log # multi-node only
```

### Dashboard

`uv run dashboard [output_dir ...]` (default `outputs/`) serves a local web dashboard at `http://localhost:7788` with six views per run: an overview (the W&B overview sections, read from the file monitor's `metrics.jsonl`), metrics (every key in that file, one pane each, with a regex filter), the resolved configs, a rollout trace viewer with per-token overlays (advantage, entropy, trainer/sampling mismatch, IPO stable mask, loss and content masks), merged component logs, and markdown reports from `<run>/reports/`. The trace viewer separates the transcript, the wall-clock timeline of physical prefix branches, a wall-clock terminal replay of model and tool activity, and a top-to-bottom semantic graph of labeled model-call relationships. Replay uses recorded model-call and message timestamps; because providers do not persist per-token timestamps, it reveals response text evenly across the measured call span and labels that cadence as inferred. Agent and context labels in the semantic graph show the latest and peak prompt lengths first, with cumulative token processing available below on hover and click. It only reads the run dirs, so it is safe to point at a live run; pass several output directories to track parallel experiments. A taken port automatically bumps to the next free one, so several dashboards coexist on one node.

A coding agent on the same machine can drive the open dashboard: `POST /api/view` with an on-disk address (`{"run", "tab", "step", "kind", "subset", "episode", "highlight": [...]}`) navigates every connected tab there and paints quote-anchored highlights in the trace viewer. Reports cite traces with `[^id]` markers whose JSON definitions carry the same address plus a verbatim quote; the dashboard re-checks each quote against the trace files and marks the citation verified or broken, so answers stay grounded in what is actually on disk. The `dashboard` skill documents the full contract.

## Monitors

Monitors receive the run's metrics and episodes. The file monitor is on by default; W&B and Prime are opt-in.

### File

The file monitor writes the run's metrics (`metrics.jsonl`) and trace stream under `<run_dir>/monitors/file/`, and feeds the local [dashboard](#dashboard). Turn it off with `--no-monitors.file`.

On a large run the traces dominate what the monitor writes. `--monitors.file.trace-sample 0.1` (`--orchestrator.monitors.file.trace-sample 0.1` in `rl`, where only the orchestrator logs episodes) keeps the traces (episodes, live traces, and the orchestrator's annotations) of one train group in ten, chosen by group id so each written group is complete; metrics and eval episodes are always written. `--no-monitors.file.live` (`--no-orchestrator.monitors.file.live` in `rl`) stops the live traces: one file per in-flight trace under `traces/live/`, appended on every turn, which feed the dashboard's live view. Episodes are then written once, when they finish, and the env worker pools stream only each rollout's progress to the orchestrator, not its messages.

### Weights & Biases

W&B is off by default:

```bash
uv run rl @ rl.toml --monitors.wandb                      # default project, random name
uv run rl @ rl.toml --monitors.wandb.project my-proj --monitors.wandb.name run-42
```

The trainer and orchestrator log into a **single shared W&B run**, so all metrics from both processes land in one place. Shared mode requires the W&B SDK ≥ 0.19.9 and a connection to the W&B server, so `rl` rejects `monitors.wandb.offline = true`.

prime-rl deliberately logs a **large number of metrics** for maximum observability: every rollout metric is emitted per subset (`all`/`effective`), per statistic (`mean`/`max`/`min`/`p10`/`p90`), and per environment alongside a cross-env aggregate, so a multi-env run can emit thousands of series. To keep that navigable, every training run (RL and SFT) gets an **auto-created `overview` saved view** curating the handful of metrics that matter into `train`, `eval`, `stability`, and `performance` sections (with per-env breakdowns). The view is created once per project and adapts to the run's environments; if a later run uses a different set of environments, a new versioned view (`overview-v2`, …) is created instead of overwriting the first.

### Prime

The Prime monitor is off by default. With `--monitors.prime`, an `rl` or `sft` run registers on the Prime Intellect platform (Prime Lab) and streams training metrics and episodes to the platform dashboard. The launcher prints the Prime run's link next to the local dashboard link (and the W&B run's, with `--monitors.wandb`) once the run registers:

```bash
uv run rl @ rl.toml --monitors.prime
uv run sft @ sft.toml --monitors.prime   # same flag on the SFT trainer
```

Or turn it on with a `[monitors.prime]` table, which can also name the Prime run:

```toml
[monitors.prime]
name = "my-experiment"
```

The process that supervises the launch registers the run before the components start, and every component logs to it. That is the `rl` or `sft` launcher, also inside a single-node SLURM job, or the run owner that wraps a multi-node SLURM job's step. The run's id is also the run identity (`PRL_RUN_ID`) and the W&B run id. On `rl` the orchestrator uploads the episodes and its metrics, and the trainer uploads its per-step metrics. A trainer started without the `rl` launcher has no Prime run to log to, so it fails with the monitor on. On `sft` the run carries the dataset-batched training fields (`max_steps`, `batch_size`, `seq_len`) and the trainer's per-step metrics and validation losses. Online evals log to the same run, like an `rl` run's: the online-eval process uploads its eval metrics and every eval episode. The components only flush their uploads; the process that registered the run finishes it once every component exited. A launch that fails marks the run failed, and so does a SLURM job that SLURM cancels or stops at its time limit.

The platform run needs `PRIME_API_KEY` (`prime login` or the env var) and a team (`PRIME_TEAM_ID`, or the team selected with `prime login`) enabled for external runs. Like the W&B monitor, an enabled monitor without a key, or one whose registration fails (no team, a team outside the allowlist), fails the launch: authenticate, select a team with `prime switch`, or leave the monitor off. `PRIME_RUNS_MODE=disabled` keeps the monitor configured but opens no platform run; `RUN_ID=<id>` attaches to an external run a launcher already created instead of registering a new one. Hosted runs log to their platform run without `--monitors.prime`: `RUN_ID`, or `PRIME_RUNS_EVAL_ID` for a hosted eval, turns the monitor on. `PRIME_RUNS_MODE=disabled` turns that off too. Currently internal-only.

## Rules of Thumb

- **Start small.** Run `dev/examples/reverse-text/rl.toml` end-to-end on 2 GPUs before scaling. If the smoke run finishes cleanly, your install is good.
- **Batch size ≥ 64.** Smaller batches give noisy gradient estimates and the trainer's overhead-per-step dominates throughput. 64 is the practical floor; 128–512 is the range for quick ablations; production RL often runs at 1024+.
- **Group size ≥ 8.** Bigger groups (`orchestrator.train.group_size`) make it more likely that a task produces a mix of high- and low-reward rollouts, which is what gives the trainer a usable signal — if all rollouts in a group succeed or all fail, the within-group advantage collapses to zero and the trainer learns nothing from that task. Bigger groups also tighten advantage normalization. 8 is the floor; 16–32 is common.
- **Runs never share a directory.** Every launch writes to its own run directory `<output_dir>/<run_name>`, auto-named `<envs>--<model>--<short-id>` by default. Name runs you want to find again or resume with `--run.name <name>`; re-using a name blocks unless you resume or pass `--clean`.
- **Use `--dry-run` before SLURM.** Validators (e.g. CP needs flash-attention) fail fast in dry-run and slow in queue.
