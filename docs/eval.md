# Eval

This page covers `uv run eval` — evaluating a model in one or more environments. For the online evals of a training run, see [Training](training.md#online-evals).

> **AI agents working in this repo:** the equivalent runbook is at [`skills/eval/SKILL.md`](https://github.com/PrimeIntellect-ai/prime-rl/blob/main/skills/eval/SKILL.md).

## Table of Contents

- [Launch](#launch)
- [Configuration](#configuration)
- [Live Concurrency](#live-concurrency)
- [Resume](#resume)
- [Monitors](#monitors)
  - [File](#file)
  - [Prime](#prime)
- [Metrics](#metrics)

`uv run eval` runs one epoch of every configured source and exits. It reuses the orchestrator's eval pipeline: env worker pools are spawned per source, episodes are admitted under the concurrency controller, and every episode streams into the run's trace stream and metrics.

## Launch

By default the model is served by Prime Inference; authenticate with `PRIME_API_KEY` or `prime login`:

```bash
uv run eval gsm8k -n 32 -r 4 -c 8                                   # Prime Inference
uv run eval @ dev/eval/single-turn.toml                   # the same shape as a TOML
```

The default endpoint comes from `PRIME_INFERENCE_URL`, then the Prime CLI's `inference_url`, then the standard Prime Inference URL. An explicit `client.base_url` wins. API keys and environment-backed headers are resolved when clients are built; Prime CLI credential and team fallbacks apply only to Prime Inference hosts.

To evaluate a model you serve yourself, start a `uv run inference` vLLM server (or any OpenAI-compatible API) and point the client at it:

```bash
uv run inference --vllm.model Qwen/Qwen3-4B
uv run eval gsm8k -n 32 -r 4 -m Qwen/Qwen3-4B --client.base_url http://localhost:8000/v1
```

Single-source shorthands: `<taskset-id>` names the run's only source, `--env.<field> <value>` sets a field of that source's env block (`--env.agent.harness.id bash`, `--env.taskset.tasks '["fix-git"]'`), `-n`/`-s`/`-r` set `select.limit`/`select.shuffle`/`group_size`, `-m` the model, and `-c N` pins the concurrency band (`concurrency.min_inflight = max_inflight = N`). `<taskset-id>` cannot be combined with a TOML that defines `[[source]]` blocks; next to one, `--env.<field>` sets the shared [env block](#configuration) instead. `uv run eval -h` lists them.

Against a local vLLM deployment, set `min_inflight < max_inflight` in `[concurrency]` to dynamically adjust the number of concurrent episodes for maximum throughput. An external API exposes no vLLM `/metrics` to adapt to, so pin the concurrency there (`-c N`, i.e. `min_inflight = max_inflight`).

Against a `uv run inference` deployment, the controller reads each engine's metrics and role through the [router](inference.md#router) at `client.base_url`, so it reads prefill and decode engines apart on its own.

## Configuration

Multi-source runs use a TOML (`EvalConfig` in `packages/prime-rl-configs/src/prime_rl/configs/entrypoints/eval.py`). The eval block is flattened to the top level — `[[source]]`, `[client]`, `[concurrency]`, `[sampling]`, `[select]`, `group_size` — and each source takes the same `env` block as `[[orchestrator.eval.source]]`:

```toml
model = "Qwen/Qwen3-4B"
group_size = 4

[select]             # every source inherits these
limit = 32

[client]
base_url = "http://localhost:8000/v1"

[concurrency]        # adaptive against a local vLLM deployment
min_inflight = 8
max_inflight = 256

[sampling]
max_completion_tokens = 2048

[env]                # every source inherits these
timeout.episode = 7200
retries.max_retries = 3

[[source]]
env.taskset.id = "gsm8k"
env.agent.harness.id = "bash"

[[source]]
env.taskset.id = "aime25"
env.agent.harness.id = "null"
env.agent.runtime.type = "subprocess"
select.include.idx = ["0:30"]
```

Per-source `group_size` and `sampling` override the top-level defaults. The top-level `[env]` block holds the env knobs that every source inherits (see [Environments](configuration.md#environments)); a source's own `env` values win.

Each field a source sets in its `select` overrides the same field of the top-level `[select]`. `select` picks which tasks of the taskset run: `include`/`exclude` by task `idx`/`ids`/`keys`/`names`, then `shuffle`, `skip` and `limit`. For long lists, `include.files` and `exclude.files` read the entries from newline-delimited text files (`select.exclude.files.keys = "broken_keys.txt"`) (see verifiers' [Selecting tasks](https://github.com/PrimeIntellect-ai/verifiers/blob/main/docs/tasksets.md#selecting-tasks)). Train sources take the same `select`.

Every source's env worker pool is spawned by the eval process unless the source sets `serve.address`, in which case the pool is externally managed. Each pool binds a fixed port: `env_worker_pool_port` (7400) for the first source, then the next ports. To run two evals on one host, give the second one another range, e.g. `--env-worker-pool-port 7500`.

For a long evaluation with a few rollouts left, [elastic worker pools](training.md#env-worker-pools)
release idle processes after three minutes by default. Set `serve.pool.idle_timeout_s` under
`[[source]]` to change the delay or use `0` to disable retirement. Running rollouts keep their workers.

## Live Concurrency

With `--control`, a running eval serves a small API on port 8040 to read and change its episode concurrency, so a shared endpoint's capacity can move between evals without restarting them. `PUT` pins the cap at `target`, outside the configured band too, and `null` hands it back to the adaptive controller. Lowering it cancels nothing: new episodes wait until enough running ones finish. When `PRIME_RL_ADMIN_TOKEN` is set, every request must carry it in the `X-Prime-Admin-Token` header ([Admin Routes](inference.md#admin-routes)).

```bash
uv run eval @ eval.toml -c 2000 --control

curl localhost:8040/v1/concurrency
# {"target": null, "cap": 2000, "inflight": 2000}
curl -X PUT localhost:8040/v1/concurrency -H 'content-type: application/json' -d '{"target": 1500}'
# {"target": 1500, "cap": 1500, "inflight": 2000}
```

## Resume

An interrupted run resumes from its trace stream. Relaunch with the same `--run.name` and `--resume`: saved episodes with `episode.ok` rejoin the epoch as if they had just arrived (stream, metrics and platform upload cover the whole epoch), and only the rollouts still owed run. Failed episodes and the ones the interruption cut off run again. Saved records that fail schema validation stop the resume before the current stream is archived.

```bash
uv run eval @ eval.toml --run.name my-eval
# <interrupted>
uv run eval @ eval.toml --run.name my-eval --resume
```

The previous attempt's `monitors/file` is kept as `monitors/file.attempt_N`; the resumed attempt writes a fresh one. Nothing is deleted, and a resume reads every attempt's stream.

A landed episode counts toward a selected task in the same source when their content hashes (`task.hash`) match. A task whose content changes runs again even if its public `task.key` stays the same. Each selected occurrence keeps up to `group_size` matching episodes, and only its missing rollouts run. Each selected occurrence owns a separate group containing its restored and new rollouts, even when the same task is selected more than once, so pass@k and the dashboard see one group per selected occurrence.

Every attempt's saved resolved config must match the current config exactly, except for `resume`, before its episodes are reused. This includes operational settings such as logging and concurrency, source order, and shared defaults. Missing snapshots or config differences stop the resume before the trace stream is rotated; mismatches list the differing top-level fields. Use a fresh run name or `--clean` without `--resume` to start over.

To intentionally reuse episodes despite changed settings or missing snapshots, pass `--resume.skip-checks` (or set `skip_checks = true` in a `[resume]` TOML section). This enables resume and bypasses compatibility checks for every attempt; restored and new episodes may therefore come from different experiment settings. A bare `--resume` or empty `[resume]` section keeps the checks enabled.

Resume validates saved records before moving the current trace directory. It keeps each accepted episode’s ID, source, task hash and file location while matching tasks. The evaluator rereads the matched episodes in bounded windows for reporting. Keep the archived chunks available and unchanged until the run finishes.

## Monitors

Monitors receive the run's metrics and episodes through one abstraction. The file monitor is on by default; `--monitors.wandb` logs the run to Weights & Biases, and `--monitors.prime` streams it to the Prime platform.

### File

The file monitor writes the run's metrics and trace stream under `output_dir / run.name / monitors/file/` and feeds the local [dashboard](training.md#dashboard). Env worker pools stream every rollout to the eval process as it happens: the trace's header when it is minted, then one delta per committed turn (the new messages and the model call behind them), per phase change (boot, setup, agent, finalize, scoring), and a preview of each model request's uncommitted messages, so a tool result shows the moment the model is asked about it rather than with the reply. The file monitor appends those deltas to `monitors/file/traces/live/<trace_id>.jsonl` and deletes the file when the episode lands in the finished trace stream, so that directory is exactly the live set and finished traces stay where they always were. The dashboard's traces tab shows live rollouts in the episode table itself: a pulsing dot in the `#` cell marks the row, a phase badge says where the rollout is (boot, setup, running, finalize, scoring), the `dispatched → arrived` column shows the dispatch time with the elapsed time in brackets, and the turn, token and branch counts grow as deltas land. The status filter toggles live and completed rows, and a live row opens in the trace viewer, which follows the rollout turn by turn (the transcript stays pinned to the newest turn until you scroll up; folded entries stay folded; the pending messages of the request in flight render dimmed with an `awaiting model` chip). The table and an open live trace poll once a second and transfer nothing while the rollout is unchanged. The progress line in `eval.log` counts the live rollouts by phase (`2 inflight episodes ... - boot 1 · running 1`). Read a live trace from a shell with `uv run python -m prime_rl.monitors.file.traces <run_dir> [<trace_id>]`. The same stream exists for RL runs, covering train and online-eval rollouts alike.

The dashboard's overview tab reads the trace stream directly. It shows one env at a time; the filter menu picks the env and whether errored episodes join the distributions. A block bar has one cell per expected episode: landed episodes (errored ones in red; click one to open it), live rollouts as pulsing outlines (click one to follow it), and the rest empty, with the percentage beside it. The expected count is what the eval runner wrote to `monitors/file/plan.json` when it counted the epoch's tasks. Below the bar, a summary row gives the headline numbers: avg@k and pass@k, the error and truncation rates (yellow past 10%, red past 50%), mean turns and branches in one tile, mean episode time and tokens, and the total cost when the run has costs; hover a tile for its distribution. The env's own rewards and metrics follow, a beeswarm pane each, resizable like the training charts. The usage section is one pane splitting each episode's tokens into input and output, and the timing section is the same pane over the phases of a rollout (boot, setup, model, harness, finalize, scoring, and `other` for wall time no phase accounts for): an icicle bar shows the mean split, one strip per episode below shows the split per rollout, and a legend sits above. Hovering a phase highlights it across the pane; the strips show 40 episodes by default and all of them on `show all`. A metric every episode shares appears as a chip instead of a pane, and a metric with only a few distinct values, such as a binary reward, as a counted dot plot with the count and share of each value. Every dot is an episode (or a task): hover it for its value and click it to open the trace; hover the pane's background for the summary (min, p10, median, p90, max), with a faint boxplot behind the dots. Errored episodes stay out of the distributions until the filter includes them, where they read red. The metrics tab charts every key of the run's `metrics.jsonl`: the epoch's `eval/<env>/…` summaries and the time-keyed `inference/` and `concurrency/` rows the runner samples while the epoch is in flight.

Large live updates keep their encoded frames until the file monitor writes them. Evaluator clients share a 32 MiB budget for these frames. Large bursts can spill to temporary files under `TMPDIR`. Keep space available for slow preview writes. If staging fails, the frames remain in memory and the runner logs a warning.

### Prime

With `--monitors.prime`, each source's epoch streams as an evaluation on the Prime platform. The launcher prints each evaluation's link next to the local dashboard link (and the W&B run's, with `--monitors.wandb`) once the evaluation opens. The monitor needs `PRIME_API_KEY` (`prime login` or the env var); without one, the eval fails at launch and says so:

```bash
uv run eval gsm8k -n 32 -r 4 -c 8 --monitors.prime
```

The monitor opens one Prime evaluation per env when its epoch starts, streams every episode to it as it lands, and closes it with the epoch's aggregates. The run leaves its Prime identity in `monitors/prime/run.json` (one entry per evaluation), and the dashboard's top bar shows a `View on Prime` link from the moment the evaluation opens: a direct link for a training run or a single evaluation, a menu when a run has several.

Pending Prime uploads share a 64 MiB budget for serialized eval records. If an incoming batch would exceed the budget, the monitor stages that batch in temporary files under `TMPDIR`. A stalled uploader can require additional disk space. If staging fails, the monitor logs a warning and keeps the batch in memory.

## Metrics

Eval metrics mirror the training rollout hierarchy under the `eval/<env>` scope:

| Metric | Reading |
|---|---|
| `eval/<env>/all/<agent>/reward/mean` | mean reward over the epoch |
| `eval/<env>/all/<agent>/is_truncated/mean` | share of rollouts cut by the length limit |
| `eval/<env>/all/<agent>/is_timeout/mean` | share of rollouts stopped by a stage deadline (`<stage>_timeout`) |
| `eval/<env>/all/<agent>/has_error/mean` | share of rollouts that raised |
| `eval/<env>/all/seq_len/mean` | mean episode length in tokens |

Task-specific env metrics (e.g. `correct_answer`, `format`) appear under the same prefix. The console summary line per source (`Evaluated <env> ... Reward 0.8125`) reports the epoch mean.
