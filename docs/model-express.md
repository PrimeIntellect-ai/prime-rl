# ModelExpress

`[weight_broadcast] type = "modelexpress"` sends full FSDP weight updates from the trainer to vLLM through [ModelExpress](https://github.com/ai-dynamo/modelexpress) (MX). Inference GPUs pull their shards over RDMA (NIXL) from a host snapshot of the trainer shards, so the trainer does not run a collective with inference.

## Setup

With the repository lockfile, the `inference` extra installs the [MX client with pinned host staging](https://github.com/hallerite/modelexpress/commit/f3d966cb7c5f2d94f1511ca4e9e8e3e1b17eb069) and `modelexpress-server==0.8.0`. The server package puts the server and Valkey, its Redis-compatible state store, into the environment's `bin/`.

`uv run rl`, and `uv run sft` with online evals, start a run-scoped server and Valkey (logs under `logs/modelexpress/`). Multi-node SLURM jobs start them on the trainer head node. To use an existing server instead, set `slurm.launch_modelexpress = false` and configure `weight_broadcast.host` and `weight_broadcast.port`.

## Config

```toml
[weight_broadcast]
type = "modelexpress"
staging_buffer_bytes = 4294967296  # bounded staging; omit to stage the full update
staging_buffers_count = 2          # overlap the next read with the current install
```

- `staging_mode`: `COPY_TO_HOST` (default) snapshots trainer shards into host memory. `COPY_TO_DEVICE` uses extra GPU memory. `IN_PLACE` copies nothing, but requires the trainer tensors to stay unchanged and already have the transfer dtype until inference has installed them.
- `metadata_port` (default 5655): base port of the trainer's NIXL metadata listener. Each trainer GPU listens on this port plus its local device id.
- `staging_buffer_bytes` × `staging_buffers_count` bounds the extra receiver memory per inference GPU. Without it, each GPU stages a full copy of its shard, which can OOM at high `gpu_memory_utilization`.

## Behavior

- The trainer and inference layouts need not match. Each trainer rank publishes the region of each tensor it holds and each inference worker reads the slices its weight loaders take, so trainer FSDP, HSDP (`dp_replicate`), expert parallelism (`ep`, also below the FSDP size and with uneven shards) and context parallelism (`cp`) combine with tensor, data and expert parallelism in vLLM.
- Each inference worker registers with MX under an id it derives itself, from the run's session, its GPU's UUID, its process id and a random nonce (containers that share a GPU can reuse process ids). The orchestrator sends every engine the same initialization and needs no knowledge of the inference layout: data-parallel engines, external-LB servers, P/D roles and replicas of any size each get their own ids.
- The first update is slower while MX plans the transfer; later updates reuse the plan.
- Inference is paused only after the trainer has published the version. A failed update leaves inference paused; restart the trainer and inference together, since there is no rollback.
- With `rollout_transport.retain`, the trainer can restart on its own. It resumes from its newest complete checkpoint, does not publish again the versions inference already installed, and publishes the next ones from a new mesh, which inference re-plans for. If the trainer dies during an update, the orchestrator waits for the restarted trainer to offer that version again and installs the new offer.
- Trainer rank 0 and the orchestrator (in SFT, the online-eval process) must share the broadcast directory, which holds only rendezvous markers, not weights.
- MX transfers floating-point tensors only. Integer tensors are lookup tables that training never changes, such as DeepSeek-V4's hash-routing table `tid2eid`: inference keeps the values it loaded from the checkpoint.
- P/D deployments update like the other transports: prefill and decode GPUs form one transfer group. Each update pauses the prefill engines first, since a prefill engine's pause waits until decode has pulled the KV it holds, then the decode engines, installs the version on all of them and resumes them.
- With Dynamo (`[orchestrator.model.client.dynamo]`), the orchestrator discovers the Dynamo workers before every update instead of using a fixed endpoint list. Each update initializes ModelExpress on every worker that does not run it yet, such as a worker that joined or whose engine restarted, and drops workers that left. A worker that joins between updates serves its launch weights until the next update. Each worker must load the ModelExpress extension, `--worker-extension-cls prime_rl.inference.vllm.worker.modelexpress.ModelExpressWeightUpdateWorker`.
- With speculative decoding, MX updates the target model and the draft keeps its own weights; a drafter that shares the target's embedding or LM head reads the updated ones. A draft swap (`[orchestrator.speculative_decoding] draft`, changed live) loads from disk at the next update, after the target is installed and before inference resumes.

## Engines that pull their weights

With `pull = true`, the engines move themselves onto each version the trainer publishes, instead of the orchestrator pausing every engine and pushing each update:

```toml
[weight_broadcast]
type = "modelexpress"
pull = true
```

- Each inference server polls the MX server for the newest version published after the one it serves, and skips the versions in between. While it serves, every worker stages that version on a background thread. Once all have, the server pauses its engines at the next step with the running requests kept, installs the version, labels the tokens sampled from then on with its step (`weight_versions` on every response) and resumes. A request that runs across a switch keeps its KV cache and samples its later tokens with the new version, which its labels record.
- The first version of a trainer stages while the engines are paused: that stage records on the live model how the trainer's tensors map onto the engine's. Later versions of the same trainer stage while serving.
- A new trainer, such as one resumed from a checkpoint, publishes under the same name, and the engines follow it back to its lower step: they take the newest version by publication order. Before they read its first version, they connect to MX afresh, since a worker that read from a trainer that has since gone cannot read from its successor.
- Versions go under `<model>@<run name>` (`weight_broadcast.model_name`), so the engines follow only this run's trainer, a new trainer retires only this run's earlier versions, and runs that share an MX server stay apart.
- Staging while serving needs memory for it. Without `staging_buffer_bytes`, each GPU holds one more copy of its weights, and the reads overlap serving, so the pause only installs. With bounded staging, staging while serving only plans the transfer and the bytes move during the pause, as with push.
- On several nodes every DP rank is its own server. The ranks of an expert-parallel DP group share every forward pass, so the group's first rank pulls for all of them, through their admin routes (`/modelexpress/stage`, `/modelexpress/apply`, `/pause`, `/resume`), and gets the admin token for it. vLLM's data-parallel pause stops every rank of the group at the same step, so no forward pass mixes versions. Groups switch independently, each as soon as it is ready.
- The trainer publishes each version and goes on. It holds one version: before it publishes the next, it stops new reads of the previous one and waits only for the reads already in flight. Trainer host memory stays at one copy of the weights. With `staging_mode = "IN_PLACE"` the engines read the live weights, so the trainer does this before its optimizer step changes them instead. At the end of training it keeps the last version until the engines serve it.
- The orchestrator only reads the version each engine serves (`GET /weight_version`), for its dispatch gate, the startup sync and the final evals. It keeps dispatching across a switch. With `strict_staleness`, it drops the train groups that can no longer train once a version is published.
- A failed stage leaves the live weights untouched: the engines keep serving and retry with the newest version. A failed install may leave them partly written, so the engines stay paused and install the newest version from scratch until one succeeds; past `weight_broadcast.timeout` the server exits. It also exits when pulling has failed for longer than `weight_broadcast.timeout`, and at once on an error that every retry repeats, such as staging buffers smaller than a tensor the trainer publishes (`IncompleteRefit`). It exits in error, so the run fails.
- Draft swaps: the orchestrator asks the engines for the configured draft (`/weight_pull/draft`), and each loads it in the pause of its next switch, after the target, as push does at its update. A draft an engine fails to load is restored and reverted in the config.
- Rollout checkpoints: nothing waits at a publish, so a step's rollouts are saved once the step ships, and the next batch ships once the pipeline is recorded. No saved token is newer than the step's policy, which the trainer resuming from it holds.
- SFT online evals: the trainer never waits for the evals. The evals process holds every engine on the version it evaluates (`/weight_pull/hold`) for the epoch, so no epoch mixes versions; a version the engines left before its evals could start is skipped.
- Dynamo: Dynamo workers do not run prime-rl's server, so the orchestrator runs a puller for each worker it discovers, through the worker's admin routes. Workers that join get one, and a worker whose engine restarted installs the newest version afresh.
- A standalone `inference` deployment pulls too. On several nodes its launcher has the first rank of each expert-parallel DP group (in a P/D role or not) pull for the group, from the ModelExpress server of `weight_broadcast.host`.

## Elastic inference on Kubernetes

The [reverse-text smoke config](../dev/setup/elastic-mx.toml) runs 130 steps with a four-GPU trainer and an initial four-GPU replica. Use a PrimeRun operator that launches independent inference Deployments. Each pod hosts a whole data-parallel group. For example, allocate four GPUs to the pod and use four data-parallel ranks with one GPU each.

```toml
[weight_broadcast]
type = "modelexpress"
pull = true
elastic = true

[inference.vllm]
data_parallel_size = 4
tensor_parallel_size = 1

[rollout_transport]
retain = true

[ckpt]
interval = 5
keep_last = 2

[trainer.ckpt]
async_save = true
```

To run the smoke with separate prefill and decode, replace the smoke file's final `[deployment]` table with the following table. Give the PrimeRun one four-GPU trainer and two four-GPU inference pods. The operator resolves the top-level deployment from those sizes.

```toml
[inference.deployment]
type = "disaggregated"
gpus_per_node = 4
num_prefill_replicas = 1
num_decode_replicas = 1
```

The orchestrator uses only the router URL. The router reads `PRL_INFERENCE_POOLS` as `inference=<service>:8000` or `prefill=<service>:8100,decode=<service>:8200`. Each headless Service resolves to the ready pods of its role. The router admits a pod after its first pull reaches the last reported policy floor. It warms a new routing process when membership changes and lets the previous process finish active HTTP requests. A change can invalidate session affinity.

`GET /weight_version` on the router reports the lowest admitted policy version and replica counts by role. If a required pool is empty the version is null. Generation waits for capacity up to the router timeout. `GET /pool_metrics` supplies metrics under opaque worker IDs. The operator runs `python -m prime_rl.inference.vllm.switch_gate PORT` before terminating an engine to finish a weight read and prevent another during the drain.

Use the vLLM router and a separate ModelExpress server per run. A pool can span nodes. Each routable replica must fit its full parallel group in one pod so that it can load, switch policy and leave as a unit. Prefill and decode can run on different nodes and scale independently. A single expert-parallel group spanning multiple pods needs a coordinated launch and weight switch across ranks. Elastic routing does not support such groups, Dynamo or live draft swaps.

The adaptive concurrency controller uses complete router metrics snapshots. It reduces admissions when decode or prefill capacity shrinks and lets existing requests drain. New decode capacity raises the limit by up to 50% at once. The controller learns throughput again after a membership change. An empty required pool suspends new admissions even with a manual target. A failed scrape leaves the limit alone.

### Independent recovery

With elastic pull, retained rollouts and shared persistent storage, a replacement trainer replays steps since its latest completed checkpoint. Before offering each batch the orchestrator saves the sampler, progress and live config alongside it. A replacement orchestrator finishes any durable handoff, waits for the corresponding policy and continues at the next step. Open groups can run again. The trainer retries outstanding requests. Keep the environment servers and their sample payloads available during recovery. Retention adds a state write per step and uses disk space until a trainer checkpoint covers the batch.

### Pinned host staging

The locked ModelExpress client supports `staging_host_bytes`. Build the inference image from the lockfile. Each GPU needs enough pinned host memory to stage a full version of its weights, plus GPU buffers that each fit the largest individual write. The engine can receive subsequent versions while serving and pause for local installation. For the 0.6B smoke, use these settings under `[weight_broadcast]`.

```toml
staging_host_bytes = 2147483648
staging_buffer_bytes = 536870912
staging_buffers_count = 2
```

This reserves 8 GiB of pinned host memory per four-GPU replica and 1 GiB of staging buffers on each GPU.

## Limitations

LoRA requires `model.lora.merge_for_inference = true` and a copying `staging_mode`. Frozen n-gram tables (`model.freeze_engram_tables`, required by DeepSeek-V4.1) are rejected at config validation: the trainer leaves them out of every update, but an MX refit must write every vLLM parameter. Pipeline parallelism is untested.
