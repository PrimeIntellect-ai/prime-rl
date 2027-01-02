# Inference

This page covers the inference configuration and the supported features/deployment shapes. It covers how to scale the inference server from a single GPU to 1000s of GPUs that run agentic workloads at the speed of light with all the bells and whistles configured.

## Table of Contents

- [Overview](#overview)
- [Single-Node](#single-node)
- [Multi-Node](#multi-node)
    - [Multi-replica](#multi-replica)
    - [Wide-EP](#wide-ep)
- [P/D Disaggregation](#pd-disaggregation)
- [Router](#router)
    - [Routing](#routing)
    - [P/D turns](#pd-turns)
    - [Admin fan-out](#admin-fan-out)
    - [Routes](#routes)
- [Admin Routes](#admin-routes)
- [External Engines](#external-engines)
- [Adaptive Concurrency](#adaptive-concurrency)
- [Advanced Configuration](#advanced-configuration)
    - [KV Cache Offload](#kv-cache-offload)
    - [HiSparse](#hisparse)
    - [Speculative Decoding](#speculative-decoding)
    - [Optimized P/D disaggregation deployment](#optimized-pd-disaggregation-deployment)
    - [Other vLLM features](#other-vllm-features)
    - [Router Replay](#router-replay)


## Overview

`prime-rl` chooses to use `vLLM` as the inference engine. We aim to stay up-to-date with the latest vLLM features, being at-most 1 version behind the latest stable release. This allows us to use the latest features from vLLM as soon as they are released - such as router replay, CPU KV cache offload, and more.

We support 3 distinct deployment shapes:
- [Single-Node](#single-node) - Runs the inference server on a single node. Useful for debugging, small scale experiments or smaller models. The default deployment shape.
- [Multi-Node](#multi-node) - Runs the inference server on multiple nodes. Useful for large scale experiments or larger models, where latency is not a concern - i.e. single turn inference, long context inference, etc.
- [Disaggregated](#pd-disaggregation) - Runs the inference server on multiple nodes, but disaggregates the prefill and decode stages. Useful for large scale experiments or larger models, where latency is a concern and multi-node deployment creates very high E2E rollout latency, such as agentic workflows.

Most of the features are supported for all deployment shapes, with few exceptions. These exceptions are rejected on validation.

Every deployment shape has the same client-facing layout: a single global router listens on `inference.server.port` and fronts all vLLM engines, which listen on `inference.backend_port` (+ rank offset). Clients always talk to one URL, regardless of how many engines run behind it.

You can select the deployment shape with `InferenceDeploymentConfig` in your config file. This is a config-field that allows you to set the deployment shape and topology knobs such as `num_nodes`, `num_prefill_replicas` and `num_decode_replicas`.

```toml
[inference.deployment]
type = "single_node" # or "multi_node" or "disaggregated"
```

To configure the inference server, you can use the `InferenceConfig` field. This is a config-field that allows you to set the inference server-specific knobs. Most of these are supported for all deployment shapes, with few exceptions. These exceptions are rejected on validation.

```toml
[inference.vllm]
model = "PrimeIntellect/INTELLECT-3"
...
```

We will now walk through the supported features and deployment shapes in detail, starting with the single-node deployment.

## Single-Node

The single-node deployment is the default deployment shape. It runs the inference server on a single node. It is useful for debugging, small scale experiments or smaller models. You can configure the single-node deployment with the `SingleNodeInferenceDeploymentConfig` config-field.

```toml
[inference.deployment]
type = "single_node"
```

The launcher starts the [router](#router) on `inference.server.port` (default `8000`) fronting the vLLM engine on `inference.backend_port` (default `server.port + 100`, i.e. `8100`). Clients connect to the router URL. The orchestrator also sends its admin operations (weight updates, pause, resume) to the router, which fans them out to the engine. The orchestrator derives the router URL at start from the run's hosts (`PRL_HOSTS`). A run with `[inference]` rejects a hand-set `orchestrator.model.client.base_url`; set it only for a server that the run does not start.

This deployment shape runs the inference server on a single node, if configured with NVLink enabled, it allows you more freedom in terms of parallelism configurations.

```toml
[inference.vllm]
enable_expert_parallel = true # defaults to False
tensor_parallel_size = 2
data_parallel_size = 4

[inference.deployment]
type = "single_node"
```

We reccomend choosing your parallelism based on the expected throughput and latency requirements. High `dp` might create high latency, however it will also give you the highest throughput. This is a tradeoff you need to make based on your use case and required concurrency (see [Adaptive Concurrency](#adaptive-concurrency)). Setting `tp` to a higher value will usually give you lower latency, but the inference server also will become saturated faster with lower number of requests.

Another thing to consider, is the memory usage. You need to make sure that the model will fit into the available GPU memory. We will not go into the details on how to do this in this document. Related thing to consider, is the space for the KV cache. This will heavily affect the amount of requests your inference server can handle. You want to shard your model, either using `inference.vllm.enable_expert_parallel` or `inference.vllm.tensor_parallel_size` to maximize the available GPU memory.

You can also increase the available KV cache memory by enabling `inference.kv_cache_offload`. More details in the [Advanced Configuration](#advanced-configuration) section.


## Multi-Node

This deployment shape branches into 2 sub-shapes:

- [Multi-replica](#multi-replica) - Runs the inference server on multiple nodes, but each node runs an independent vLLM replica. You can think of this as a for-loop over single-node deployments.
- [Wide-EP](#wide-ep) - This option is gated behind `inference.vllm.enable_expert_parallel = true`. It allows you to run the inference server on multiple nodes, allowing you to use multi-node expert parallelism. This is a more advanced feature that is suitable for high-throughput, high-concurrency workloads.

### Multi-replica

This deployment shape runs the inference server on multiple nodes, but each node runs an independent vLLM replica.
Parallelism configuration is the same as the single-node deployment. The shape is defined by setting `inference.deployment.type = "multi_node"` and `inference.deployment.num_nodes` to the number of nodes you want to run the inference server on.

```toml
[inference.deployment]
type = "multi_node"
num_nodes = 2

[inference.vllm]
model = "PrimeIntellect/INTELLECT-3"
tensor_parallel_size = 2
data_parallel_size = 4
```

This configuration will run 2 independent vLLM replicas, each with `tensor_parallel_size=2` and `data_parallel_size=4`. Routing is handled by a single global router running on the first inference node, fronting the per-rank endpoints of all replicas. You can read more about routing in the [router](#router) section.

### Wide-EP

For huge, 200B+ scale models, you might want to use multi-node expert parallelism to maximize the KV-cache space. This deployment shape is defined by setting `inference.deployment.type = "multi_node"` and `inference.vllm.enable_expert_parallel = true`.

```toml
[inference.deployment]
type = "multi_node"
num_nodes = 2

[inference.vllm]
model = "PrimeIntellect/INTELLECT-3"
enable_expert_parallel = true
tensor_parallel_size = 2
data_parallel_size = 8
```

This configuration will run 2 vLLM processes, each with `data_parallel_size_local = 4` and `tensor_parallel_size = 2` and expert parallelism spanning 2 nodes. The requests are again routed to these processes via the router. In multi-node `rl`, `sft` and `pretrain` runs, `[inference.deployment]` sets the per-replica node count (default `1` if omitted), while `[deployment]` `num_infer_nodes` sets the total inference nodes — so multi-node EP in these runs requires setting `[inference.deployment]` with `type = "multi_node"` and `num_nodes = 2` (and `deployment.num_infer_nodes` to a multiple of `2`).

A standalone `inference` job runs `deployment.num_replicas` replicas of `deployment.num_nodes` nodes. For example, two EP-8 engines on two nodes behind one router:

```toml
[deployment]
type = "multi_node"
num_nodes = 1     # nodes of one engine
num_replicas = 2  # the job runs on num_nodes * num_replicas nodes

[vllm]
enable_expert_parallel = true
```

## P/D Disaggregation

This is the most advanced deployment shape. It allows you to disaggregate the prefill and decode stages, with KV cache flowing between them. This is useful for large scale deployments, where there are high requirements on latency, such as agentic workflows spanning 100s of turns.

This deployment shape is defined by setting `inference.deployment.type = "disaggregated"` and choosing how many nodes each prefill and decode replica spans.

```toml
[inference.deployment]
type = "disaggregated"
prefill_nodes_per_replica = 2
decode_nodes_per_replica = 2
```

Each node runs one vLLM server per data parallel rank, and the router balances them. For a MoE model, set `inference.vllm.enable_expert_parallel = true` to put the ranks of each prefill or decode replica in one expert parallel group (wide-EP). Without it, each rank runs as an independent engine, which is the only option for a dense model.

Sometimes, you may want to run multiple independent vLLM instances within the prefill and decode stages. You can do this by setting `inference.deployment.num_prefill_replicas` and `inference.deployment.num_decode_replicas` to the number of role replicas you want to run.

```toml
[inference.deployment]
type = "disaggregated"
prefill_nodes_per_replica = 2
num_prefill_replicas = 2
decode_nodes_per_replica = 2
num_decode_replicas = 1
```

Now each prefill replica spans 2 nodes and each decode replica spans 2 nodes. With 2 prefill replicas and 1 decode replica, one inference island spans 6 nodes.

For RL runs, set `deployment.num_infer_nodes` to the total number of inference nodes (a multiple of the 6-node inference island). If you omit it, `deployment.num_infer_nodes` is inferred from the nested inference deployment (one island).

```toml
[deployment] # this is a top-level RL deployment, not inference.deployment!!
type = "multi_node"
num_train_nodes = 4
num_infer_nodes = 18
```

This will run 3 inference islands, each running on 6 nodes (18 inference nodes total), fronted by the single global router.


## Router

Every deployment fronts its vLLM engines with one global router, `prl-router`. It listens on `inference.server.port` and is the only URL that clients and the orchestrator connect to. Nothing else needs the engine addresses.

`prl-router` is a small Rust binary in `packages/prl-router`. `uv sync` installs it from a prebuilt wheel into the environment. `uv run router` runs the binary from `$PRL_ROUTER_BIN`, else the environment's `prl-router`, else `prl-router` on the `PATH`.

The router has no settings of its own. The launcher derives its command line from the deployment. It runs one worker thread per core.

The router needs two open files per request in flight. It raises its own soft limit to the hard limit and warns at startup when that is below 65,536. Past the limit, requests fail with 502, so raise the hard limit (`ulimit -Hn`) on hosts and containers that set it low.

### Routing

The router places requests with sticky least-loaded routing on the `x-session-id` header. The verifiers clients send one session ID per rollout.

- The first request of a session pins it to the engine with the fewest pinned sessions. Ties go to the highest rendezvous hash of the session and the engine.
- Every later turn of the session goes to the same engine, so it reuses that engine's prefix cache.
- A request without a session goes to the engine with the fewest requests in flight and pins nothing.
- An engine that refuses a connection, or does not accept one within 5 seconds, gets no requests for 30 seconds. Its sessions move to other engines with their next request.
- `POST /finish_session?session_id=<id>` unpins a session and its sub-agent sessions (`<id>:<agent>`). The router also unpins a session after two hours without a request in flight.

The orchestrator releases sessions when rollouts complete, fail, or are cancelled, including traces discarded during retries. Releases run with bounded concurrency. A release that waits too long for a slot, or fails, is dropped, and the router expires the session after its TTL. Failed releases are logged as a warning and counted in the cumulative `sessions/released` and `sessions/release_failed` metrics.

When one engine URL serves several data parallel ranks (`intra_node_data_parallel_size > 1`), the router balances the ranks as separate engines and addresses each with the `x-data-parallel-rank` header.

### P/D turns

Under a [disaggregated](#pd-disaggregation) deployment, the router runs each `/v1/chat/completions`, `/v1/completions` and `/inference/v1/generate` request in two stages:

1. The router sends the request to a prefill engine, capped at one output token, not streamed, and with NIXL `kv_transfer_params` that keep the KV for a remote decode.
2. The router sends the original request to a decode engine, with the `kv_transfer_params` that prefill returned. The decode engine pulls the KV over NIXL and streams the response back.

Both stages stick to the session on their own pool. If prefill or decode fails with a connection error, the router reruns the whole turn up to two times. Prefill also returns the prompt's routed experts, which decode does not compute, and the router adds them to decode's response (see [router replay](#router-replay)). Some requests skip prefill and run whole on a decode engine: a request for `prompt_logprobs` (vLLM scores a prompt only by running it, so transferred KV would go unused), a `/v1/completions` batch of several prompts and a request with `n` > 1 (prefill returns one KV handle, which decode would apply to every prompt or sample), and every `/v1/responses` and `/v1/messages` request. With [bidirectional KV transfer](#bidirectional-kv-transfer), prefill first reads the session's previous turn back from decode.

### Admin fan-out

A request to `/admin/<path>` goes to every engine at `<path>`, with the same method, headers and body. The router answers `{"results": [{"index", "url", "role", "status", "elapsed_s", "body"}, ...]}`, one result per engine in `/engines` order. The status is `200` when every engine succeeded. Otherwise it is the status of the first failure (`502` for an engine the router cannot reach, `504` for one that takes longer than the `x-prl-timeout-s` header allows), and the results come with it. Two headers shape a fan-out:

- `x-prl-engines: <i>,<j>`: fan out to these `/engines` indices only.
- `x-prl-timeout-s: <seconds>`: how long each engine may take.

The orchestrator retries a transient failure on the engines that failed only, so an engine that succeeded never runs a weight update twice. It never retries a ModelExpress weight transfer: a failed one leaves inference paused. A metrics scrape keeps the engines that answered.

The orchestrator drives the engines only through this fan-out: `/admin/pause`, `/admin/update_weights_from_modelexpress`, `/admin/resume`, `/admin/load_lora_adapter`, `/admin/init_broadcaster` and the other [admin routes](#admin-routes). Under P/D, `/admin/pause` pauses the prefill engines before the others, because a paused decode engine never pulls the KV that a prefill engine's pause waits on. If a prefill engine fails to pause, the router does not pause the others and reports them with status 503, so a retry pauses them too. The orchestrator also polls `/admin/metrics` for each engine's vLLM Prometheus metrics. These feed [adaptive concurrency](#adaptive-concurrency) and the `inference/*` metrics. An endpoint without `/engines`, such as a standalone vLLM server, counts as one engine: the orchestrator and `eval` send it the same requests without the `/admin` prefix.

### Routes

| Route | Purpose |
|---|---|
| `GET /health` | `200` once every engine answers its `/health`, else `503` with the count of healthy engines |
| `GET /engines` | The engines as `{"url", "role"}`, in fan-out order. The role is `worker`, `prefill` or `decode`. |
| `GET /router/stats` | Per engine and data parallel rank: requests in flight and pinned sessions. With bidirectional KV transfer, also `bidirectional`: live handles, token-in turns by outcome (`decode_blocks`, `none`, `expired`, `prefix_mismatch`) and handles kept or not kept |
| `POST /finish_session?session_id=<id>` | Unpin a session |
| `/admin/<path>` | Fan the request out to every engine |
| Any other path | Proxy to the engine of the session |

The router also serves Prometheus metrics at `GET /metrics` on a separate port, `server.port + 21000` (29000 for the default port 8000). A `server.port` above 44535 disables the metrics:

| Metric | Labels | Meaning |
|---|---|---|
| `prl_router_requests_total` | `route` | Inference requests. Router endpoints and `/admin/*` do not count. |
| `prl_router_request_errors_total` | `route`, `status` | Inference requests answered with a 4xx or 5xx status |
| `prl_router_generate_duration_seconds` | `route` | Histogram of the time until the response head (the first byte of a stream) |
| `prl_router_running_requests` | `worker`, `role`, `dp_rank` | Requests in flight per engine and data parallel rank |
| `prl_router_processed_requests_total` | `worker`, `role`, `dp_rank` | Requests routed per engine and data parallel rank |
| `prl_router_active_workers` | | Engines and data parallel ranks the router routes to |
| `prl_router_pd_bidirectional_turns_total` | `source` | With bidirectional KV transfer: token-in turns by outcome, as in `/router/stats` |


## Admin Routes

On top of vLLM's API, each engine serves the routes the orchestrator drives it with: `/pause`, `/resume`, `/update_weights_from_modelexpress`, `/weight_formats`, `/pull_sparse_weights`, `/apply_sparse_weights`, `/update_draft_weights`, `/weight_fingerprint/{target}`, `/load_lora_adapter` and `/init_broadcaster`. They sit at the root of the engine port, outside the paths vLLM's `--api-key` protects, so they have their own token. The same token guards the control APIs of the trainer, orchestrator and eval ([Training](training.md), [Eval](eval.md)).

A request to a guarded route must carry the token in the `X-Prime-Admin-Token` header, or it gets a `401`. A process that sends the token reads it from `PRIME_RL_ADMIN_TOKEN`. A process that only checks it can instead be given its SHA-256 digest in `PRIME_RL_ADMIN_TOKEN_SHA256`, so it cannot make the calls it guards. The orchestrator sends the header on its admin requests to the router's `/admin/<path>` fan-out, and the router forwards it to the engines. The router checks no token itself. `/liveness` and vLLM's own health routes stay open for probes.

The `rl` and `sft` launchers handle the token themselves, locally and on SLURM: they generate a fresh one per run (or reuse `PRIME_RL_ADMIN_TOKEN` when the launching environment or `.env` sets it). The process that calls the engines' admin routes gets the token: the orchestrator, or an `sft` run's online evals. The engines, whose configs set `server.require_admin_token`, and the control APIs get its digest. The env worker pools and the router get neither, and neither is written to a config or to the SLURM script. To call a run's control API yourself, set `PRIME_RL_ADMIN_TOKEN` before launching and send it in the header.

A standalone `eval` generates no token: set `PRIME_RL_ADMIN_TOKEN` yourself to guard its control API. It starts its env worker pools without it.

When you start the pieces yourself — a standalone `inference` server with a separate `orchestrator` — set `PRIME_RL_ADMIN_TOKEN` to the same value on both sides. Without it (or its digest) a standalone server's admin routes, and a control API, accept every request and log a warning at startup. To make the inference server refuse to start instead:

```toml
[inference.server]              # or [server] for the standalone inference entrypoint
require_admin_token = true
```

The variable name is configurable: `inference.server.admin_token_var`, `orchestrator.model.client.admin_token_var`, and `admin_token_var` in each `[control]` block. Only the name lives in the config; the token itself is never written to it.


## External Engines

An `rl` run can use inference servers that it does not start. Leave out `[inference]`, and give the orchestrator their URL:

```toml
[orchestrator.model.client]
base_url = "http://inference-host:8000/v1"

[weight_broadcast]
sparse = true  # optional
```

On a `multi_node` deployment, leave `num_infer_nodes` at 0. The orchestrator then runs on the first trainer node. The engines must reach the trainer nodes over RDMA and TCP, and the ModelExpress server on the first one at `weight_broadcast.port`.

The server can be this repo's `uv run inference`. With [sparse weight updates](sparse-weight-updates.md), it can also be any other engine that answers these requests:

| Request | Answer |
|---|---|
| `GET /health` | `200` once it can serve |
| `GET /v1/models` | A list with `orchestrator.model.name`. `orchestrator.model.client.skip_model_check` turns the check off |
| `POST /inference/v1/generate` | vLLM's route for token ids in and out, with a logprob for each sampled token |
| `POST /pull_sparse_weights` | Read what a version changed, and go on serving. `200` once it has arrived and its checksums are right |
| `POST /pause?mode=keep&clear_cache=false` | Stop generating and keep all requests and their KV. `200` once nothing runs |
| `POST /apply_sparse_weights` | Bring the weights to the pulled version, from its changes or by reading all weights. `200` only if the checksums over the weights are right |
| `POST /resume` | Go on with all requests |

Both `sparse_weights` requests have the body `{"server_url": "<host>:<port>", "version_uid": "<id>", "weight_version": <step>}`, where `server_url` is the ModelExpress server. [Sparse Weight Updates](sparse-weight-updates.md) says how to read a version. If one of the requests fails, the run stops and the engines stay paused.

Three things are optional:

- `GET /engines` and `/admin/<path>`, as the router [serves them](#admin-fan-out), for several engines behind one URL. A server without `/engines` counts as one engine.
- `GET /metrics` with vLLM's metrics. Without them the [concurrency](#adaptive-concurrency) does not adapt, so set `orchestrator.concurrency.initial_inflight`.
- `POST /finish_session?session_id=<id>`, which tells the server that a session is over.

## Adaptive Concurrency

The orchestrator continuously sizes how many episodes run against the inference engines at once. A static cap cannot be right: too low starves the engines, too high adds staleness and can cross into KV thrash — the engines evict prefix cache, re-prefill the evicted work, and throughput collapses. The optimal value depends on the model, the deployment, and the workload's episode lengths, and it moves as training changes the policy.

The controller's idea is to treat the engines as ground truth and measure, instead of modeling episode cost: an episode is worth adding only while it buys throughput. Past the knee extra episodes add latency (staleness for RL) and no throughput, wherever the bottleneck sits: in the engines, or outside them (an API server, the environment).

Its efficiency signal is **marginal gain**: the engines' generated tokens per second measured at two caps, as the relative change in throughput per relative change in episodes in flight (`concurrency/elasticity`). A move up is kept when throughput grew by at least 30% of the episodes added, a move down when it fell by less. Throughput is measured per second of the poll loop's own clock, so a poll loop that slows under load does not read as more throughput. Cache thrash needs no signal of its own: evicted prefixes that are prefilled again cost throughput, which the elasticity and the throughput-drop rule see.

Its fast signal is the **queued share** (`concurrency/queued_share`): requests waiting in the engines' queues, for capacity or deferred on a KV load (CPU offload, Mooncake, a P/D transfer), divided by the episodes in flight and averaged over the last minute. By Little's law it is the share of the episodes' time spent parked in an engine queue, so it reads the same on every topology: in P/D the prefill queue and decode's pending KV pulls add up (per role under `concurrency/queued_share/<role>`), a slow KV load or a preempted request counts by how long it waits, and an episode waiting on a tool counts as the capacity it is.

Time is counted in pool turnovers: each completed episode advances the turnover by 1/inflight. The controller has four rules:

- **Climb**: at startup, while the cap is fully used, raise it by up to 3x per pool turnover, tapering to zero as the queued share approaches 10%. Every window of at least three minutes and half a turnover the climb compares throughput with the previous window, and ends at the first window whose growth did not pay (at the two windows' geometric midpoint) or that the queue held in place. A turnover lasts an episode, which for agentic episodes can be many minutes to hours, so model calls pace the climb as well. An episode's load grows with its context call by call, so a young pool carries less load than it will. From the context of each episode's n-th call and the share of episodes that make it (a Kaplan-Meier estimate; episodes still running are assumed to grow on to the engines' max context length), the controller projects the steady context per call (`concurrency/steady_context`) and the share of it the pool already carries (`concurrency/maturity`). Calls then grow the cap by up to 1.25x per call turnover (every episode in flight made one call), no faster than 3x per six minutes, admitting only as many new episodes as keep the pool's maturity at 80%; a pool at that maturity counts as carrying its steady load, and its climb windows last three minutes and four calls per episode in flight. Queue trims and the climb's end scale the cap by the maturity, so they target the load the pool will carry. Without cached-token counts in the call usage, the climb is paced by turnovers alone. From there the cap moves in steps from a measured level and keeps a step if it was worth its episodes. Each level is measured after a lowered cap has drained, over at least three minutes and half a pool turnover (a full turnover after a step up, whose new episodes show their load only as their contexts grow; its episodes are admitted gradually over half a turnover so they do not run in waves). Steps grow after a kept step by how clearly it paid, up to 1.5x, and shrink after a rejected one down to 1.15x.
- **Queue** (nothing cancelled): when the queued share stays above 15%, the cap drops by the episodes queued beyond the 10% target; admission waits for completions to drain the pool, and the next trim waits until it has drained and turned over. A queue still above 50% once a trim has drained cancels the youngest excess episodes.
- **Trainer demand** (RL): train rollouts finished beyond what the trainer consumes only wait and go stale. The orchestrator measures the trainer's capacity, the rollouts it consumes per second of busy time (`trainer_capacity/rollouts_per_s`), and a level whose train rollouts finished per second clear it by 10% is fed. The controller does not step up from a fed level, steps down by the surplus, and keeps a step down that leaves the trainer fed even though throughput fell. If the trainer then waits for its batch for 10% of a step, the cap steps back up.
- **Throughput drop**: two windows in a row whose generated tokens per second fell 25% below the best window measured with as many episodes in flight (cache thrash as the pool matured, a collapsed API server) trim the cap in proportion to the throughput lost, nothing cancelled; steps up past that cap then stay small. A third such window, with the engines' request latency doubled or the queued share above 50%, cancels the youngest excess episodes.

The queue serves the elasticity: while the last measured step showed that the episodes in flight still buy throughput (`concurrency/paying`), the queue neither holds growth back nor trims the cap. Requests waiting on KV loads (Mooncake, CPU offload) queue even while extra episodes still pay. Only the cancelling tiers apply regardless.

While the engines are paused for a weight update the controller freezes, and it ignores the queue the pause leaves behind for the next 30 s.

In RL, rollouts made faster than the trainer consumes them only wait and go stale, so the dispatcher holds train admission to what the trainer takes. A finished train rollout the trainer could take (its group is complete) keeps its permit until the trainer takes it, except for one batch of finished rollouts waiting (so the trainer finds its next batch ready). While the trainer is the bottleneck (its batch was ready before it asked for it), train episodes in flight are also held to what keeps it fed, by Little's law: the rollouts per second it takes times the average generation lifetime, plus 10%. Both only stop new train groups; eval episodes are not held back. The controller sees the episodes in flight, and its queue rule trims only while the cap binds, so a pool the dispatcher holds below the cap does not read as overload.

The cap starts from a safe bound derived from the engines (KV capacity divided by the maximum context length), or from `initial_inflight` when a good value is known, and always stays within `[min_inflight, max_inflight]`. `max_inflight` is unbounded by default; set it when episodes hold other scarce resources (e.g. sandboxes).

## Engines Wanted

The orchestrator also works out how many engines the run needs, for an autoscaler or a script that starts and stops them. It starts none itself. The number is logged as `engines/wanted/<role>` next to `engines/serving`, and `orchestrator.prometheus_port` serves it as `prime_rl_engines_wanted{role="..."}` at `/metrics`.

The **load** (`engines/load`) is what the trainer needs over what the engines can give. The need is the tokens generated for a step per second that the trainer is busy in it. What the engines can give is their throughput where the concurrency controller last measured them saturated: more episodes in flight did not pay, and requests queued in the engines or took longer in them (`concurrency/saturated`).

| What the run shows | Engines wanted |
|---|---|
| The trainer waits for its batches over 10% of the time, and the engines are saturated | more, in proportion to the load, at most twice as many at once |
| The trainer waits, but the engines still have room, or the environment is what is slow | no change: more engines would not help |
| Fewer engines would feed the trainer too, with 10% to spare | fewer, at most a quarter (or one engine) at once |
| The trainer is fed, and the engines were never saturated | one fewer |
| The trainer waits after a cut | the engines from before the cut |

Each verdict takes at least three trainer steps and three minutes, after the pool has turned over on the engines that serve now. Until then the last number stands, also when an engine fails, so that it gets replaced. Nothing is published before the first verdict.

Noise does not start or stop engines: a request for more stands until the engines that serve have 10% to spare, and a cut until the trainer would wait over 10% of the time without the engines it takes away. While the controller tries fewer episodes in flight, only the wait beyond what that explains counts.

An engine is a data-parallel group with all its ranks: what the router reaches on one host in one role. Without a router there is one address, and every `engine` label in its metrics counts as an engine. With a Kubernetes `HorizontalPodAutoscaler`, use the number as an external metric with `averageValue: 1`, or the nodes of an engine that spans several, and set the limits there (`minReplicas`, `maxReplicas`). The number needs the metrics that the concurrency controller adapts to. With a pinned concurrency (`min_inflight = max_inflight`) the controller measures no levels, so the number never rises above the engines the run started with.

## Advanced Configuration

### KV Cache Offload

Maximizing KV-Cache space is crucial to support high-concurrency workloads. You can offload the KV cache to CPU memory (and, behind it, disk) by setting `inference.kv_cache_offload`. It is a discriminated config with two composable tiers, `cpu` and `disk`: a `cpu` tier is always required, and an optional `disk` tier is layered behind it (GPU → DRAM → disk). Disk-only is not supported.

The `type` field selects the backend:

- `native` — vLLM's built-in offloading. CPU-only uses `OffloadingConnector`; CPU+disk uses `TieringOffloadingSpec` (a CPU primary tier with a filesystem secondary tier). Fully self-contained — no extra processes.
- `mooncake` — a [Mooncake](https://github.com/kvcache-ai/Mooncake) **shared distributed store** (SLURM and Kubernetes). The run's `mooncake` component (`mooncake @ mooncake.json`) runs one `mooncake_master` + metadata server on the first engine node. Each `engine` process finds it in `PRL_HOSTS` (or `MOONCAKE_MASTER_HOST`) and runs its node's `mooncake_client`, contributing its DRAM (and, with `disk`, SSD) segment to that *single* pool when `cpu.num_bytes > 0`. Because blocks are keyed by model + parallel rank + content hash (no instance id), a prefix cached by one node/replica is reusable by all of them over RDMA — pooling every node's CPU RAM into one KV cache. Local runs start the store too, on this machine. An `engine` started on its own needs `MOONCAKE_MASTER_HOST` or `MOONCAKE_CONFIG_PATH`.

```toml
# Native CPU offload (reserves 128GB of CPU KV cache for this instance)
[inference.kv_cache_offload]
type = "native"
[inference.kv_cache_offload.cpu]
num_bytes = 128_000_000_000 # 128GB

# Native CPU + disk tiering (self-contained)
[inference.kv_cache_offload]
type = "native"
[inference.kv_cache_offload.cpu]
num_bytes = 128_000_000_000
[inference.kv_cache_offload.disk]
path = "/scratch/kv"        # disk capacity is bounded by the filesystem

# Mooncake CPU + disk (per-node distributed store, RDMA)
[inference.kv_cache_offload]
type = "mooncake"
[inference.kv_cache_offload.cpu]
num_bytes = 128_000_000_000
[inference.kv_cache_offload.disk]
path = "/scratch/kv"
```

For `native`, `cpu.num_bytes` is the aggregate CPU KV pool for the instance (vLLM shards it across workers). For `mooncake`, `cpu.num_bytes` is the DRAM each node contributes to the shared pool (so the total pool ≈ `num_bytes × #inference-nodes`); `0` connects the node to the pool without contributing storage. The store uses RDMA, so it requires an RDMA-capable fabric. Enabling offload automatically enables prefix caching.

Under disaggregated P/D, `inference.deployment.prefill_kv_cache_offload` and `inference.deployment.decode_kv_cache_offload` set offload per role. By default both inherit `inference.kv_cache_offload`; `"None"` disables offload for that role. With Mooncake, decode instances also store the KV they generate (`save_decode_cache`), so the next turn's prefill can load the previous completion. A typical setup keeps all storage on prefill and connects decode without capacity:

```toml
[inference.deployment.prefill_kv_cache_offload]
type = "mooncake"
[inference.deployment.prefill_kv_cache_offload.cpu]
num_bytes = 1_000_000_000_000

[inference.deployment.decode_kv_cache_offload]
type = "mooncake"
[inference.deployment.decode_kv_cache_offload.cpu]
num_bytes = 0
```

Mooncake keys a block by model, parallel rank and content hash only. Roles that share the store must therefore use the same KV layout (tensor parallel size, `kv_cache_dtype`, block size): do not change these in only one role's `*_vllm_overrides`.

### HiSparse

> **Experimental.** Off by default and not used by any example config. Validated so far: P/D with HiSparse on decode, router replay and sampling replay on, on a small random DSA model (statistical checks only). Not validated yet: a real GLM-5.x long-prompt (40k+) quality A/B, aggregated HiSparse against the trainer forward pass, and preemption or failed KV loads with HiSparse.

HiSparse (vLLM, DSA sparse-MLA models such as GLM-5.x) keeps the sparse-MLA KV in a pinned host pool. Decode attention reads per-request GPU buffers that hold the indexer top-k rows. This frees GPU memory for many more concurrent decode sequences.

```toml
[inference.hisparse]
host_pool_gib = 160   # pinned host RAM per GPU worker
```

prime-rl adds vLLM's `HiSparseConnector` to the KV transfer config. Under disaggregated P/D it applies to decode instances only: the launcher writes one engine config per role (`engine-prefill.json`, `engine-decode.json`) and drops HiSparse from the prefill one. Budget decode-node RAM as `GPUs per node × host_pool_gib`. Prefill KV offload works with it, but decode cannot also offload KV: set `inference.deployment.decode_kv_cache_offload = "None"`. Native offload rejects HiSparse's host-resident KV layout, and Mooncake would store that layout under the same keys as prefill's regular layout, so prefill fails to load it. Without P/D, native offload is rejected and Mooncake offload works. vLLM checks HiSparse's requirements at startup: no pipeline or decode context parallelism, and a model with `index_topk`. vLLM also rejects `cudagraph_mode = "FULL"`; the P/D decode launch uses `FULL_DECODE_ONLY`, which it accepts. Size decode `max_num_seqs` explicitly (e.g. 96 per rank): the GPU buffers scale with it.

### Speculative Decoding

Serve a draft model with vLLM's speculative config. This example serves a DSpark draft against DeepSeek-V4-Flash with 3 draft tokens and an FP8 draft KV cache; it caps each engine at 512 sequences and 2048-token CUDA graphs, which DeepGEMM's sparse-attention indexer needs with several draft tokens per sequence. On DeepSeek-V4's packed KV layout, a sliding-window draft's KV group is resized to fit within the target's widest group so it does not widen every KV block.

```toml
[inference.vllm.speculative_config]
method = "dspark"
model = "/path/to/draft"
num_speculative_tokens = 3
kv_cache_dtype = "fp8"
```

Sampling replay works with a draft: each accepted position carries its own captured support. Untruncated sampler logprobs (score centering without top-p or top-k) are rejected with a draft, and vLLM rejects adaptive verification with sampling replay.

The `rl` entrypoint fills `[orchestrator.speculative_decoding] draft` with the inference draft. Change it live with the control API's `update_config`: the orchestrator loads the new draft on every engine at the next policy weight sync, while the engines are paused, and requires every worker to report the same draft fingerprint. A draft must keep the served draft's architecture and tensor shapes; others are rejected when submitted. If a load fails, the engines go back to the previous draft, the orchestrator reverts the setting as a new config revision, and `speculator/draft_load_failures` counts it. Draft KV written before a swap stays with the episodes already running, including their later turns, which reuse their own prefix-cache blocks. A draft fine-tuned from the served one keeps its KV encoding; a draft trained from scratch cannot read that KV, so those episodes draft poorly wherever the output depends on earlier context, such as copying from it, until it leaves the draft's attention window. Episodes started after the swap never reuse it: swaps happen at a weight sync, and the orchestrator salts the prefix cache with the policy version (`cache_salt`). Outputs are unaffected, since the target verifies every token.

The engine admin routes are `POST /update_draft_weights` with `{"weight_dir": "/path/to/draft"}` and `GET /weight_fingerprint/{model,draft}`. Acceptance is logged as `inference/{scope}/spec_decode_acceptance_rate` and `inference/{scope}/spec_decode_acceptance_length` (including the bonus token).

### Optimized P/D disaggregation deployment

For optimal P/D disaggregation deployment, we automatically set the decode `all2all_backend` to `deepep_low_latency` and the prefill `all2all_backend` to `deepep_high_throughput`. To use another backend for a role, set `all2all_backend` in `inference.deployment.prefill_vllm_overrides` or `inference.deployment.decode_vllm_overrides`.

For KV cache transfer, we utilize the NIXL connector. This is the default and only currently supported connector.

Each single-GPU engine (DP + EP, `tensor_parallel_size = 1`) sends its NIXL traffic through the RDMA port nearest its GPU in the PCIe tree, on one rail (`UCX_NET_DEVICES`, `UCX_MAX_RMA_RAILS=1`). Spreading GPUDirect RDMA over every NIC routes part of it across CPU sockets, and under sustained transfer load that has stalled GPUs (Xid 119 followed by Xid 154). Set `inference.deployment.nixl_nic_affinity = false` to use every port again.

#### Bidirectional KV transfer

In multi-turn rollouts each turn's prompt is the previous turn's prompt and completion plus new messages. With one-way transfer, prefill recomputes all of it (minus its prefix-cache hits), although decode still holds the KV. Bidirectional transfer (vLLM's `bidirectional_kv_xfer`) reads it back instead:

1. Decode keeps a finished turn's KV blocks for `decode_blocks_ttl_s` and returns their handle with the response.
2. The router stores the handle per session (`x-session-id`) until 30 s before the blocks expire, and sends it with the session's next turn to prefill, which reads those blocks from decode over NIXL and computes only the new tokens.
3. Prefill sends the full prompt KV to decode as usual. Decode serves the old part from its own prefix cache, since sessions stay on their decode instance.

```toml
[inference.deployment.bidirectional_kv_transfer]
decode_blocks_ttl_s = 480   # how long decode keeps a finished turn's blocks
```

A handle is used at most once. Decode frees the blocks after the first read, so reading them a second time (a retried turn, a client retry after an error) would load whatever KV has since been written there, and the model would continue from corrupted context. The router therefore drops the handle when a turn starts, and a retried turn runs a plain prefill. Handles need token-in requests (`/inference/v1/generate`) of a session (`x-session-id`): the router checks that the next prompt starts with exactly the tokens a handle covers, under the same model and cache salt. Multimodal turns never use a handle. HiSparse decode instances are not supported.

##### Spilling idle turns to a store

Decode pins a finished turn's blocks for the whole `decode_blocks_ttl_s`, so sessions that pause between turns fill decode's KV cache with KV nobody is using, and a turn that returns after the lease (or within the router's 30 s margin before it) is recomputed in full. `spill_to_store` removes that trade-off:

1. Shortly before a lease ends unread, decode writes the turn's blocks to a Mooncake store from a background thread, then lets the lease expire.
2. The router keeps the handle for `fetchable_for_s`. When such a turn comes back, prefill finds the handle expired and fetches the blocks it lacks from the store, in place of the read from decode.
3. If the store no longer has them, the load fails and the turn is recomputed (`kv_load_failure_policy`, which bidirectional transfer sets to `recompute` by default), as for a declined read.

```toml
[inference.deployment.bidirectional_kv_transfer]
decode_blocks_ttl_s = 20          # short: active sessions return within seconds

[inference.deployment.bidirectional_kv_transfer.spill_to_store]
# start_before_expiry_s = 10      # when the put starts; must leave it time to finish 5 s before the lease ends
# fetch_wait_s = 6                # how long a fetch waits for a put still in flight
# fetchable_for_s = 3600          # how long the router keeps the handle

# The store itself. Both roles need it; vLLM's own store lookups, loads and saves stay off.
[inference.kv_cache_offload]
type = "mooncake"

[inference.kv_cache_offload.cpu]
num_bytes = 600_000_000_000       # per node
```

Full blocks of the main KV group are stored under their content hash, so a session's unchanged prefix is written once and each later spill adds only its new blocks. Nothing runs on the engines' stepping threads.

> **Size the store for every session that can be idle at once.** It ends up holding about one copy of each live session's context, at roughly the bytes per token the KV takes on the GPU (measured: ~1.5 TB for 2,000 sessions of 113k-250k tokens). The store evicts least recently used objects when it is full, and a turn whose objects were evicted is recomputed in full. A store smaller than the idle working set is therefore not a slower version of this feature but a failure mode: with a third of the needed capacity, throughput fell from ~37k to ~2k output tokens/s, the same collapse as a short lease with no store at all. Watch the engines' `KV spill: fetch miss` log lines: they should be rare.

For configuring various knobs with environment variables, we enable you to configure prefill and decode environment variables separately. This is useful if you want to configure different environment variables for the prefill and decode stages.

```toml
[inference.deployment]
type = "disaggregated"

[inference.deployment.prefill_env_vars]
"VLLM_ENABLE_MOE_DP_CHUNK" = "0"
"VLLM_DEEP_GEMM_WARMUP" = "skip"

[inference.deployment.decode_env_vars]
"VLLM_DEEP_GEMM_WARMUP" = "skip"
```

These are role-specific and layer on top of [`env_vars`](configuration.md#environment-variables) shared by all inference processes regardless of role.

### Other vLLM features
The `[inference.vllm]` section is a pass-through: every key is forwarded to the vLLM server under vLLM's own argument name, whether prime-rl types it or not. Anything `vllm serve` accepts can be set here.

```toml
[inference.vllm]
headless = true
max_num_seqs = 256
```

On the CLI the same keys are available as `--inference.vllm.max-num-seqs 256` (or `--vllm.max-num-seqs 256` for the standalone inference entrypoint); dict-valued arguments take a JSON string, e.g. `--vllm.compilation-config '{"cudagraph_mode": "NONE"}'`.

### Router Replay

Router replay works by capturing the expert routing decisions into a buffer. This buffer then gets sent to the trainer, which can use it instead of re-computing the routing. This lowers the trainer↔inference mismatch by an order of magnitude, resulting in more stable training.

To enable router replay, you can set `inference.vllm.enable_return_routed_experts = true`. Under disaggregated P/D, the prefill instance returns the prompt routing up to the last token it forwards. The router asks the decode instance for routing from that position on (`routed_experts_prompt_start`), so the decode instance uses the transferred KV instead of recomputing the prompt. The router then joins the two parts. Routed experts under P/D need non-streaming requests.

```toml
[trainer]
enable_router_replay = true # this will also auto-set inference.vllm.enable_return_routed_experts = true

[inference.vllm]
enable_return_routed_experts = true
```

This however is not free, it adds a significant overhead to the HTTP requests as this payload can grow quite large. We reccomend sizing up the env worker pool (`orchestrator.*.source.serve.pool`) to allow for more parallelization on the verifiers side.

Router replay works with `inference.kv_cache_offload` (native and Mooncake). vLLM keeps routing rows in a local store keyed by block hash, and no connector moves them with the KV, so a loaded block has no rows on this instance. prime-rl therefore limits an offload load to the prompt tokens the client already has routing for: the blocks before `routed_experts_prompt_start`. Multi-turn rollouts keep their offload hits, because the reloaded earlier turns sit before that position. Offloaded prefixes past it (first turns, prompts shared across a group or across nodes) are recomputed. Loaded blocks then serve local GPU prefix hits like any other block, so a local hit is cut at the first loaded block that a request needs routing from (for example a first turn that hits a prefix reloaded by another rollout's later turn), and the rest is recomputed. A KV load that ends at or before the first position a request returns routing for (a P/D decode request's load of the prefill KV, or a bidirectional readback of the previous turn) needs no routing rows and is admitted whole; its blocks are then never treated as having rows.

### Sampling Replay

Truncated sampling (`top_p < 1`, `top_k`) renormalizes the sampling distribution over a sampling mask of surviving token ids. The rollout logprobs reflect that (`logprobs_mode = "processed_logprobs"`), so the trainer must renormalize over the same mask — otherwise every importance ratio is biased and training collapses (DeepSeek V3.2's "Keep Sampling Mask", [arXiv:2512.02556](https://arxiv.org/abs/2512.02556) §3.1; Cognition's [SWE-1.7 post](https://cognition.com/blog/swe-1-7)). prime-rl handles this automatically: vLLM records the sampling mask at sampling time (`--return-sampling-mask`, native since vLLM 0.28) and the trainer renormalizes its logprobs over it.

```toml
[orchestrator.train.sampling]
top_p = 0.95
# top_k = 128  # optional, defaults to 10000 under truncation (bounds each replayed support)
```

That's all — there are no replay flags. Truncated train sampling makes the inference server return sampling masks (`inference.enable_return_sampling_mask`, auto-enabled), and the trainer replays them. Each request's kept set is captured whole. Top-p alone gets `top_k = 10000`, so a flat distribution cannot keep most of the vocabulary; with both set, vLLM applies top-k first and top-p within it. Configs that would break under renormalized logprobs are rejected: `opd`/`opsd` and truncation knobs smuggled via `extra_body`. Frozen-source envs are exempt.

Truncated policy-training requests opt in with `sampling_params.extra_args.prl_replay = true`. Only opted-in requests must use positive temperature. Eval requests on the same server can use top-p alone, top-k alone, both, or greedy sampling. Mixed batches skip mask capture for eval rows, and all-eval batches skip it entirely.

Capture reads the logits vLLM's sampler has already masked (its top-k/top-p kernel finds the nucleus threshold without sorting the vocabulary, and the sampled token is drawn from exactly that set). Per sampling step, one GPU pass counts each replayed request's kept tokens and the log-normalizer over them, and a second pass compacts their ids and logprobs into one flat buffer at prefix-summed offsets. Only the step's real total is copied to the host. The buffer holds `inference.sampling_support_capacity` entries (default 16M, 128 MB); requests whose supports do not fit in a step fail with an explicit error rather than being truncated. The server logs the maximum per-step total every minute.

Online eval uses the chat-completions client with logprobs disabled. The chat endpoint already strips returned router data. An omitted eval top-k is explicitly disabled (`-1`) rather than inherited from the model generation config. Token-renderer training clients retain their required sampled logprobs. Router instrumentation itself remains engine-wide; this does not remove its model-side overhead. Under speculative decoding, the verifier captures one support per accepted position for replay requests only; untruncated sampler logprobs are rejected.

When launching the inference server standalone, set `inference.enable_return_sampling_mask = true`; training clients must also opt in per request.

Score-centered replay requests (compact logprobs + `prl_replay`) take each support id's processed logprob from the sampler itself: it is packed into the mask id on the GPU, so vLLM computes no logprobs for these requests and the server returns the usual compact-logprob and sampling-mask formats. Score-centered requests without replay get the same GPU capture: the sampled token followed by the top ids (vLLM's logprob layout), returned as compact logprobs only. These need `enable_return_sampling_mask` too.
