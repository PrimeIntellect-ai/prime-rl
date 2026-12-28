# prl-router

A small HTTP router in front of vLLM engines. It is the one endpoint that a
client talks to: it routes inference requests to the engines, runs
disaggregated prefill/decode (P/D) turns, and sends admin requests to every
engine. The client does not need the engines' addresses.

prime-rl's orchestrator and online eval use it. It is a single static binary
(hyper and tokio) with no Python at run time.

## Routing

The router puts each request on one worker. A worker is one engine URL, or
one data-parallel rank of it with `--intra-node-data-parallel-size`.

- **Session requests** (with an `x-session-id` header) stick to one worker, so
  every turn of a rollout reuses that worker's prefix cache. A new session
  goes to the worker with the fewest pinned sessions. Ties go to the highest
  rendezvous hash of the session and the worker.
- **Other requests** go to the worker with the fewest requests in flight.
  Ties go round-robin. These requests pin nothing.
- **Unpin.** `POST /finish_session?session_id=<id>` unpins a session and its
  sub-sessions (`<id>:<agent>`). A session that has no request in flight for
  two hours is also unpinned.
- **Unreachable engines.** An engine that refuses a connection, or does not
  accept one within 5 seconds, gets no requests for 30 seconds. Its sessions
  move to other engines with their next request.

### Disaggregated prefill/decode

Give `--prefill-urls` and `--decode-urls` instead of `--worker-urls`. The
router then runs each `/v1/chat/completions`, `/v1/completions` and
`/inference/v1/generate` request as one turn:

1. A prefill engine computes the prompt's KV and one token.
2. A decode engine pulls that KV over NIXL and generates the rest.

Both steps stick to the session. After a connection error, the router reruns
the turn up to two times. The router adds the prompt's routed experts
from prefill to decode's response. Some requests run whole on a decode engine:
requests that ask for prompt logprobs, and requests with several prompts or
`n` > 1. All other paths go to a decode engine as they are.

With `--pd-bidirectional-ttl-secs`, decode keeps each finished turn's KV. The
session's next prefill reads that KV back and computes only the new tokens.
The router uses a KV handle only when the new prompt starts with exactly the
covered tokens, and it never gives a handle out twice.

## Endpoints

| Endpoint | What it does |
|---|---|
| Every other path | Inference: forwarded to one worker, streamed through. |
| `GET /health` | 200 when every engine answers its own `/health`, else 503. |
| `GET /engines` | The engine processes, with their URL and role. Fan-out indices count in this order. |
| `GET /router/stats` | Requests in flight and pinned sessions per worker. |
| `POST /finish_session?session_id=<id>` | Unpin a session and its sub-sessions. |
| `/admin/<path>` | Send `/<path>` to every engine process (fan-out). |

A fan-out answers `{"results": [{"index", "url", "role", "status",
"elapsed_s", "body"}]}` in `/engines` order. Its status is 200 when every
engine succeeded, else the status of the first failure. These headers change
a fan-out:

| Header | Effect |
|---|---|
| `x-prl-engines: 1,3` | Send to these `/engines` indices only, e.g. to retry the ones that failed. |
| `x-prl-timeout-s: 30` | Give each engine this many seconds; a slower one is a 504. |
| `x-prl-fanout: per-engine` | The body is a JSON array with one request body per engine. |

`/admin/pause` pauses the prefill engines before the decode engines.

## Metrics

With `--prometheus-port`, the router serves `GET /metrics` on that port:

| Metric | Labels |
|---|---|
| `prl_router_requests_total` | `route` |
| `prl_router_request_errors_total` | `route`, `status` |
| `prl_router_generate_duration_seconds` (histogram, to the response head) | `route` |
| `prl_router_running_requests` | `worker`, `role`, `dp_rank` |
| `prl_router_processed_requests_total` | `worker`, `role`, `dp_rank` |
| `prl_router_active_workers` | |
| `prl_router_pd_bidirectional_turns_total` | `source` |

Each metric means the same as vllm-router's `vllm_router_*` metric with the
same suffix. The engines serve their own `vllm:*` metrics.

## Usage

```bash
# Colocated engines, two data-parallel ranks per URL
prl-router --port 8000 --worker-urls http://node0:8100 http://node1:8100 \
  --intra-node-data-parallel-size 2 --prometheus-port 29000

# Disaggregated prefill/decode with bidirectional KV transfer
prl-router --port 8000 \
  --prefill-urls http://node0:8100 --decode-urls http://node1:8200 \
  --pd-bidirectional-ttl-secs 600
```

Run `prl-router --help` for every flag. The router runs one worker thread per
core; `TOKIO_WORKER_THREADS` overrides it. In prime-rl, the `router` component
builds this command from the run's config.

## Development

Install Rust (CI uses 1.100.1), then run from this directory:

```bash
cargo build --release
cargo clippy --release --all-targets -- -D warnings
cargo test --release
```

The tests are in two places:

- **Unit tests** live next to the code in `src/` (routing policy, P/D request
  rewrites, KV handles, host parsing).
- **Integration tests** live in `tests/router.rs`. Each test starts the
  `prl-router` binary in front of mock engines on loopback and checks it over
  HTTP: fan-out and retries, P/D turns, session stickiness, connection reuse,
  aborted and broken streams, and metrics.

The `prl-router` workflow runs clippy and the tests on every change to this
directory.

## Release

prime-rl installs the router as a wheel (`bindings = "bin"` in
`pyproject.toml`), so the `prl-router` executable lands in the environment's
`bin` directory. CI builds manylinux wheels for x86_64 and aarch64 and sets
their version. The `0.0.0` in `Cargo.toml` is a placeholder.

- **Dev builds.** Every change to this directory, on a pull request or on
  main, publishes `<next patch>.dev<N>` wheels to the
  [`prl-router-dev`](https://github.com/PrimeIntellect-ai/prime-rl/releases/tag/prl-router-dev)
  prerelease. Pull requests from forks only build.
- **Releases.** The router is released with prime-rl. `release.yml` builds it
  at the release tag with prime-rl's version, and attaches the wheels to that
  GitHub release.

prime-rl pins a dev build. To use a changed router in prime-rl, push the
change, then point the `prl-router` URLs in prime-rl's `pyproject.toml` at the
wheels that the `prl-router` run lists in its summary, and run `uv lock`.
