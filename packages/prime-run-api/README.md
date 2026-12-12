# Prime Run API

One CPU-only process owns one run. Start a single Uvicorn worker with a private
ReadWriteOncePod filesystem for SQLite. The operator creates the server and
deletes it with the run. Historical reads use platform records and object storage.

From this directory run `uv run --frozen pytest` and `docker build .`.

## Reporting progress

Call `report_progress("collecting", step=step, current=done, total=target)` from
`prime_rl.utils.progress`. Rank zero sends observations on a bounded background
queue when the operator supplies the endpoint, component and reporter token.
Use stable stages and short names. Never send logs, prompts or credentials.
Observations are best effort. Only a committed trainer metadata object makes
a remote checkpoint ready.

## Reading and control

The platform authenticates the viewer and supplies a short-lived per-run read
token to GET /v1/status and GET /v1/events. SSE frames carry a complete snapshot
and a revision ID. Reconnect with Last-Event-ID. Slow readers skip superseded
snapshots. Durable milestones and action receipts survive restarts. Live counters
are refreshed by reporters. GET /v1/checkpoints returns the checkpoint subset.

The operator updates /v1/lifecycle. Internal pause and checkpoint POSTs and
PATCH /v1/config require an admin credential and an Idempotency-Key. Inspect
GET /v1/actions/{key} for the result. The gateway exposes only status and events.
