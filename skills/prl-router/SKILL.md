---
name: prl-router
description: How prime-rl builds, tests, runs, and ships the Rust `prl-router` (`packages/prl-router/` and its prebuilt wheel). Use when editing `packages/prl-router/`, testing router changes locally, or bumping the pinned `prl-router` wheel in `pyproject.toml` and `uv.lock`.
---

# prl-router

`prl-router` is the Rust HTTP router in `packages/prl-router/`. `uv sync` does **not** compile it from source — it installs a prebuilt manylinux binary wheel (`bindings = "bin"`) into `.venv/bin/prl-router` from the URLs pinned in `pyproject.toml` (`[tool.uv.sources].prl-router`) and `uv.lock`.

That means **editing files under `packages/prl-router/` has no effect on `uv run ...` until you either rebuild locally and set `PRL_ROUTER_BIN`, or push and bump the pinned wheel.**

## Local development and testing

Requires Rust (CI pins `1.100.1`). From `packages/prl-router/`:

```bash
cargo fmt --check
cargo clippy --release --all-targets -- -D warnings
cargo test --release
```

To run `prime-rl` (`uv run rl`, `uv run inference`, `uv run router`, or pytest) against your locally compiled binary without touching `pyproject.toml`:

```bash
cargo build --release --manifest-path packages/prl-router/Cargo.toml
PRL_ROUTER_BIN=$PWD/packages/prl-router/target/release/prl-router uv run ...
```

`src/prime_rl/components/router.py` checks `PRL_ROUTER_BIN` first and falls back to `.venv/bin/prl-router`.

## Shipping a router change (bumping the wheel pin)

Before merging a PR that modifies `packages/prl-router/`, you must pin the newly built wheel so `uv sync` (CI, Docker images, clusters, and other developers) picks up your changes:

1. Push your `packages/prl-router/` commits to your PR branch (non-fork).
2. Wait for the **`prl-router`** GitHub Actions workflow (`.github/workflows/prl-router.yml`) to finish. It builds `x86_64` and `aarch64` manylinux wheels versioned `<next patch>.dev<run_number>` and uploads them to the rolling [`prl-router-dev`](https://github.com/PrimeIntellect-ai/prime-rl/releases/tag/prl-router-dev) prerelease.
3. Copy the two wheel URLs from the workflow summary into `[tool.uv.sources].prl-router` in `pyproject.toml`.
4. Run `uv lock` (and `uv sync` if testing locally with the wheel) and commit both `pyproject.toml` and `uv.lock`.

Never forget step 3–4: if you merge a `packages/prl-router/` change without updating `pyproject.toml` and `uv.lock`, `main` will still run the old wheel binary.
