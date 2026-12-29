---
name: install
description: How to install prime-rl and its optional dependencies. Use when setting up the project, installing extras like DeepEP for multi-node expert parallelism, or troubleshooting dependency issues.
---

# Install

## Clone + submodules

prime-rl is a monorepo with submodules. Use the install script when bootstrapping a fresh machine:

```bash
bash scripts/install.sh   # clones, inits submodules, installs uv, runs `uv sync --all-extras`
```

For an existing clone, init submodules explicitly:

```bash
git submodule update --init --recursive
```

## Sync

```bash
uv sync                                    # slim
uv sync --group dev                        # + pytest, ruff, pre-commit
uv sync --all-extras                       # + extras (flash-attn, flash-attn-cute, …)
uv sync --all-extras --all-packages        # + all env packages (needed to train on them)
uv sync --package prime-rl --package gsm8k  # core + just one env
```

`uv sync --group dev` installs the `pre-commit` package but leaves the git hook inert until it's wired up — run `uv run pre-commit install` once per clone (see `README.md`'s Development section).

Environment packages are uv **workspace members**. Those under `deps/prime-envs/environments/*/*` are auto-discovered — adding a new env there needs no `pyproject.toml` change. verifiers' example envs are enumerated explicitly in `[tool.uv.workspace].members` (only the ones prime-rl trains or tests on) — to use another, add its path to the list. Members are opt-in: a plain `uv sync` / `--all-extras` does not install them (and would remove them if already present — re-run with `--all-packages`, or `--inexact` to keep them). Install all with `--all-packages`, or a subset with repeated `--package <env>` (include `--package prime-rl` to keep the core). If two envs pin conflicting transitive versions (all members share one lock), add the loser to `[tool.uv.workspace].exclude`.

When bumping a package past the workspace-wide `exclude-newer = "7 days"` window, add it (and any newly-required transitives) to `[tool.uv.exclude-newer-package]` before refreshing `uv.lock`.

## Optional extras

### GPU extras

The `gpu` extra is the union of two extras:

- `train`: the trainer stack (torch, torchtitan, the model kernels). Enough for `sft` and `pretrain` without online evals.
- `inference`: vLLM, its precompiled FlashInfer kernels and the weight-broadcast transports. Needed by `rl`, `inference` and online evals.

```bash
uv sync --extra train   # SFT / pretraining only
uv sync --extra gpu     # train + inference
```

FP8 training, MegaMoE and the `cudnn_flashmla` sparse-attention backend use kernels bundled in the vLLM wheel, so they need `inference` as well.

SLURM jobs run `uv sync --all-extras --all-packages` by default. Narrow it with `[slurm] sync_args` in the TOML config, e.g. `sync_args = "--extra train"`.

### CUDA kernels

Prebuilt wheels, pinned at a release in `[tool.uv.sources]`:

```bash
uv sync --extra kernels
```

No plain sync compiles CUDA — building from source stays an explicit, manual step (needs
`nvcc` whose CUDA major matches torch's and the `deps/prime-kernels` submodule initialized),
and overrides the wheel until the next sync:

```bash
git submodule update --init deps/prime-kernels
uv pip install --no-build-isolation -e deps/prime-kernels
```

See the `kernels` skill.

### NemotronH (Mamba SSD kernels)

```bash
uv sync --extra gpu
```

Native NemotronH uses Mamba2 Triton SSD kernels and FLA's packed causal convolution. The pinned `mamba-ssm` source installs without `nvcc`; no separate `causal-conv1d` installation is needed. `uv sync --all-extras` includes these dependencies.

### Trainer DeepEP backend

The `disagg` extra installs the prebuilt DeepEP wheel pinned in `[tool.uv.sources]`:

```bash
uv sync --extra disagg
```

The prime-kernels repository owns source builds for DeepEP and TorchAO (DeepGEMM ships with
vLLM as `vllm.third_party.deep_gemm`). Use its scripts when a local rebuild is required:

```bash
git submodule update --init deps/prime-kernels
bash deps/prime-kernels/scripts/install_ep_kernels.sh --wheel-dir /tmp/prime-kernels-wheels
uv pip install --reinstall --no-deps /tmp/prime-kernels-wheels/deep_ep-*.whl
```

The build needs a CUDA toolkit whose version matches torch. Set
`TORCH_CUDA_ARCH_LIST` when the build host has no GPU or when the wheel must support
more than the local GPU architecture.

Verify: `uv run python -c 'import deep_ep; print(deep_ep.__file__)'`.

### prl-router

Every deployment routes through `prl-router`, a Rust binary in `packages/prl-router`. `uv sync` installs it on Linux from a prebuilt wheel (pinned in `[tool.uv.sources]`) into `.venv/bin`. No Rust toolchain is needed.

To run a changed router, build it and point `PRL_ROUTER_BIN` at the build:

```bash
cargo build --release --manifest-path packages/prl-router/Cargo.toml
export PRL_ROUTER_BIN=$PWD/packages/prl-router/target/release/prl-router
```

`uv run router` runs `$PRL_ROUTER_BIN`, else `prl-router` in the environment, else `prl-router` on the `PATH`. To ship a changed router, push the change to a PR. `.github/workflows/prl-router.yml` publishes dev wheels to the `prl-router-dev` prerelease and lists their URLs in its run summary. Then move the pins in `[tool.uv.sources]` to those URLs and run `uv lock`.

## Key files

- `pyproject.toml` — dependencies, extras, dependency groups
- `uv.lock` — pinned lockfile (refresh with `uv sync --all-extras`)
- `scripts/install.sh` — bootstrap installer
- `deps/prime-kernels/scripts/` — native wheel build scripts
