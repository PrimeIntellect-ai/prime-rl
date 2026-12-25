# AGENTS.md

## Writing code

- **Minimal try/except**: let errors propagate — silent failures hide bugs. Only catch exceptions for intentional fault tolerance (retries, robustness).
- **Don't touch `optimization_dtype` / `reduce_dtype`**: never change these model config fields (or their defaults in `trainer.py`) unless the user explicitly asks. They're load-bearing numerical knobs — flipping bfloat16/float32 silently changes training dynamics.
- **Targeted comments**: don't explain your work process or reference old code. Use targeted comments sparingly to clarify ambiguous logic.
- **Context parallelism**: a module that needs CP state holds a `CPContext` (`models/base.py`) as `self.cp_context`, defaulting to `CPContext()`, which is the non-CP case; `PreTrainedModelPrimeRL` supplies that default. `setup_context_parallel` in `utils/cp.py` builds one `CPContext` and assigns it to every module that has the field, so each module holds the same frozen object.
- **Compiled decoder layers**: each decoder layer is compiled on its own, and Dynamo guards on the `_base` (the tensor a view was created from) of each layer's input, so every layer's input must share the same base layout. A layer must not return a view of a differently shaped buffer (allocate custom-op outputs in their final shape), and layer 0's input must not be a view of a larger tensor. Make per-layer slices of a stacked tensor contiguous before passing them in (e.g. `routed_experts[:, :, layer_idx].contiguous()`): activation offloading copies saved tensors densely, so a strided view fails the compiled backward's stride check. Pass args named in `DYNAMIC_INT_ARGS` and `DYNAMIC_TENSOR_ARG_DIMS` (`trainer/model.py`) by keyword. With `TORCH_LOGS=recompiles`, each layer type of a new model should compile once.
- **NCCL communicators**: every process group holds its own communicator, about 0.1 GiB per GPU idle and several GiB once used. Reuse a group with the same rank set (a one-dimension `_flatten` creates a new one unless it spans the world). Collectives on one communicator run one at a time and every rank must issue them in the same order, so two users of a shared group need a data dependency that fixes their order. Give a group its own communicator only when a latency-critical collective would otherwise queue behind large collectives running on another stream (FSDP all-gather prefetch, reduce-scatter, HSDP all-reduce).
- **Back-compat**: unless a change says otherwise:
  - Keep checkpoints back-compatible for three release cycles, so that a run from an older prime-rl version can still resume. The same applies to the other run-directory files that prime-rl reads, such as the saved config that `tools/convert_dcp_to_bf16.py` exports from. Mark each shim with a `# TODO(<version>): remove ...` note that says what to remove and why the shim exists. `<version>` is three minor releases after the first release that ships the shim (first shipped in 0.13.x: `TODO(0.16.0)`). Each release removes the shims whose version has come.
  - Don't keep configs or CLI flags back-compatible. Users migrate their configs. List each renamed or removed field under the PR's breaking changes, with its migration.
  - No code outside prime-rl calls its Python APIs: change an API together with its callers, without a shim.
- **Zen of Python**: remember the Zen of Python when writing code.
```
Beautiful is better than ugly.
Explicit is better than implicit.
Simple is better than complex.
Complex is better than complicated.
Flat is better than nested.
Sparse is better than dense.
Readability counts.
Special cases aren't special enough to break the rules.
Although practicality beats purity.
Errors should never pass silently.
Unless explicitly silenced.
In the face of ambiguity, refuse the temptation to guess.
There should be one-- and preferably only one --obvious way to do it.
Although that way may not be obvious at first unless you're Dutch.
Now is better than never.
Although never is often better than *right* now.
If the implementation is hard to explain, it's a bad idea.
If the implementation is easy to explain, it may be a good idea.
Namespaces are one honking great idea -- let's do more of those!
```

## Running code

- **Always use uv**: run code with `uv run` or `uv run <command>`, never raw `python`.
- **Tools vs entrypoints**: standalone scripts in `tools/` use plain argparse with positional args; `[project.scripts]` entrypoints use pydantic-config (`@ file.toml` + dotted CLI overrides).
- **Adding dependencies**: add to `pyproject.toml` and run `uv sync --all-extras` to install and lock them.
- **Git dependency pins**: when pinning git dependencies in `pyproject.toml`, always use a small (7-char) commit hash for the `rev` field.
- **Never edit `.venv/`**: the local virtual env is read-only. Edits there are silently overwritten by the next `uv sync` and don't propagate to teammates or CI. Reading files under `.venv/` to understand library behavior is fine; writing is not. To fix a dependency issue, update `pyproject.toml` (pin a fork via 7-char commit hash if needed), vendor the code into `src/`, or patch upstream.

## Configs

Each config folder has one audience. Put a new TOML in the folder that matches its audience:

- `recipes/`: configs for frontier models, one folder per model (`recipes/<model>/`). An RL recipe composes `<model>/rl.toml` (model settings), `<model>/gpu/rl/<hw>.toml` (compute) and `recipes/data/rl/<domain>.toml` (data). An SFT recipe composes `<model>/sft.toml` (model settings), `<model>/gpu/sft/<hw>.toml` (compute) and `recipes/data/sft/<domain>.toml` (data). An inference recipe composes `<model>/infer.toml` (model settings) and `<model>/gpu/infer/<hw>.toml` (compute). Do not add self-contained configs. When you add a model or an overlay, also update the Models & Recipes table in `README.md` and the coverage grid in `recipes/README.md`. Follow the design rules in `recipes/README.md`: minimal, balanced compute overlays (fewest nodes that fit, about 1:1 trainer and inference step time, scale up with replicas), one model per family and size, tested optimizers (Muon for models pretrained with Muon), and 256k context.
- `dev/`: internal configs for developing the framework: smokes (`algo/`, `setup/`, `eval/`) and small environment runs on 1-8 GPUs under `examples/`, one folder per environment (e.g. `examples/reverse-text/`). They may drift.
- `tests/integration/configs/` and `tests/regression/configs/`: configs that CI runs. Put a config here only if a test uses it.

## Docs

- **Docs reflect `main`, not history**: `docs/` describes the current state of the codebase only. Don't mention removed/legacy fields, migration paths, or "this used to be X" anecdotes.

## Skills

Skills live in `skills/` and are symlinked to `.claude/skills/` (Claude Code) and `.agents/skills/` (Codex). They teach agents how to handle specific workflows (e.g. starting the inference server, writing configs).

If a repository skill could benefit from an update, suggest the specific change, explain why it would help, and ask the user for approval before making it. Wait for approval before creating, modifying, renaming, or deleting skills, including their supporting files and symlinks. If the user has already explicitly requested or approved the skill change, proceed without asking again. Requests to change code, fix workflows, update documentation, or open a PR do not implicitly authorize skill changes. You may read and follow skills without changing them.

## Testing

Write tests as plain functions with pytest fixtures. Don't use class-based tests.

- **Conservative test additions**: don't add new tests unless the user explicitly asks for them or it's clearly necessary. Editing existing tests is fine, but adding new test files or test functions should be the exception, not the default.
- **Test what matters**: only test code with clear, isolated logic — pure functions, abstract base classes, data transformations, well-defined algorithms. Don't test runtime-level code, framework glue, or anything that requires extensive mocking/patching just to get a test to pass. If you need to patch everything out to make it testable, it's probably not worth testing.

## Kubernetes and external orchestrators

`prime-rl` owns run config resolution and process launch; external orchestrators (such as `prime-factory-operator`) only materialize infrastructure.

- Put role-specific vLLM flags, parallelism, kernel workarounds, role env vars, and router/transport settings in `prime-rl-configs` (`InferenceSection.engine_config(role=...)`, `components()`, `dump_components`), never only in SLURM templates.
- Ship `[project.scripts]` entrypoints (like `router` and `engine`) for non-trivial role/service startup. Each reads its mounted JSON config plus the wiring env (`PRL_HOSTS`, `PRL_COMPONENT`, `PRL_NODE_RANK`), and derives every peer address from them. Never add a launcher-specific env var or CLI flag for an address.
- Every launcher runs engines the same way: `engine @ engine.json` once per node, which starts one API server per local data parallel rank.
- Put how a component starts in its config class (`command`, `kind`, `admin_token_use()`), where it runs in `placement()`, and its startup (env defaults, token, limits) in the process itself (`prime_rl.utils.startup.start_component`). A launcher only runs `launch.json` (`dump_launch`): the init step, then `<command> @ <key>.json` on each node. The node agent (`prime_rl.entrypoints.node_agent`) does this for the local and SLURM launchers; never give it a component-specific rule.

## Git

- **Branch prefixes**: use `feat/`, `fix/`, `chore/`; use `exp/` for experiment branches (configs, run summaries, pins, notes).

## GitHub

- **Draft PRs**: always create PRs as drafts (`gh pr create --draft`) to avoid triggering CI unnecessarily.
- **GPU CI**: pushes to a draft PR don't run GPU tests. Pushes to a non-draft PR run the fast `Tiny (GPU)` job. The full GPU suite runs on the PR's current commit when someone applies the `gpu-ci` label. Both run only the test groups the PR's changes can break (`scripts/gpu_ci.py`). Only when the user asks, request a run with `gh pr edit <num> --add-label gpu-ci`. The workflow removes the label, so re-add it after new pushes.
- **Pull requests**: do not include a "test plan" section in PR descriptions unless you actually ran tests to verify the changes or the user explicitly asked for one.
- **Keep PR descriptions in sync**: every time you push commits to a PR, also update the PR description (`gh pr edit <num> --body-file ...`) so it reflects the current state of the branch — not just what was true when the PR was opened. Preserve any auto-generated blocks (e.g. `<!-- CURSOR_SUMMARY -->`).
