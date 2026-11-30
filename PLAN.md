# Plan: FSDP padding report

Branch `feat/fsdp-padding-report`, forked from `main` at `76adc7a30`. Worktree: `prime-rl-feat-fsdp-padding-report`, a sibling directory of the main checkout.

## Rules for the implementer

- Follow the repo's `AGENTS.md` (plain pytest functions with fixtures, no class-based tests, `uv run` for everything, minimal try/except, no edits under `.venv/`, targeted comments only).
- This `PLAN.md` was committed only so it can be pulled on another machine. Remove it in a final commit (`git rm PLAN.md`) before the branch goes to review.
- Do not push and do not open a PR without the user's explicit approval in the conversation, every time. If a PR is approved, open it as a draft (`gh pr create --draft`).
- Do not mention internal model names, internal checkpoints or internal runs anywhere (code, tests, commit messages, PR text). Use only public model shapes or generic examples like the ones in this plan.
- Do not write em dashes or en dashes into any file. Use commas, colons, parentheses or separate sentences.
- Never run tests, `uv sync`, or other CPU or memory heavy work on a cluster login node. Run them inside a Slurm allocation (for example `srun --jobid=<id> --overlap ...`); if no allocation exists, stop and ask the user.
- Environment note: when this worktree was created, `git submodule update --init --recursive` did not complete (SSH access to GitHub fails on that machine). Before `uv sync`, initialize submodules over HTTPS, for example `git -c url."https://github.com/".insteadOf="git@github.com:" submodule update --init --recursive`, and check `git submodule status` shows no `-` or `+` prefixes. Do not commit submodule pointer changes: stage files by name, never `git commit -a`.

## Context

FSDP2 in torch 2.14 (the version prime-rl pins: `torch>=2.14.0` in `pyproject.toml`) shards each parameter along one dim with `torch.chunk` and pads every rank's shard up to the size of the first (largest) chunk. Sharding unevenly on any dim other than 0 raises `NotImplementedError`, so in practice only dim 0 pads. The padding is real memory on every rank and real bytes in every all-gather and reduce-scatter of that parameter.

For routed experts the waste can be large. Each GPU holds `E_local = num_experts / ep` experts, and FSDP shards those over `S = dp_shard_mod_ep` ranks (the EP-complement mesh dim in `ParallelDims._build_mesh_with_ep`, `src/prime_rl/trainer/parallel_dims.py`). When `E_local % S != 0`, FSDP pads whole experts. Example: a model with 128 routed experts and ep 8 has 16 experts per GPU; over 12 FSDP ranks (world size 96) FSDP pads them to 2 per rank (24 slots, 1.5x the bytes), and ranks 8 to 11 hold only zeros. Dense parameters can pad too: a `[2048, 4096]` projection sharded over 96 ranks becomes 96 chunks of 22 rows (2112 rows, 64 rows of padding).

Today nothing tells the user this is happening. This branch adds a startup report: for every FSDP-managed parameter whose shard does not divide cleanly, record the FQN, the number of padded elements and the percent extra, and log one summary (only if anything pads) with the per-FQN padding and a total across the model.

torch main has landed uneven sharding on dims > 0 (pytorch/pytorch#203465, landed as commit `398b4e5d02` on 2026-11-07, expected in torch 2.16). After that upgrade, sharding some parameters (experts in particular) on an inner dim can remove most of this padding, so the code carries a short comment saying to revisit the shard dim of each parameter after the upgrade.

Related follow-up work, out of scope here: a temporary padding-free expert sharding scheme lives on branch `feat/fsdp-expert-rows`.

## How FSDP2 (torch 2.14) stores what the report needs

Paths below are relative to `.venv/lib/python3.12/site-packages/torch/distributed/fsdp/_fully_shard/` in the worktree after `uv sync`. Line numbers were checked against torch `2.14.0+cu130`.

- `_fsdp_param.py`, `FSDPParam._init_sharded_param` (line 249):
  - `self.mesh_info` is set from the `shard_placement_fn` result (lines 256-266). For the experts, prime-rl's `_expert_shard_placement_fn` returns a `ShardPlacementResult` whose `mesh_info` is the EP-complement mesh, so the expert parameters' `mesh_info` differs from the block's mesh. The report must read `fsdp_param.mesh_info`, not the FSDP unit's mesh or `ParallelDims`.
  - `self.fsdp_placement` (line 284) is a `Shard`; `None` from the placement fn becomes `Shard(0)` (line 277). Its `.dim` is the shard dim.
  - `self._orig_size = param_data.size()` (line 313). For a DTensor parameter (EP or TP), `param_data` is the local tensor (`_init_sharding_spec_tp` returns `param._local_tensor`, line 756), so `_orig_size` is the per-EP-rank shape, e.g. `[E_local, I, H]` for experts. This is the tensor FSDP shards.
  - Shard group size: `mesh_info.shard_mesh_size` when `mesh_info` is an `FSDPMeshInfo` (also true for `HSDPMeshInfo`), else 1 (lines 315-320). Under HSDP only the shard dim of the mesh counts; replicas hold copies, not padding.
  - Uneven sharding on dim > 0 raises (lines 322-330).
  - `chunks = _chunk_with_empty(param_data, shard_world_size, dim=shard_dim)` and `self.padded_sharded_param_size = chunks[0].size()` (lines 331-338). Every rank stores and all-gathers this padded size, so the padded elements of one parameter across its shard group are `padded_sharded_param_size.numel() * S - _orig_size.numel()`.
  - `self._param_fqn` is initialized to `None` (line 239) and only filled by `FSDPState._init_fqns` (`_fsdp_state.py` line 255), which runs from the root's `_lazy_init` (`_fsdp_state.py` line 208) on the first forward. At the end of `setup_fsdp` it is still `None`, so the report must build FQNs itself: after `fully_shard`, each module's registered parameter is `fsdp_param.sharded_param` (`_setattr_on_modules`, line 364), so map `{param: name for name, param in model.named_parameters()}` and look up `fsdp_param.sharded_param` by identity.
- `_fsdp_common.py`: `FSDPMeshInfo` (line 69) defines `shard_mesh_size`; `_chunk_with_empty` (line 134) is `torch.chunk` plus empty chunks up to `num_chunks`.
- `_fsdp_param_group.py`: `FSDPParamGroup.fsdp_params` (line 171) and `FSDPParamGroup.mp_policy` (line 188). `FSDPParam.param_dtype` is only set by `_init_mp_dtypes` (line 274, called from `lazy_init`, line 323), so at setup time the all-gather dtype must come from `mp_policy.param_dtype` (falling back to the parameter's own dtype when that is `None` or the parameter is not floating point, matching `FSDPParam.init_dtype_attrs`, `_fsdp_param.py` line 801).
- `_fully_shard.py`: `FSDPModule._get_fsdp_state()` (line 881) returns the module's `FSDPState`; `state._fsdp_param_groups` is a list (one group per process group, `_fsdp_init.py` `_init_param_group` line 433), and a transformer block with EP has two groups (dense and expert). `fully_shard([model.lm_head, final_module])` in `setup_fsdp` attaches one shared state to both modules (`_fsdp_state.py` lines 112-113), so iterating `model.modules()` meets that state twice: deduplicate states by identity.

## Design

New file `src/prime_rl/trainer/fsdp_padding.py`. Small pure functions plus one function that reads FSDP internals, so the arithmetic and formatting are testable without a process group.

1. `padding_numel(shape: tuple[int, ...], shard_dim: int, shard_size: int) -> int`: pure. With `n = shape[shard_dim]` and `rest` = product of the other dims, returns `(ceil(n / shard_size) * shard_size - n) * rest`. This is `torch.chunk` padding: chunk size `ceil(n / S)`, every rank padded to it. Returns 0 when `n == 0` or `shard_size == 1`. Put the requested torch 2.16 comment directly above this function (wording in "Code comment" below).
2. `@dataclass(frozen=True) class ParamPadding` with fields `fqn: str`, `shape: tuple[int, ...]` (the `_orig_size`, i.e. the per-EP/TP-rank shape FSDP shards), `shard_dim: int`, `shard_size: int`, `all_gather_itemsize: int` (bytes per element of the all-gather dtype), and properties `numel` (product of `shape`), `padded_numel` (`padding_numel(shape, shard_dim, shard_size)`) and `percent_extra` (`100 * padded_numel / numel`, 0 when `numel == 0`).
3. `collect_fsdp_padding(model: nn.Module) -> list[ParamPadding]`: one entry for every FSDP-managed parameter, padded or not (the total needs the denominator). All attribute reads of FSDP internals live here (or in one private helper it calls), so a torch upgrade touches one place:
   - Walk `model.modules()`, keep `isinstance(module, FSDPModule)`, get `module._get_fsdp_state()`, deduplicate states by `id`.
   - For each `fsdp_param_group` in `state._fsdp_param_groups` and each `fsdp_param` in `fsdp_param_group.fsdp_params`: shape `tuple(fsdp_param._orig_size)`, shard dim `fsdp_param.fsdp_placement.dim`, shard size `fsdp_param.mesh_info.shard_mesh_size` if `isinstance(fsdp_param.mesh_info, FSDPMeshInfo)` else 1, itemsize from `fsdp_param_group.mp_policy.param_dtype` as described above, FQN from the identity map of `model.named_parameters()` keyed on `fsdp_param.sharded_param`.
   - Cross-check the formula against what FSDP allocated: for every parameter, assert `padding_numel(shape, shard_dim, shard_size) == fsdp_param.padded_sharded_param_size.numel() * shard_size - fsdp_param._orig_size.numel()` and raise with the FQN on a mismatch. If a torch upgrade changes how FSDP pads (for example uneven sharding on dims > 0 in torch 2.16), the report then fails loudly instead of printing wrong numbers.
   - A parameter that FSDP manages but `named_parameters()` does not list is a bug: raise (do not skip silently). Do not wrap the internal reads in try/except; per `AGENTS.md`, errors propagate, and the fake process group test below catches attribute changes on a torch upgrade.
   - Return entries in `named_parameters()` order.
4. `format_padding_report(entries: list[ParamPadding]) -> str | None`: pure. Returns `None` when no entry has `padded_numel > 0` (including an empty list). Otherwise returns a multi-line string:
   - One row per group of padded entries. Group key: the FQN with every all-digit path component replaced by `*` (so `model.layers.3.mlp.experts.down_proj` becomes `model.layers.*.mlp.experts.down_proj`), plus `shape`, `shard_dim` and `shard_size`, so layers with different shapes or meshes stay on separate rows. Each row shows the FQN pattern, the count of parameters in the group, the shape, the shard dim, the shard size, the padded elements per parameter, the percent extra, and the group's total padded elements (count times per-parameter padding).
   - Rows sorted by group total padded elements, descending, so the costliest parameters come first.
   - A final total line: total padded elements, their percent of all FSDP-managed elements (sum of `numel` over every entry, padded or not), and the extra bytes for one all-gather of every FSDP unit (sum of `padded_numel * all_gather_itemsize`). The denominator is the elements each rank all-gathers in one full pass: full dense parameters plus its EP rank's local experts.
   - Label what the numbers mean. `padded_numel` is padding in the all-gathered (unsharded) tensor, which every rank in the shard group receives on each all-gather and sends on each reduce-scatter. Each rank's persistent sharded storage holds only about `padded_numel / shard_size` of it, and optimizer state lives on the unpadded view, so it adds none. Without a label, a reader takes 12582912 padded elements as per-rank memory and overestimates it by the shard size. Head the columns and the total line with wording like "padded elements per all-gather" and say once in the header that each rank stores about 1/shard_size of that.
   - Exact layout is up to the implementer; keep it readable in a terminal and free of em or en dashes.
5. `report_fsdp_padding(model: nn.Module) -> None`: if `get_world().is_master` (`src/prime_rl/trainer/world.py`), compute `format_padding_report(collect_fsdp_padding(model))` and, if it is not `None`, log it once with `get_logger().info(...)` (`src/prime_rl/utils/logger.py`). Every rank computes identical padding (it depends only on shapes and shard sizes), so logging on rank 0 is enough. Use `info`, not `warning`: small parameters (norms, biases) pad in many layouts, and a warning on most runs would be noise.

Call site: `src/prime_rl/trainer/model.py`, `setup_fsdp` (line 507). Call `report_fsdp_padding(model)` right after `model.set_reduce_scatter_max_input_buffers(config.reduce_scatter_max_input_buffers)` (line 645) and before `if not parallel_dims.ep_enabled: return` (line 647). Calling it at the literal end of `setup_fsdp` would skip every non-EP run because of that early return. At that point every `fully_shard` call (vision encoder, n-gram tables, FP32 modules, transformer blocks, embedding, `lm_head` plus final norm, root) has run, and only prefetch wiring remains. `setup_fsdp` is called once, from `setup_model` (line 1129).

### Code comment

The user explicitly asked for one short comment; per `AGENTS.md` keep it targeted. Put it above `padding_numel` in `src/prime_rl/trainer/fsdp_padding.py`, along these lines:

```python
# torch 2.16 adds uneven sharding on dims > 0 (pytorch/pytorch#203465): after upgrading, revisit which dim each parameter is sharded on.
```

Public functions get one-sentence docstrings, matching `src/prime_rl/trainer/model.py`. No other comments.

## Tests

New file `tests/unit/train/test_fsdp_padding.py`. The user asked for full, robust testing, which is why this adds a test file despite `AGENTS.md`'s conservative default. Plain functions with pytest fixtures and `pytest.mark.parametrize`; no GPU needed, so no `gpu` marker.

### Pure arithmetic and formatting (no process group)

- `padding_numel` against FSDP's own chunking: for every `n` in `range(0, 41)` and `shard_size` in `range(1, 17)`, and for a 1-D, 2-D and 3-D shape with `n` on the shard dim, assert `padding_numel(shape, 0, S) == _chunk_with_empty(torch.empty(shape, device="meta"), S, dim=0)[0].numel() * S - prod(shape)`, importing `_chunk_with_empty` from `torch.distributed.fsdp._fully_shard._fsdp_common`. This pins the formula to the exact function FSDP uses. Also cover `shard_dim=1` with an evenly dividing size (padding 0).
- Hand-computed cases, each asserting the exact number: even split (`(24, 8)`, `S=12` gives 0); the expert example (`(16, 8, 4)`, `S=12` gives `8 * 32 = 256`, percent extra 50.0); fewer rows than ranks (`(5, 3)`, `S=8` gives `3 * 3 = 9`); `S=1` gives 0; zero rows gives 0; the dense example (`(2048, 4096)`, `S=96` gives `64 * 4096 = 262144`).
- `ParamPadding.percent_extra` and `numel` for the cases above, including `numel == 0`.
- `format_padding_report`:
  - Returns `None` for an empty list and for a list where nothing pads.
  - Groups `model.layers.0.mlp.experts.down_proj` and `model.layers.1.mlp.experts.down_proj` (same shape and shard size) into one row with count 2 and the doubled group total; keeps a same-pattern entry with a different shape on its own row.
  - Orders rows by group total, descending.
  - The total line carries the exact total padded elements, the percent of all entries' `numel` (unpadded entries included in the denominator), and the exact byte count for mixed itemsizes (for example one bf16 and one fp32 entry).
  - The set of rows is exactly the padded groups: parse the FQN pattern out of each row line and compare the set to the expected starred patterns. A plain "unpadded FQN not in text" check is too weak, because rows print starred patterns (a layered unpadded name like `model.layers.0.attn.weight` never appears verbatim anyway), and it can fail spuriously when an unpadded name is a substring of a padded one (`norm.weight` inside `model.norm.weight`).
  - The label text for "per all-gather" from the design is present.
  Assert on the specific numbers as they appear in the text (format the expected numbers the same way the implementation does), not on the full string, so harmless layout changes do not break the test.

### Fake process group against FSDP's real padded sizes

These tests run `fully_shard` for real, in one process, with `torch.distributed`'s fake backend: `dist.init_process_group("fake", store=FakeStore(), rank=rank, world_size=world_size)` (`FakeStore` from `torch.testing._internal.distributed.fake_pg`; importing that module registers the `fake` backend). Collectives do nothing, which is fine because sharding metadata is computed locally. Use a function-scoped fixture that initializes the group and calls `dist.destroy_process_group()` on teardown, since other test modules in the same pytest process create their own groups.

Build meshes the way prime-rl does: construct `ParallelDims(dp_replicate=..., dp_shard=..., cp=1, pp=1, ep=..., world_size=...)` (`src/prime_rl/trainer/parallel_dims.py`) with `monkeypatch.setattr(prime_rl.trainer.parallel_dims, "device_type", "cpu")` so the meshes are CPU meshes (the module default is `"cuda"`). Use meta-device parameters so large shapes cost no memory (`_move_states_to_device` in `_fsdp_init.py` leaves meta tensors on meta).

Toy model (defined in the test file): an `nn.Module` with `embed` (a `[V, H]` parameter), `layers` (an `nn.ModuleList` of blocks, each with a dense projection, a 1-D norm weight, and an `experts` submodule holding `gate_proj [E, I, H]`, `up_proj [E, I, H]`, `down_proj [E, H, I]` named like `GroupedExperts` in `src/prime_rl/trainer/models/layers/moe.py`), a final `norm` and an `lm_head`. With EP, replace each expert parameter by `nn.Parameter(DTensor.from_local(torch.empty(E_local, ..., device="meta"), parallel_dims.get_mesh("ep"), [Shard(0)], run_check=False))`. Shard it like `setup_fsdp` does:

- each block: `fully_shard(block, mesh=parallel_dims.get_mesh("hsdp"), shard_placement_fn=...)`, with `_expert_shard_placement_fn(block.experts, expert_mesh_info, base_fn)` from `src/prime_rl/trainer/model.py` when EP is on, and `expert_mesh_info = _get_mesh_info(world_mesh[("dp_replicate", "dp_shard_mod_ep")])` (drop `"dp_replicate"` without HSDP), exactly as `setup_fsdp` builds it;
- `fully_shard([model.lm_head, model.norm], ...)` as one call, to exercise the shared-state deduplication;
- `fully_shard(model, ...)` for the root (this also covers `embed`).

Cases (parametrize):

1. FSDP only, `world_size=12`: shapes chosen so some parameters pad and some do not.
2. EP, `world_size=96`, `ep=8` (so `S = dp_shard_mod_ep = 12`) with Qwen3-30B-A3B expert shapes (128 experts, so `E_local = 16`; `H = 2048`; `I = 768`): each expert matrix pads 8 experts, `8 * 768 * 2048 = 12582912` elements, 50.0% extra, while the dense parameters shard over all 96 ranks.
3. HSDP plus EP, `dp_replicate=2`, `world_size=192`, `ep=8`: the expert shard size is still 12 and the reported padding equals case 2 (replicas add no padding).
4. A parameter whose placement fn returns `Shard(1)` with dim 1 divisible by the shard size but dim 0 not: reported padding is 0, proving the report uses `fsdp_placement.dim`, not dim 0.
5. Rank independence: run case 2 at `rank=0` and at the last rank; the reported entries are identical (the last ranks hold only padding, but every rank stores `padded_sharded_param_size`).

Assertions in each case:

- `collect_fsdp_padding(model)` lists every FSDP-managed parameter exactly once, and its FQNs equal `[name for name, _ in model.named_parameters()]`.
- For every entry, `entry.padded_numel == fsdp_param.padded_sharded_param_size.numel() * shard_size - fsdp_param._orig_size.numel()`, reading the `FSDPParam` objects independently in the test. This is the check against FSDP's actual padded sizes.
- The set of padded FQNs and their padded counts equal the hand-computed expectations above.
- The expert entries' `shape` is the per-EP-rank shape (`E_local` on dim 0) and their `shard_size` is `dp_shard_mod_ep`, not the dense shard size.
- `format_padding_report` on the result contains each padded FQN pattern and the expected total.

### Logging behaviour

- With a model where nothing pads (all dim-0 sizes divisible by the shard size), `report_fsdp_padding(model)` logs nothing: monkeypatch `prime_rl.trainer.fsdp_padding.get_logger` to return a recording stub and assert it received no calls. This is the "nothing printed when no parameter pads" requirement.
- With a padding model, it logs exactly once, at `info`, and the message equals `format_padding_report(collect_fsdp_padding(model))`.
- Call site: one test drives the real `setup_fsdp` (`src/prime_rl/trainer/model.py`) under the fake process group, so moving the call below the `if not parallel_dims.ep_enabled: return` early return (line 647) fails a test. Shape the toy like a prime-rl model: `model.model.embed_tokens`, `model.model.layers`, `model.model.norm`, `model.lm_head`, and `model.config.tie_word_embeddings = False` (`setup_fsdp` reads these through `get_language_model` in `src/prime_rl/trainer/vlm.py` and at line 613). For the EP case each block's `mlp` must be a real `MoE` (the EP path checks `isinstance(block_mlp, MoE)`, line 592); build it on meta with `MoE.from_args(MoEArgs(...), ...)` (`src/prime_rl/trainer/models/layers/moe.py`) and swap its expert parameters for EP DTensors as above. Pass a `ModelConfig` (`prime_rl.configs.trainer`) with defaults (`setup_fsdp` reads `reduce_dtype`, `fusions.shard_fused_on_dim1`, `reshard_after_forward`, `vlm`, `reduce_scatter_max_input_buffers`). Parametrize over ep 1 and ep 8, stub the logger, and assert exactly one report in each. If a default `ModelConfig` or a meta `MoE` turns out to need more than a few lines of setup, report that to the user instead of dropping the test.
- On a non-master rank (`monkeypatch.setenv("RANK", "1")`, `WORLD_SIZE` large enough, and reset the world singleton with `prime_rl.trainer.world.reset_world()`; the autouse `setup_world` fixture in `tests/conftest.py` resets it after the test), it logs nothing even when parameters pad.

## Implementation steps

1. Feasibility check, inside a Slurm allocation: a throwaway script (in `~/tmp/`, not the repo) that initializes the fake process group at world size 96, builds `ParallelDims(dp_replicate=1, dp_shard=96, cp=1, pp=1, ep=8, world_size=96)` on CPU, applies `fully_shard` to a meta toy block with an EP DTensor expert parameter through `_expert_shard_placement_fn`, and prints each `FSDPParam`'s `_orig_size`, `padded_sharded_param_size` and `mesh_info.shard_mesh_size`. If multi-dim CPU meshes or meta DTensors do not work under the fake backend, stop and report what failed before choosing a workaround (for example a `cuda` device mesh under the fake backend in a GPU allocation, with the `gpu` marker).
2. Write `src/prime_rl/trainer/fsdp_padding.py` (pure functions, then `collect_fsdp_padding`, then `report_fsdp_padding`) and the pure tests; run `uv run pytest tests/unit/train/test_fsdp_padding.py`.
3. Add the fake process group and logging tests; run them.
4. Add the call in `setup_fsdp` (`src/prime_rl/trainer/model.py`, after line 645, before the EP early return).
5. Smoke check on a GPU allocation with a small MoE config whose `E_local` does not divide by `dp_shard_mod_ep` (or a dense config where some dim-0 size does not divide by the FSDP size): the trainer log shows one padding summary on rank 0 with plausible numbers; with a layout that divides evenly, it shows none.
6. `uv run ruff check` and `uv run ruff format --check` on the changed files (the hooks are in `.pre-commit-config.yaml`, the CI job in `.github/workflows/style.yml`).
7. Commits in conventional style with scope, e.g. `feat(trainer): report FSDP padding at startup` and `test(trainer): cover the FSDP padding report`; then the final commit removing `PLAN.md`.

## Out of scope

- Changing any shard placement or removing padding (see `feat/fsdp-expert-rows`).
- Config flags to disable the report (it is one log message at startup).
- Touching `optimization_dtype` / `reduce_dtype` or any other numerical setting.
