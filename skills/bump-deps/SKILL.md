---
name: bump-deps
description: How to bump a core dependency of prime-rl - the method every bump shares, and which sub-skill or notes to use per dependency. Use when upgrading vLLM, torch, FlashInfer, nvidia-cudnn-frontend, transformers or a `deps/` submodule, or when reviewing such a bump. Routes vLLM to bump-vllm.
---

# Bump a core dependency

Choose the dependency first, then apply the shared method below.

- **Inference engine**
  - **vLLM**: see `bump-vllm/SKILL.md`. It has the most patches and its own GPU validation.
- **Compute stack**
  - **torch**: vLLM pins it exactly, so it normally moves with vLLM. The `prime-kernels`, `deep-ep`,
    `deep-select` and `torchao` wheels must be rebuilt for it first (see the `kernels` skill). Almost
    every file imports torch, so work from the other sections of `check_bump.py`, not its file list. The
    check reads Python only: it does not see changes in `torch._C` or in op schemas.
  - **FlashInfer**: vLLM pins `flashinfer-python`. Move `flashinfer-cubin` and `flashinfer-jit-cache` to
    the same version.
  - **nvidia-cudnn-frontend**: `trainer/models/kernels/cudnn_dsa_patch.py` patches its private API. Run
    `tests/unit/train/models/test_cudnn_dsa_call_contract.py` and the DSA cases of
    `tests/unit/train/models/test_vllm_parity.py`.
- **Modeling**
  - **transformers**: stay inside the range in vLLM's `Requires-Dist`.
- **Submodules**
  - **verifiers, renderers** (`deps/`): read `git -C deps/<name> log -p <old>..<new>` for API changes, then
    move the submodule commit.

When a dependency needs more than a few lines, give it its own sub-skill next to `bump-vllm`.

## Shared method

### Compare the two versions

`check_bump.py` compares the Python sources of two versions with prime-rl's use of them. It takes an
import name and two wheels, or two directories that hold the package:

```bash
uv run --no-project python -I skills/bump-deps/check_bump.py <package> <old> <new>
```

Run it before you change code, and again at the end. Resolve every entry:

| Section | What to do |
|---|---|
| Files that import or patch | This is the audit scope. Read each file. |
| Removed names, unresolved imports | Find the new name or path. A private method called through `self` fails only when that path runs. |
| Also defined in prime-rl | Skim for real hits, such as a subclass hook that upstream renamed. |
| Targets that are gone | Upstream no longer calls the patched method. Retarget or delete the patch. |
| Targets in neither version | Nothing upstream calls the attribute. This is a bug unless our own code reads it, e.g. a cleanup hook that never runs. |
| Changed parameters, fixed list | The patch raises `TypeError` once upstream passes the new argument. Take `*args, **kwargs` and forward them. |
| Changed parameters, forwarded | Check that the patch does not read an argument whose meaning or position changed. |
| Same parameters, changed body | Diff the upstream body. A full replacement misses the upstream change. A wrapper may rely on a return type or side effect that changed. |

The check compares names, not types. It misses an attribute that moved off one class and still exists
on another, and a changed return value. For each file in scope, also read the upstream diff of the
classes it uses. Short package names give more false alarms.

### Delete or keep each patch, with evidence

- **Delete** a patch only when the new version contains the fix and the patch's test passes without it.
  If upstream covers part of the fix, keep only the rest.
- **Keep** a patch only when it is still needed. Turn it into a no-op and show that its test fails. Put
  the result in the PR's `Change removed | Result` table.

### Refresh pins and comments

Update these in `pyproject.toml`:

- the version, and each wheel URL in `[tool.uv.sources]` (x86_64 and aarch64)
- `override-dependencies`: drop each override whose reason is gone
- `[tool.uv.exclude-newer-package]`: add packages inside the cooldown window, and drop exemptions that
  are no longer needed

Grep for the old version and fix or delete each stale comment. Then run `uv lock` and `uv lock --check`.

### Migrate configs

When a patch or an env var becomes an upstream option, add a typed config field and remove the old
path. Update every recipe that set it. An env var that nothing reads is ignored silently, so list the
change under `## Breaking` in the PR with its migration. Production configs live outside this repo: name
the ones that need the change, or ask the user where they are.

### Report

Report each check in the PR with the commit it ran on. Rerun a check when a later commit touches its
path.
