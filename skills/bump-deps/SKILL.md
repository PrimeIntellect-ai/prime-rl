---
name: bump-deps
description: How to bump a core dependency of prime-rl, starting with vLLM - audit every patch against the new version, drop what upstream covers, refresh pins, migrate configs, and validate on GPUs. Use when upgrading vLLM, torch, FlashInfer, nvidia-cudnn-frontend, transformers or a `deps/` submodule, or when reviewing such a bump.
---

# Bump a core dependency

prime-rl patches vLLM's private code in many places, and most of it fails only at runtime, on one
deployment shape. A green CI does not prove a bump. Work through the steps in order: the static
checks take a minute and find breaks that otherwise surface on a cluster.

The steps are written for vLLM. [Other dependencies](#other-dependencies) says what differs.

## 1. Compare the two versions

Download both wheels and run the check:

```bash
gh release download v<old> --repo vllm-project/vllm -p 'vllm-*x86_64.whl' -D /tmp/vllm-old
gh release download v<new> --repo vllm-project/vllm -p 'vllm-*x86_64.whl' -D /tmp/vllm-new
uv run --no-project python -I skills/bump-deps/check_bump.py vllm /tmp/vllm-old/*.whl /tmp/vllm-new/*.whl
```

Run it before you change code, and again at the end. `--src` points it at another checkout. Resolve
every entry:

| Section | What to do |
|---|---|
| Files that import or patch | This is the audit scope. Read each file, not only `inference/patches.py` and `inference/vllm/`. |
| Removed names, unresolved imports | Find the new name or path. A private method called through `self` fails only when that path runs. |
| Also defined in prime-rl | Skim for real hits, such as a subclass hook that upstream renamed. |
| Targets that are gone | Upstream no longer calls the patched method. Retarget or delete the patch. |
| Targets in neither version | Nothing upstream calls the attribute. This is a bug unless our own code reads it, e.g. a cleanup hook that never runs. |
| Changed parameters, fixed list | The patch raises `TypeError` once upstream passes the new argument. Take `*args, **kwargs` and forward them. |
| Changed parameters, forwarded | Check that the patch does not read an argument whose meaning or position changed. |
| Same parameters, changed body | Diff the upstream body. A full replacement misses the upstream change. A wrapper may rely on a return type or side effect that changed. |

The check compares names, not types. It misses an attribute that moved off one class and still exists
on another, and a changed return value. For each file in scope, also read the upstream diff of the
classes it uses.

## 2. Check each backport against the tag

List the vLLM PRs that the code cites:

```bash
git grep -nE 'vllm(-project/vllm)?#[0-9]+|vllm/(pull|issues)/[0-9]+' -- src packages recipes tests pyproject.toml
```

For each merged PR, ask whether the release contains it:

```bash
sha=$(gh api repos/vllm-project/vllm/pulls/<pr> --jq 'select(.merged).merge_commit_sha')
gh api repos/vllm-project/vllm/compare/v<new>...$sha --jq .status
```

`behind` or `identical` means included. `diverged` or `ahead` means not included. Do not infer this from
dates: a PR merged before the release can miss its branch cut. Also read how the PR landed, because
the merged version can differ from the backport.

## 3. Delete or keep each patch, with evidence

- **Delete** a patch only when the tag contains the fix and the patch's test passes without it. If
  upstream covers part of the fix, keep only the rest.
- **Keep** a patch only when it is still needed. Turn it into a no-op and show that its test fails. Put
  the result in the PR's `Change removed | Result` table.
- When upstream ships its own version of something we vendor (kernels, a model), compare parity with
  the trainer on both Hopper and Blackwell before you switch. Native code can match the trainer worse
  on one of them.

## 4. Refresh pins and comments

Diff the pins of the two wheels:

```bash
diff <(unzip -p /tmp/vllm-old/*.whl '*/METADATA' | grep ^Requires-Dist | sort) \
     <(unzip -p /tmp/vllm-new/*.whl '*/METADATA' | grep ^Requires-Dist | sort)
```

Then update `pyproject.toml`:

- the version floor and both wheel URLs (x86_64 and aarch64) in `[tool.uv.sources]`
- the packages vLLM pins that we pin too: torch, FlashInfer (with `flashinfer-cubin` and
  `flashinfer-jit-cache`), `nvidia-cudnn-frontend`, `nvidia-cutlass-dsl`
- `override-dependencies`: drop each override whose reason is gone
- `[tool.uv.exclude-newer-package]`: add packages inside the cooldown window, and drop exemptions that
  are no longer needed

Grep for the old version (`git grep -nF '0.<old minor>'`) and fix or delete each stale comment. Then run
`uv lock` and `uv lock --check`.

## 5. Migrate configs

When a patch or an env var becomes a vLLM option, add a typed config field and remove the old path.
Update every recipe that set it. An env var that nothing reads is ignored silently, so list the change
under `## Breaking` in the PR with its migration. Production configs live outside this repo: name the
ones that need the change, or ask the user where they are.

## 6. Validate on GPUs

1. **Full suite**: apply the `gpu-ci` label to the PR. It runs every GPU test on Modal H100s, including
   `tests/unit/train/models/test_vllm_parity.py`. Compare the logprob differences with `main`, not only
   with the tolerances.
2. **Parity on B200**: run the same test on a B200 node. Kernels differ per architecture, so a Hopper
   pass says nothing about Blackwell.
3. **P/D probe on B200**: CI has no disaggregated deployment, so run the probe below.

The B200 cluster has a two-node dev reservation: set `partition = "dev"` and `account = "dev"` under
`[slurm]`, and export `SBATCH_RESERVATION=dev` before you submit.

### P/D probe

Serve a small MoE with `uv run inference`: one prefill and one decode node. Copy the `[deployment]`,
`[vllm]` and KV settings from the production RL config. The probe covers only the paths its config
turns on, so enable every option production uses (bidirectional KV transfer and its spill, sampling
masks, speculative decoding).

Send requests as the orchestrator does:

- Call `renderers.client.generate` with the production sampling. Pass the session in the
  `x-session-id` header: the router pins the session by it.
- Set `extra_args = {"prl_replay": True}` when `top_p` or `top_k` truncates. Without it, the response
  holds no replayed sampling support and the probe skips that path.
- Run at least three turns per session, with the previous turns in the prompt. Only a later turn reads
  KV back from decode.
- Between two turns, run the weight update from `src/prime_rl/orchestrator/clients.py`: `/pause` prefill,
  then decode (`mode=keep`, `clear_cache=false`), `/update_weights` on all engines, `/resume`. Send
  `weight_version` next to `weight_dir`: the endpoint requires it.

Find the roles by probing: prefill runs on the node that serves the router port. The order of
`scontrol show hostnames` does not tell you.

Pass means: every request succeeds in every turn, each completion token has a logprob and a support
row, and no engine log holds a `Traceback`.

Report each check in the PR with the commit it ran on. Rerun a check when a later commit touches its
path.

## Other dependencies

The method is the same: compare versions, check backports, refresh pins, validate on GPUs.
`check_bump.py` takes any import name, and a directory in place of a wheel. Short package names give
more false alarms. Add what you learn from a bump here.

- **torch**: vLLM pins it exactly, so it normally moves with vLLM. The `prime-kernels`, `deep-ep`,
  `deep-select` and `torchao` wheels must be rebuilt for it first (see the `kernels` skill).
- **FlashInfer**: vLLM pins `flashinfer-python`. Move the cubin and jit-cache wheels to the same version.
- **nvidia-cudnn-frontend**: `trainer/models/kernels/cudnn_dsa_patch.py` patches its private API. Run
  `tests/unit/train/models/test_cudnn_dsa_call_contract.py` and the DSA cases of the parity test.
- **transformers**: stay inside the range in vLLM's `Requires-Dist`.
- **`deps/` submodules** (verifiers, renderers): read `git -C deps/<name> log -p <old>..<new>` for API
  changes, then move the submodule commit.
