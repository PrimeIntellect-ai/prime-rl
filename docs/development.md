# Development

This page covers workflows for developing on `prime-rl` itself — running the test suite, contributing changes, and adding new model architectures with the small-scale tooling we use to iterate on MoE families without booting up a 100B+ run.

## Table of Contents

- [Test Suite](#test-suite)
  - [Layout](#layout)
  - [Running Tests Locally](#running-tests-locally)
  - [CI Workflows](#ci-workflows)
  - [Markers](#markers)
- [Running a Branch on Model Factory](#running-a-branch-on-model-factory)
- [Pre-Commit Hooks](#pre-commit-hooks)
- [Adding a New Model](#adding-a-new-model)
  - [Implement the Modeling Code](#implement-the-modeling-code)
  - [Register a Mini Preset](#register-a-mini-preset)
  - [Run the Smoke Test](#run-the-smoke-test)
- [Adding a Custom VLM Implementation](#adding-a-custom-vlm-implementation)

## Test Suite

The test suite is split into three tiers.

### Layout

- **`tests/unit/`** — fast-running, hermetic tests for isolated logic: config parsing and validation, advantage / loss / scheduler / packer math, individual dataset paths, model-conversion roundtrips, etc. Tests that need a GPU are tagged with the `gpu` marker.
- **`tests/integration/`** — full-stack RL/SFT runs on a tiny model end-to-end through inference + orchestrator + trainer.
- **`tests/regression/`** — nightly regression suites: `test_parallel_invariance.py`, which checks that DP/CP/EP layouts train the same first step as a single GPU, and evals from `configs/eval/` compared against `baselines/eval/`.

### Running Tests Locally

```bash
uv run pytest -v                                           # everything
uv run pytest tests/unit -v                                # unit only
uv run pytest tests/integration -v                         # integration only
uv run pytest -v -m "not gpu"                              # CPU-only subset (mirrors CPU CI)
uv run pytest -v -m gpu                                    # GPU-only subset
uv run pytest tests/unit tests/integration -m tiny -v      # fast GPU subset (mirrors the Tiny (GPU) job)
uvx modal run scripts/modal_ci.py --suite tiny             # the Tiny (GPU) job itself, on Modal
uvx modal run scripts/modal_ci.py --suite full --groups rest  # one group of the full GPU suite, on Modal
python scripts/gpu_ci.py --suite full --base origin/main   # the groups your changes can break
uv run pytest tests/integration/test_reverse_text.py -vvs  # one specific scenario
uv run playwright install --only-shell chromium            # browser for the integration dashboard smoke tests
```

### CI Workflows

| Workflow | Trigger | What runs | Where |
|---|---|---|---|
| [`tests.yml`](https://github.com/PrimeIntellect-ai/prime-rl/blob/main/.github/workflows/tests.yml) | CPU jobs: every PR + push to `main`. `gsm8k_eval`: relevant changes in non-draft PRs, every push to `main`, manual dispatch | CPU: `pytest tests/unit -m "not gpu"`, plus a slim-wheel install check that `prime-rl-configs` imports cleanly without heavy deps (no torch / vllm / transformers / wandb / verifiers / datasets / liger / loguru in `sys.modules`). Separate hosted `gsm8k_eval` job | `ubuntu-latest` |
| [`gpu-tiny.yml`](https://github.com/PrimeIntellect-ai/prime-rl/blob/main/.github/workflows/gpu-tiny.yml) | Every push to a non-draft PR from this repo (opened, synchronized, reopened, marked ready for review). Also manual dispatch | `Tiny (GPU)`: the fast GPU subset, `pytest tests/unit tests/integration -m tiny` (distributed invariance, offloading and checkpointing, GPU loss tests, short RL and SFT runs): the test groups of `scripts/gpu_ci.py` the PR's changes can break | Modal, one 2xH100 container, started from `ubuntu-latest` |
| [`gpu.yml`](https://github.com/PrimeIntellect-ai/prime-rl/blob/main/.github/workflows/gpu.yml) | On a PR: applying the `gpu-ci` label (Triage or higher). Also every merge to `main`, 02:00 PST daily and manual dispatch | The full GPU suite, `pytest tests/unit tests/integration -m gpu`, as the test groups of `scripts/gpu_ci.py`: one per integration test, the slowest unit test files on their own, the rest, and the tests whose kernels differ on Blackwell (`b200-*`). A PR runs the groups its changes can break, a merge those the changes since the last passing run can break, the nightly and manual runs every group | Modal, one container per GPU type (2xH100, 2xB200) and more for the groups with `containers`, started from `ubuntu-latest` |
| [`regression.yml`](https://github.com/PrimeIntellect-ai/prime-rl/blob/main/.github/workflows/regression.yml) | 03:00 PST daily + manual `workflow_dispatch` (`suite` picks one suite; `eval_config` picks one eval config); `eval` also on PRs that touch it | `parallel`: `tests/regression/test_parallel_invariance.py`. `modelexpress`: `tests/integration/test_modelexpress_bit_exact.py` on 4 machines of 8xH100 and 4 of 8xB200, every architecture in several trainer and engine layouts. `eval`: every `tests/regression/configs/eval/*.toml` (gsm8k, PI-AutomationBench, PI-TerminalBench2.1) against Prime Inference, one at a time, each compared against its baseline in `tests/regression/baselines/eval/`. Nightly and manual runs post one Slack message per config through the `SLACK_WEBHOOK_URL` secret | `eval`: `ubuntu-latest`. `parallel` (4xH100) and `modelexpress`: Modal, started from `ubuntu-latest` |

Every push to a non-draft PR runs the `Tiny (GPU)` job, and a newer push cancels the PR's queued or in-flight Tiny run. Draft PRs run no GPU jobs. Each GPU workflow runs only the test groups that use a changed file: the modules their tests import, directly or not, the modules of the processes they launch, and the configs and submodules both read (`scripts/gpu_ci.py`, which follows the imports in the source). A change to `uv.lock`, `pyproject.toml` or the GPU CI itself runs every group, and the nightly run of every group catches what a selection misses. The groups of a GPU type run side by side in one Modal container, as many at once as fit the GPU memory, since their tests spend most of their time in imports and compiles on the CPU. A group with `containers` runs in that many others. To run the full GPU suite on a PR's current commit, apply the `gpu-ci` label (drafts included). The workflow removes the label when it starts, so re-apply it to run again after new pushes or to retry. A new label trigger cancels the PR's queued or in-flight full-suite run. The full suite runs one at a time per GPU type across PRs and `main`, so that Tiny runs keep enough GPUs: a run waits for the one in progress, and a newer waiting run replaces an older one (re-apply the label). Fork PRs cannot run GPU CI: a maintainer can push the branch to this repo and label that PR. A PR with merge conflicts cannot run it until the conflicts are resolved.

### Markers

Three pytest markers are declared in `pyproject.toml` (`addopts = "--strict-markers"`):

- `gpu` — gate a test that needs CUDA. CPU CI uses `-m "not gpu"`; the `Full (GPU)` job runs every `gpu` test. A GPU test in a file that no group in `scripts/gpu_ci.py` lists runs in the full suite's `rest` group, so a test file that takes minutes of its own gets a new group there, with the GPU memory it needs (`vram`). A test of a kernel that only runs on Blackwell, or takes another code path there, also goes into a `b200-*` group.
- `slow` — gate a test that's expensive enough you'd usually skip it locally. Deselect with `-m "not slow"`.
- `tiny` — add a GPU test to the fast subset that the `Tiny (GPU)` job runs on Modal for every push to a non-draft PR: distributed invariance, offloading and checkpointing, the GPU loss tests, and short RL and SFT runs. `scripts/modal_ci.py` runs the test groups side by side, so the job takes about as long as its slowest group, the RL run. A tiny test in a file that no group lists runs in the `rest` group, so a test that needs 2 GPUs or minutes of its own gets a new group there. Check the test's time with `--durations=0` before marking it.

## Running a Branch on Model Factory

Python changes don't need an image build. Push your commit to this repo and pass it with `--ref`: each pod of the run fetches it and installs it over the prebuilt image before its process starts.

```bash
git push origin HEAD
prime train validate rl.toml --ref "$(git rev-parse HEAD)"   # checks access and config, creates no run
prime train run rl.toml --ref "$(git rev-parse HEAD)"
```

`--ref` takes a branch, tag or commit, and `--pr <number>` takes the head of an open PR. `prime train run --help` doesn't list either flag. Your team needs source-ref access from Prime and its own dedicated cluster; without access, `validate` fails with a 403. To check what a run is using, look for `source overlay at <commit>` at the start of a pod's log.

You need an image build ([`image.yml`](https://github.com/PrimeIntellect-ai/prime-rl/blob/main/.github/workflows/image.yml)) only when you change:

- a package that the overlay can't rebuild, such as torch, vLLM, flash-attn or `prime-kernels`. The pod stops at startup and names the package. The full list is `HEAVY` in [`docker-entrypoint.sh`](https://github.com/PrimeIntellect-ai/prime-rl/blob/main/scripts/docker-entrypoint.sh).
- system packages, CUDA or the entrypoint itself.

Every new commit still means new pods and another model load. To edit and rerun quickly, work on a GPU machine or [SLURM](scaling.md#slurm) first. Before a long Model Factory run, do a short one on the same commit that saves a checkpoint and resumes from it, since startup, networking, storage and restarts work differently there.

For submodules, private code and custom environments, see [custom code](https://github.com/PrimeIntellect-ai/prime-rl/blob/main/skills/model-factory/references/custom-code.md).

## Pre-Commit Hooks

Install the [pre-commit](https://pre-commit.com) hooks before your first commit so ruff check + format run on staged Python files automatically:

```bash
uv run pre-commit install
```

## Adding a New Model

Bringing up a new model family is three steps: implement the modeling code, register a mini preset, and run the smoke test. The preset and smoke test let you iterate on the modeling code at ~0.5B scale on 1–2 GPUs instead of paying the cost of the full-size model — useful for catching bugs in modeling code, state-dict conversions, and pipeline integration before scaling.

### Implement the Modeling Code

Drop the modeling code under `src/prime_rl/trainer/models/<arch>/`, mirroring an existing family (`glm4_moe/` or `qwen3_moe/` are good starting points). A model family provides:

- **Config**: a subclass of HF `PretrainedConfig`, so the `config.json` the trainer writes stays loadable by vLLM.
- **Model**: an inner model and a `*ForCausalLM`, both subclassing `PreTrainedModelPrimeRL` (`models/base.py`, a plain `nn.Module`) and ending `__init__` with `self.post_init()`, which initializes the weights off the meta device and then ties them. The inner model returns the output dataclasses from `models/base.py`.
- **Tying**: set `supports_tied_word_embeddings = True` on the `*ForCausalLM` if the architecture allows tying `lm_head` to the input embeddings. The config's `tie_word_embeddings` then decides whether a checkpoint ties.
- **Init**: override `_init_weights` for parameters the default init does not cover, calling `super()._init_weights(module)` first, and `init_buffers_post_meta` for buffers no checkpoint carries.
- **Conversion**: `conversion_chain`, `is_hf_state_dict` and `is_prime_state_dict`, which map between the HF checkpoint and the training layout. The streaming loader (`utils/hf_loading.py`) traces `conversion_chain` on meta tensors so each rank reads only its own shard slice:
  - Set `preserves_rows = True` on a custom `ConvOp` only if converting inputs sliced to `[a:b]` along dim 0 yields outputs sliced to `[a:b]` along dim 0 (leaving it `False` is always safe and reads whole tensors; a wrong `True` silently loads wrong values).
  - For a `ChunkedConvOp` that concatenates HF shards along dim 0, implement `source_shard_keys()` returning the exact ordered keys used by `hf_to_prime` so each rank slices only overlapping shards.
  - Each `conversion_chain` op call forms one read unit (everything it reads or creates is read together), so write ops that act per weight or per expert projection, not one op that sweeps a whole layer.
- **Registration**: the config class with the model class's name, `"<family>.<class>"`, in `_CUSTOM_CAUSAL_LM_MODELS` (`models/__init__.py`), and the config class with `AutoConfig.register`. A VLM family also registers its composite `model_type` in `_CUSTOM_VLM_MAPPING`. The family's `__init__.py` exports only its config classes, so a run imports only the modeling code and kernels of the model it trains.

### Register a Mini Preset

Add an entry to [`scripts/mini_moe.py`](https://github.com/PrimeIntellect-ai/prime-rl/blob/main/scripts/mini_moe.py) so the smoke-test workflow can build a ~0.5B test model in your architecture. The preset names the config class, picks small dimensions, and wires up the HF + prime-rl model classes plus a tokenizer source:

```python
ARCH_PRESETS = {
    "glm4_moe": {
        "config_class": Glm4MoeConfig,
        "config_kwargs": dict(hidden_size=1024, num_hidden_layers=24, n_routed_experts=8, ...),
        "hf_model_class": HFGlm4MoeForCausalLM,
        "prime_model_class": PrimeRLGlm4MoeForCausalLM,
        "tokenizer_source": "THUDM/GLM-4-9B-0414",
    },
    # add your arch here
}
```

### Run the Smoke Test

Build the mini model. This creates a ~543M-parameter GLM-4 MoE (1024 hidden, 24 layers, 8 experts) with random weights, copies the tokenizer from the original GLM-4 model, and verifies the HF↔prime-rl roundtrip is lossless:

```bash
uv run python scripts/mini_moe.py --arch glm4_moe --output-dir ./mini-glm-moe
```

To re-verify the roundtrip after a modeling-code change without re-creating the model:

```bash
uv run python scripts/mini_moe.py --arch glm4_moe --output-dir ./mini-glm-moe --verify-only
```

Architectures without an HF class (`minimax_m2`, `laguna`) run the model's code from the Hub, so they need `--trust-remote-code`.

Warm up the random-weight mini model with SFT on reverse-text so KL divergence becomes meaningful in the RL phase. Loss drops from ~12 to ~2.5 — the output won't be coherent, but the distribution is non-trivial. A pre-built SFT'd checkpoint lives at [samsja/mini-glm-moe](https://huggingface.co/samsja/mini-glm-moe) if you want to skip this step:

```bash
uv run sft \
  --model.name ./mini-glm-moe \
  --max_steps 200 \
  --optim.lr 1e-4 \
  --ckpt
```

Then run the full RL stack on reverse-text:

```bash
uv run rl @ tests/integration/configs/reverse-text-moe/start.toml \
  --model.name samsja/mini-glm-moe \
  --inference.vllm.gpu-memory-utilization 0.7 \
  --inference.vllm.max-model-len 2048
```

What to look for:

- **No crashes.** Validates the full inference + orchestrator + trainer pipeline end-to-end.
- **Finite, non-zero KL.** Confirms the reference distribution is meaningful.
- **Loss reasonable.** Not NaN, not stuck.

Don't expect reward to climb meaningfully in 20 steps on a random model.

### Requirements for merging a new model

Before merging a new model, you need to ensure the following:

- The model meets the contract in [Implement the Modeling Code](#implement-the-modeling-code).
- The small smoke test passes.

In the PR that adds the new model, you also need to provide a table covering the KL mismatch across 20 steps on `math` environment with `batch_size=64`. All the entries in the table must lower than 0.015. If this is not met, the PR will not be merged (unless reasonable justification is provided). This is to ensure all our models are consistent and their implementations match the implementations in the inference framework.

## Adding a Custom VLM Implementation

VLM training (any run with `[model.vlm]` set, SFT or RL) is custom-implementation-only: `get_model` rejects models without a custom PrimeRL VLM class at load time. To make a new VLM family trainable, extend a custom text model with a composite VLM body. The unified dense/MoE Qwen3.5 implementation in `models/qwen3_5/` is the reference. The pieces, in dependency order:

1. **Custom text model first.** The VLM body wraps a custom `*ForCausalLM` (see [Adding a New Model](#adding-a-new-model)), so the text side — including its state-dict conversion and KL-mismatch table — comes first.
2. **Composite VLM body.** A `*VLMModel` that holds the vision encoder and custom text model, embeds tokens, runs vision, scatters image embeddings over placeholder tokens, and builds MRoPE 3D positions from `mm_token_type_ids` whenever `image_grid_thw` is given (the renderer owns the token→modality mapping; the trainer always passes plain `position_ids`, which the model uses for text-only rows). Keep the vision encoder at `model.model.visual` and the text model at `model.model.language_model`: FSDP, freezing, activation checkpointing, compile and the MoE runtime find them there (`trainer/vlm.py`). The unified `*ForCausalLM` dispatches on the config: composite config → VLM path, text config → text path.
3. **Always run the vision encoder.** Text-only micro-batches must feed the encoder dummy pixels and graft the result into the graph with zero contribution (`inputs_embeds + image_embeds.sum() * 0.0`) so FSDP/EP collectives stay symmetric across ranks when the encoder is trainable.
4. **Packed-boundary consumption.** Samples pack into shared rows with per-document boundaries in `seq_lens`; every custom model's `forward()` declares the typed `seq_lens`/`seq_lens_are_pre_shard` parameters (the trainer passes them unconditionally) and must honor the boundaries — varlen flash `cu_seqlens`, linear-attention state resets per document, and a loud rejection on attention paths that can't (see the packed-batch guard in any modeling file). Set `supports_packed_multimodal_training` on the VLM model once packed rows are handled — RL fails loudly at startup for VLM models without it.
5. **Registration.** Register the composite `model_type` in `_CUSTOM_VLM_MAPPING` (`models/__init__.py`) so `get_model` dispatches to the custom class. RL and SFT turn images into vision kwargs with the model class's `process_images(images, processor)`, which also returns the number of placeholder tokens per image. Qwen3.5 and Qwen3.8 Flash Next share `process_qwen_vl_images` (`trainer/vlm.py`); a new family implements its own.
6. **Context parallelism (optional).** CP-capable VLMs hold a `CPContext` on all modules which need to be CP-aware and shard embeds/positions inside the model after the vision merge; the trainers defer sharding to the model for every batch with images.
7. **Validation.** Same bar as text models: the KL-mismatch table for the text path, plus an SFT run and an RL run on a real multimodal dataset (the `color-codeword` environment is the reference task).
