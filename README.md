<p align="center">
</p>

<p align="center">
  <img src="https://github.com/user-attachments/assets/40c36e38-c5bd-4c5a-9cb3-f7b902cd155d#gh-light-mode-only" alt="Prime Intellect" width="312">
  <img src="https://github.com/user-attachments/assets/6414bc9b-126b-41ca-9307-9e982430cde8#gh-dark-mode-only"  alt="Prime Intellect" width="312">
</p>

---

<h3 align="center">
prime-rl: Async RL Training at Scale
</h3>

---

</br>
<p align="center">
  <a href="https://github.com/PrimeIntellect-ai/prime-rl/actions/workflows/style.yml">
    <img src="https://github.com/PrimeIntellect-ai/prime-rl/actions/workflows/style.yml/badge.svg" alt="Style" />
  </a>
  <a href="https://github.com/PrimeIntellect-ai/prime-rl/actions/workflows/tests.yml">
    <img src="https://github.com/PrimeIntellect-ai/prime-rl/actions/workflows/tests.yml/badge.svg" alt="Tests" />
  </a>
</p>

## Overview

prime-rl is a framework for large-scale reinforcement learning. It is designed to be easy to use and hackable, yet capable of scaling to 1000+ GPUs. Here is what we think sets it apart:

- **Fully async RL.** Inference and training overlap with bounded staleness, and new weights reach inference over NCCL or RDMA ([ModelExpress](docs/model-express.md)).
- **Scale.** FSDP2 and vLLM train 1T+ MoE models on 1000+ GPUs, with EP, CP and custom kernels. See [Scaling](docs/scaling.md).
- **Low precision.** FP8, MXFP8 and NVFP4 in training and inference. See [Advanced](docs/advanced.md#low-precision-training).
- **Agentic inference.** One router over all engines, with P/D disaggregation, wide-EP, speculative decoding and KV cache offload. See [Inference](docs/inference.md).
- **Algorithms.** Built-in losses, advantages and curricula, plus plugins for your own. See [Algorithms](docs/algorithms.md).
- **Environments.** [`verifiers`](https://github.com/PrimeIntellect-ai/verifiers) integration, plus built-in open-source and in-house environments from [`prime-envs`](https://github.com/PrimeIntellect-ai/prime-envs).
- **End-to-end.** Pretraining, SFT, RL, LoRA and evals, with live run control and a local dashboard. See [Training](docs/training.md).
- **Models and recipes.** Custom implementations for frontier models, including multimodal ones, with launch-ready [recipes](recipes/README.md).


## Models

The trainer runs custom model implementations with expert parallelism (EP) and context parallelism (CP).
Recipes are launch-ready multi-node configs; see [Recipes](#recipes).

| Provider | Models | Recipes |
|---|---|---|
| DeepSeek | [`DeepSeek-V4-Flash`](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash) (284B), [`DeepSeek-V4-Pro`](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro) (1.6T) | [`deepseek-v4-flash-0731`](recipes/deepseek-v4-flash-0731/) |
| Z.ai | [`GLM-5.3-Flash`](https://huggingface.co/zai-org/GLM-5.3-Flash) (321B), [`GLM-5.3`](https://huggingface.co/zai-org/GLM-5.3) (753B), [`GLM-5`](https://huggingface.co/zai-org/GLM-5) (754B) | [`glm-5.3-flash`](recipes/glm-5.3-flash/), [`glm-5.3`](recipes/glm-5.3/), [`glm-4.5-air`](recipes/glm-4.5-air/) |
| Qwen | [`Qwen3.6-27B`](https://huggingface.co/Qwen/Qwen3.6-27B), [`Qwen3.6-35B-A3B`](https://huggingface.co/Qwen/Qwen3.6-35B-A3B), [`Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B), [`Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) (180B), [`Qwen3.8-2.4T-A95B`](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B) | [`qwen3.6-35b-a3b`](recipes/qwen3.6-35b-a3b/), [`qwen3.8-27b`](recipes/qwen3.8-27b/), [`qwen3.8-flash-next`](recipes/qwen3.8-flash-next/), [`qwen3-30b-a3b`](recipes/qwen3-30b-a3b/), [`qwen3-235b-a22b`](recipes/qwen3-235b-a22b/) |
| MiniMax | [`MiniMax-M2.5`](https://huggingface.co/MiniMaxAI/MiniMax-M2.5) (229B), [`MiniMax-M2.7`](https://huggingface.co/MiniMaxAI/MiniMax-M2.7) (229B) | [`minimax-m2.5`](recipes/minimax-m2.5/) |
| NVIDIA | [`Nemotron-3.5-Lightning-30B-A3B`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16), [`Nemotron-3-Super-120B-A12B`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16), [`Nemotron-3.5-Super-VL-120B-A12B`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16) | [`nemotron-3-super`](recipes/nemotron-3-super/), [`nemotron-3.5-super`](recipes/nemotron-3.5-super/) |
| Thinking Machines | [`Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (26B), [`Inkling-2-Small`](https://huggingface.co/thinkingmachines/Inkling-2-Small) (594B) | [`inkling-2-small`](recipes/inkling-2-small/) |
| Meta | [`Muse-Glimmer-30B`](https://huggingface.co/meta-models/Muse-Glimmer-30B) | [`muse-glimmer-30b`](recipes/muse-glimmer-30b/) |
| Poolside | [`Laguna-XS.2`](https://huggingface.co/poolside/Laguna-XS.2) (33B), [`Laguna-XS-2.1`](https://huggingface.co/poolside/Laguna-XS-2.1) (33B), [`Laguna-S-2.1`](https://huggingface.co/poolside/Laguna-S-2.1) (118B), [`Laguna-M.1`](https://huggingface.co/poolside/Laguna-M.1) (226B) | — |
| Arcee | [`Trinity-Nano`](https://huggingface.co/arcee-ai/Trinity-Nano-Preview) (6B), [`Trinity-Mini`](https://huggingface.co/arcee-ai/Trinity-Mini) (26B), [`Trinity-Large`](https://huggingface.co/arcee-ai/Trinity-Large-Thinking) (399B) | — |
| OpenAI | [`gpt-oss-20b`](https://huggingface.co/openai/gpt-oss-20b), [`gpt-oss-120b`](https://huggingface.co/openai/gpt-oss-120b) | — |
| Prime Intellect | [`INTELLECT-3.1`](https://huggingface.co/PrimeIntellect/INTELLECT-3.1) (107B) | [`intellect-3.1`](recipes/intellect-3.1/) |

## Setup

> *We develop and test on NVIDIA GPUs. If your setup fails, please create an [issue](https://github.com/PrimeIntellect-ai/prime-rl/issues).*

### Quick Setup

Set up prime-rl in a single command.

```bash
curl -sSL https://raw.githubusercontent.com/PrimeIntellect-ai/prime-rl/main/scripts/install.sh | bash
```

<details>
<summary>
Manual Setup
</summary>
<br>

1. Clone the repository

```bash
git clone https://github.com/PrimeIntellect-ai/prime-rl.git
cd prime-rl
```

2. Initialize submodules

```bash
git submodule update --init -- deps/verifiers deps/renderers deps/prime-envs deps/pydantic-config
```

3. Install [uv](https://docs.astral.sh/uv/)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env
```

4. Install dependencies from the lock file

```bash
uv sync --all-extras
```

> *NOTE*: Environments are opt-in uv workspace members — `uv sync --all-extras` does not install them. To train on them, install all with `uv sync --all-extras --all-packages`, or a subset with `uv sync --package prime-rl --package <env>`.

> *NOTE*: The `gpu` extra is the union of `train` (the trainer stack) and `inference` (vLLM and the transports that broadcast weights to it). SFT and pretraining without online evals only need `uv sync --extra train`; RL and online evals need both. FP8 training, MegaMoE and the `cudnn_flashmla` sparse-attention backend use kernels bundled in the vLLM wheel, so they need `inference` as well.

</details>

<details>
<summary>
Validate your environment setup
</summary>
<br>

1. Check that the environment uses Python 3.12

```bash
uv run python -V
```

2. Check that `flash-attn` is installed

```bash
uv run python -c "import flash_attn"
```

3. Check that you can run SFT trainer  (*this requires 1 GPU*)

```bash
uv run sft @ dev/fake/sft.toml
```

4. Check that you can run the inference server (*this requires 1 GPU*)

```bash
uv run inference --vllm.model Qwen/Qwen3-0.6B
```

5. Check that the full RL stack (inference + orchestrator + trainer) runs end-to-end (*this requires 2 GPUs*)

```bash
uv run rl @ examples/basic/reverse-text/rl.toml
```

</details>

## Examples

The [`examples`](examples) directory holds end-to-end walkthroughs on 1 to 8 GPUs. Each one has a README that takes you from a baseline eval through training to a final eval. Start here to learn prime-rl.

1. [**Reverse Text**](examples/basic/reverse-text/README.md): Train `Qwen3-0.6B` to reverse a small chunk of text.
2. [**Wordle**](examples/basic/wordle/README.md): Train `Qwen3-1.7B` to play Wordle.
3. [**Alphabet Sort**](examples/basic/alphabet-sort/README.md): Train `Qwen3-4B-Instruct-2507` to sort names alphabetically.
4. [**Wiki Search**](examples/basic/wiki-search/README.md): Train `Qwen3-4B-Instruct-2507` to answer trivia by searching Wikipedia.
5. [**Hendrycks Sanity**](examples/basic/hendrycks-sanity/README.md): Train `Qwen3-1.7B` on a MATH subset.
6. [**Color Codeword**](examples/color-codeword/README.md): Train `Qwen3.8-Flash-Next` to decode a codeword from colored squares in images.

## Recipes

The [`recipes`](recipes) directory holds the configs for frontier RL, one folder per model. They run multi-node on a Slurm cluster. Each recipe composes a model config and a data overlay, plus a GPU overlay for RL; see the [recipes README](recipes/README.md) for the layout, trainer fits and RL results. The [Models](#models) table lists the recipes per provider.

## Docs

Check out the [docs](docs) directory for in-depth guides on how to use prime-rl.

- [**Overview**](docs/overview.md) - Architecture, install, and a copy-pasteable end-to-end RL run
- [**Configuration**](docs/configuration.md) - TOML composition, CLI overrides, env vars, validation
- [**Training**](docs/training.md) - RL, SFT, pretraining, checkpointing, live run control, observability and the dashboard
- [**Eval**](docs/eval.md) - Standalone evals against any inference server, online evals, resume, platform upload
- [**Inference**](docs/inference.md) - Single-node to multi-node serving, P/D disaggregation, router, KV cache offload, speculative decoding
- [**Scaling**](docs/scaling.md) - Single-GPU through multi-node, FSDP/EP/CP, SLURM, benchmarking
- [**Algorithms**](docs/algorithms.md) - Async training and staleness, losses, advantages, curricula, trajectory merging
- [**Advanced**](docs/advanced.md) - Custom modeling, low-precision training, multimodal training, LoRA
- [**Development**](docs/development.md) - Test suite, pre-commit hooks, adding a new model

## Contributing

We warmly welcome community contributions! We use [issues](https://github.com/PrimeIntellect-ai/prime-rl/issues) to track bugs, feature requests, and share our internal roadmap. If you encounter bugs, have pain points during development, or have ideas for new features, please open an issue.

Contributions are welcome via PR. Please follow these guidelines:
1. Install the [pre-commit hooks](#pre-commit-hooks) to ensure your code is formatted correctly.
2. Please keep your PR in "Draft" until it is ready for review.
3. If your PR resolves an issue, please link the issue in the PR description
4. If you can, try running the [test suite](#tests) locally to ensure your changes are working as expected.

### Pre-Commit Hooks

Please install the [pre-commit](https://pre-commit.com) hooks to ensure your code is formatted correctly.

```bash
uv run pre-commit install
```

### Tests

```bash
uv run pytest -v                    # everything
uv run pytest tests/unit -v         # unit only
uv run pytest tests/integration -v  # integration only
uv run pytest -v -m "not gpu"       # CPU-only (inverse of the gpu marker)
```

## License

This project is licensed under the Apache 2.0 license, as found in the [License](LICENSE) file.

## Citation

If you find our work useful, feel free to cite it using

```tex
@misc{primeintellect2025prime-rl,
  author = {Prime Intellect},
  title = {prime-rl},
  url = {https://github.com/PrimeIntellect-ai/prime-rl},
  year = {2025}
}
```
