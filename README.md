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

- **Fully async RL.** Fully asynchronous RL for high-throughput agentic training at scale.
- **Scale.** FSDP2 and vLLM train 1T+ MoE models on 1000+ GPUs, with EP, CP and custom kernels. See [Scaling](docs/scaling.md).
- **Low precision.** FP8, MXFP8 and NVFP4 in training and inference. See [Advanced](docs/advanced.md#low-precision-training).
- **Agentic inference.** P/D disaggregation, wide-EP, spec dec and KV cache offload. See [Inference](docs/inference.md).
- **Algorithms.** Built-in losses, advantages and curricula, plus plugins for your own. See [Algorithms](docs/algorithms.md).
- **Environments.** Built-in open-source and in-house environments via [`verifiers`](https://github.com/PrimeIntellect-ai/verifiers) and [`prime-envs`](https://github.com/PrimeIntellect-ai/prime-envs).
- **End-to-end.** Pretraining, SFT, RL, LoRA and evals, with live run control and a local dashboard. See [Training](docs/training.md).
- **Models and recipes.** Custom model implementations, including multimodal ones, with launch-ready [recipes](recipes/README.md).


## Models & Recipes

The trainer runs custom model implementations with expert parallelism (EP) and context parallelism (CP).
[Recipes](recipes/README.md) are launch-ready multi-node configs for RL, SFT and inference.

| Provider | Models | Recipes | EP | CP |
|---|---|---|---|---|
| <img src="https://cdn-avatars.huggingface.co/v1/production/uploads/62dc173789b4cf157d36ebee/i_pxzM2ZDo3Ub-BEgIkE9.png" width="16" height="16" alt="">&nbsp;Z.ai | [`GLM-5.3-Flash`](https://huggingface.co/zai-org/GLM-5.3-Flash), [`GLM-5.3`](https://huggingface.co/zai-org/GLM-5.3), [`GLM-5`](https://huggingface.co/zai-org/GLM-5) | [`glm-5.3-flash`](recipes/glm-5.3-flash/), [`glm-5.3`](recipes/glm-5.3/), [`glm-4.5-air`](recipes/glm-4.5-air/) | ✅ | ✅ |
| <img src="https://cdn-avatars.huggingface.co/v1/production/uploads/680a76de1b8d08640089fab0/r60-JyW_pv4llgjEyDYj9.png" width="16" height="16" alt="">&nbsp;TML | [`Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini), [`Inkling-2-Small`](https://huggingface.co/thinkingmachines/Inkling-2-Small) | [`inkling-2-small`](recipes/inkling-2-small/) | ✅ | ✅ |
| <img src="https://cdn-avatars.huggingface.co/v1/production/uploads/6538815d1bdb3c40db94fbfa/xMBly9PUMphrFVMxLX4kq.png" width="16" height="16" alt="">&nbsp;DeepSeek | [`DeepSeek-V4-Flash`](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash), [`DeepSeek-V4-Pro`](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro) | [`deepseek-v4-flash-0731`](recipes/deepseek-v4-flash-0731/) | ✅ | ✅ |
| <img src="https://cdn-avatars.huggingface.co/v1/production/uploads/6215ca5692c0ecfba9186921/hrRM50-6XcdWgg2AKpENG.jpeg" width="16" height="16" alt="">&nbsp;Qwen | [`Qwen3.6-27B`](https://huggingface.co/Qwen/Qwen3.6-27B), [`Qwen3.6-35B-A3B`](https://huggingface.co/Qwen/Qwen3.6-35B-A3B), [`Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B), [`Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next), [`Qwen3.8-2.4T-A95B`](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B) | [`qwen3.6-35b-a3b`](recipes/qwen3.6-35b-a3b/), [`qwen3.8-27b`](recipes/qwen3.8-27b/), [`qwen3.8-flash-next`](recipes/qwen3.8-flash-next/), [`qwen3-235b-a22b`](recipes/qwen3-235b-a22b/) | ✅ | ✅ |
| <img src="https://cdn-avatars.huggingface.co/v1/production/uploads/676e38ad04af5bec20bc9faf/dUd-LsZEX0H_d4qefO_g6.jpeg" width="16" height="16" alt="">&nbsp;MiniMax | [`MiniMax-M2.5`](https://huggingface.co/MiniMaxAI/MiniMax-M2.5), [`MiniMax-M2.7`](https://huggingface.co/MiniMaxAI/MiniMax-M2.7) | [`minimax-m2.5`](recipes/minimax-m2.5/) | ✅ | ✅ |
| <img src="https://cdn-avatars.huggingface.co/v1/production/uploads/65df9200dc3292a8983e5017/Vs5FPVCH-VZBipV3qKTuy.png" width="16" height="16" alt="">&nbsp;NVIDIA | [`Nemotron-3.5-Lightning-30B-A3B`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16), [`Nemotron-3-Super-120B-A12B`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16), [`Nemotron-3.5-Super-VL-120B-A12B`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16) | [`nemotron-3.5-super`](recipes/nemotron-3.5-super/) | ✅ | ✅ |
| <img src="https://cdn-avatars.huggingface.co/v1/production/uploads/64c115d1f661ace7c4022432/EbzfQisFJBEcKWDWLyV5O.png" width="16" height="16" alt="">&nbsp;Meta | [`Muse-Glimmer-30B`](https://huggingface.co/meta-models/Muse-Glimmer-30B) | [`muse-glimmer-30b`](recipes/muse-glimmer-30b/) | — | ✅ |
| <img src="https://cdn-avatars.huggingface.co/v1/production/uploads/699484cbe85a4b61cbc5ee0f/GpYWuz-CovEFgbPOW21dZ.png" width="16" height="16" alt="">&nbsp;Poolside | [`Laguna-XS.2`](https://huggingface.co/poolside/Laguna-XS.2), [`Laguna-XS-2.1`](https://huggingface.co/poolside/Laguna-XS-2.1), [`Laguna-S-2.1`](https://huggingface.co/poolside/Laguna-S-2.1), [`Laguna-M.1`](https://huggingface.co/poolside/Laguna-M.1) | — | ✅ | ✅ |
| <img src="https://cdn-avatars.huggingface.co/v1/production/uploads/6435718aaaef013d1aec3b8b/GZPnGkfMn8Ino6JbkL4fJ.png" width="16" height="16" alt="">&nbsp;Arcee | [`Trinity-Nano`](https://huggingface.co/arcee-ai/Trinity-Nano-Preview), [`Trinity-Mini`](https://huggingface.co/arcee-ai/Trinity-Mini), [`Trinity-Large`](https://huggingface.co/arcee-ai/Trinity-Large-Thinking) | — | ✅ | ✅ |
| <img src="https://cdn-avatars.huggingface.co/v1/production/uploads/68783facef79a05727260de3/UPX5RQxiPGA-ZbBmArIKq.png" width="16" height="16" alt="">&nbsp;OpenAI | [`gpt-oss-20b`](https://huggingface.co/openai/gpt-oss-20b), [`gpt-oss-120b`](https://huggingface.co/openai/gpt-oss-120b) | — | ✅ | ✅ |
| <img src="https://cdn-avatars.huggingface.co/v1/production/uploads/61e020e4a343274bb132e138/H2mcdPRWtl4iKLd-OYYBc.jpeg" width="16" height="16" alt="">&nbsp;Prime&nbsp;Intellect | [`INTELLECT-3.1`](https://huggingface.co/PrimeIntellect/INTELLECT-3.1) | [`intellect-3.1`](recipes/intellect-3.1/) | ✅ | ✅ |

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

- [**Reverse Text**](examples/basic/reverse-text/README.md): Train `Qwen3-0.6B` to reverse a small chunk of text.
- [**Wordle**](examples/basic/wordle/README.md): Train `Qwen3-1.7B` to play Wordle.
- [**Alphabet Sort**](examples/basic/alphabet-sort/README.md): Train `Qwen3-4B-Instruct-2507` to sort names alphabetically.
- [**Wiki Search**](examples/basic/wiki-search/README.md): Train `Qwen3-4B-Instruct-2507` to answer trivia by searching Wikipedia.
- [**Hendrycks Sanity**](examples/basic/hendrycks-sanity/README.md): Train `Qwen3-1.7B` on a MATH subset.
- [**Color Codeword**](examples/color-codeword/README.md): Train `Qwen3.8-Flash-Next` to decode a codeword from colored squares in images.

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
