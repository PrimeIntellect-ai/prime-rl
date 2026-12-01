# Dev

Configs for developing the framework itself. They are not guaranteed functional or up to date. For
frontier-model configs, see [`recipes/`](../recipes). CI configs live in
[`tests/integration/configs/`](../tests/integration/configs).

- **[`algo/`](algo)** — per-algorithm smokes.
- **`fake/`** — fake-data trainer and SFT smokes.
- **`eval/`** — `uv run eval` smokes against Prime Inference, one per shape: `single-turn`
  (gsm8k), `multi-turn` (terminal-bench-2 fix-git in sandboxes against a local vLLM deployment with
  the adaptive band), `resume`, `multi-env`.
- **Environment runs** on 1-8 GPUs, one folder per environment, with `eval.toml`, `sft.toml` and
  `rl.toml` where they apply:
  - `reverse-text/` — `Qwen3-0.6B`, single-turn; the smallest end-to-end loop (2 GPUs).
  - `wordle/` — `Qwen3-1.7B`, multi-turn games.
  - `alphabet-sort/` — `Qwen3-4B-Instruct-2507`, multi-turn with a user simulator, LoRA.
  - `wiki-search/` — `Qwen3-4B-Instruct-2507`, multi-turn tool calling, LoRA.
  - `hendrycks-sanity/` — `Qwen3-1.7B`, single-turn math for algorithm ablations.
  - `color-codeword/` — Qwen3.5 / Qwen3.8 multi-node image RL and dense + MoE LoRA SFT.
  - `inkling2/` — Inkling 2 Mini math RL.

```bash
uv run rl   @ dev/algo/<algo>.toml
uv run sft  @ dev/fake/sft.toml
uv run eval @ dev/eval/<shape>.toml
uv run rl   @ dev/reverse-text/rl.toml
```
