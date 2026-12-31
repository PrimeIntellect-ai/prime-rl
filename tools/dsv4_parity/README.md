# DeepSeek V4 Flash eager parity on B200

Run this diagnostic from the PrimeRL root on a shared filesystem. Use the BF16 DeepSeek V4 Flash 0731 export, the PrimeRL GPU environment with vLLM 0.35.0, and a matching Prime MegaMoE build with MXFP8 LLEP support. The reference run used PyTorch 2.14 and CUDA 13. Keep the MegaMoE build off the global Python path. The two roles import different DeepGEMM implementations.

```bash
export WEIGHTS=/shared/DeepSeek-V4-Flash-0731-bf16
export MEGA_PATH=/shared/prime-mega-moe
sbatch tools/dsv4_parity/parity.sbatch
```

The job uses four CP8/EP8 trainer nodes and one DP8/EP8 vLLM node with eight B200s each. The trainer scores each generated prefix both with its own routing and with replay. The 511-token random case also runs a synthetic backward pass and checks gradients for finiteness on every rank. There is no optimizer step.

The checker compares 129,280 raw logits per target before sampling. It requires exact, finite values across cached decode, fresh prefill and the trainer. It covers 18 cases through 8,190 prompt tokens, including eight consecutive decode positions crossing 2,048 tokens and four mixed batches with seven distractors per rank. Rank zero also checks ordered expert IDs for the incremental sequence against its final full prefill during capture.

The launcher requires a fresh output directory, defaulting to `outputs/dsv4-parity-$SLURM_JOB_ID`. Recheck the captured logits on CPU with assertions enabled.

```bash
uv run --no-sync python tools/dsv4_parity/check.py "outputs/dsv4-parity-$JOB_ID"
```

## Scope

The scripts patch model and kernel implementations only inside the diagnostic workers. The attention path aligns C4 selection, sliding-window order, cache rounding and rotary tables. Both roles use fixed mHC reductions and matching MXFP8 projection and expert kernels.

Inference holds a second copy of the frozen experts, roughly 33 GiB per GPU. Each rank processes identical batches in lockstep. The packed experts cannot receive weight updates. This setup assumes the 0731 text model, eager execution, TP1 and FP8 KV. Distributed prefill/decode transfers, CUDA graphs, unbalanced serving traffic and live RL updates remain outside the check.
