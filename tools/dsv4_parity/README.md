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

## Experimental live integration

The opt-in live path uses the Flash 0731 B200 recipe with either the original or 0731 BF16 checkpoint, one TP1/DP8/EP8 group per serving host, FP8 KV, MXFP8 weights, route capture in KV, and eager prefill. The policy uses the trainer's LLEP expert format and the target's original weights. The draft keeps its own weights.

Add `tools/dsv4_parity` to PYTHONPATH, set `MEGA_PATH` to the matching Prime MegaMoE build, and set `FLASH_KL_TRAIN=1` on the trainer and `FLASH_KL_SERVE=1` on both serving roles. The Slurm launcher passes each engine its allocated GPU ordinal in `FLASH_KL_GPU` and leaves all eight allocated devices visible. Set that ordinal manually when using another launcher. Symmetric memory needs a unique CUDA ordinal per rank. Keep the usual per-GPU NIC selection.

The inference worker repacks all 43 expert layers on load and each NCCL update. The extra copy costs about 33 GiB per GPU. The initial tests set GPU memory utilization to 0.85 for prefill and 0.88 for decode. Keep prefill and mixed batches eager. For 256K B200 decode with three DSpark draft tokens, set the following options on the decode role only.

```toml
[inference.deployment.decode_vllm_overrides]
enforce_eager = false
compilation_config = { mode = 0, cudagraph_mode = "FULL_DECODE_ONLY", max_cudagraph_capture_size = 1024, decode_cudagraph_capture_request_sizes = [4, 8, 16, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 240, 256] }
```

The graph path assumes at most four input tokens per request. Each compressor can then emit at most one entry per request. The C4 indexer reads paged KV directly and casts scores to FP32 before DeepSelect to match tie handling. Compressor row plans belong to one forward and one CUDA stream. Expert reloads update the existing storage because captured graphs reference it by address.

For disaggregated parity checks, prefill processes all but the final input token. Append one token to the request to compare its prefill logits with the decode logits for the original prefix. Compare accepted target positions only. Training metrics include policy staleness, so inspect the zero-staleness bucket separately. Short frozen-prefix checks do not establish exactness for long contexts, mixed batches or updates.

### Checking live replay

With `FLASH_KL_TRAIN=1` the RL trainer disables decoder block compilation before model setup. Compiled blocks changed the first layer's output even with the same input tokens, weights and expert choices. Activation checkpointing stays enabled when requested. With `FLASH_KL_SERVE=1` paired support capture normalizes in the trainer's token order. Use both flags and restart the affected processes for the changes to take effect.

Check `fresh_replay_kl/all/mean` and `fresh_replay_exact/all/mean` together. The former can round to zero while the latter still detects unequal sampled logprobs. The first training update uses version 0. Later updates can include older versions, so the overall mismatch can legitimately be positive. `fresh_span_kl/first` marks transitions in the sampled mask and is only a proxy for a prefill boundary.

For an offline comparison, use checkpointed training arrays with their original FP32 logprobs, recorded expert IDs and sampling supports. Score only actions generated by the checkpoint under test. The trace viewer rounds logprobs and cannot establish bitwise equality.
