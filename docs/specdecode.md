# DSpark drafts for DeepSeek-V4

DeepSeek ships a DSpark speculative-decoding head for DeepSeek-V4-Flash in `deepseek-ai/DeepSeek-V4-Flash-DSpark`: the
`mtp.{0,1,2}.*` tensors next to the target's weights. It is three DeepSeek-V4 blocks (hyper-connections, MoE with 256
experts) that draft a block of tokens in one pass, reading the target's hidden states after layers 40-42 through a
128-token sliding window, plus a Markov head that conditions each draft token on the previous one and a confidence
head. vLLM serves it as `DSparkDraftModel`. These tools fine-tune it for another DeepSeek-V4-Flash target (for example
an RL policy) and measure it.

## Serving

vLLM selects the DeepSeek drafter for `method = "dspark"` when the draft directory's name contains `dspark` and its
`config.json` is a DeepSeek-V4 config with the `dspark_*` fields. The directory holds only `mtp.*`; the draft shares
the target's embedding and LM head and inherits the target's quantization. `num_speculative_tokens` is the block width
(the anchor plus that many minus one noise tokens).

```bash
uv run inference @ recipes/deepseek-v4-flash-0731/infer.toml @ <single-node overlay> \
    @ recipes/deepseek-v4-flash-0731/specdecode/dspark.toml --vllm.speculative-config.model <draft dir>
```

## Fine-tuning

1. **Initial draft.** `tools/specdecode_dspark_init.py` reads `mtp.*` from DeepSeek's checkpoint, dequantizes the fp8
   and MXFP4 weights to bf16 and writes a draft directory whose config is the target's plus the `dspark_*` fields.
2. **Segments.** The draft reads only the 128 target hidden states before each anchor, so a training example is a
   short segment of a conversation whose full prefix the target prefills. `tools/specdecode_segments.py rl` samples
   segments from an RL run's trainer branches (labels: the tokens the policy sampled); `sft` renders rows of an SFT
   dataset with the run's renderer (labels: trainable assistant tokens). Whole task groups (RL) or a hash fraction of
   rows (SFT) are held out.
3. **Extraction.** `recipes/deepseek-v4-flash-0731/specdecode/extract.toml` serves the target with its serving
   numerics and vLLM's `extract_hidden_states` method; `tools/specdecode_extract.py` sends each segment's prefix, and
   `SegmentHiddenStatesConnector` writes the hidden states of the requested ranges only. Besides the three target
   layers it captures the `hc_head` output, the final norm's input, from which the trainer rebuilds the verifier's
   logits. Extract with the quantization and KV dtypes the draft will be served against: the draft reads those
   hidden states and is verified against that distribution.
4. **Training.** `tools/specdecode_train_dspark.py` (run with `torchrun`) shards the draft with FSDP2 and trains on
   every anchor of the segments: cross-entropy on the sampled token plus the L1 distance to the verifier's
   distribution, weighted by `exp(-slot / 4)`, and the confidence head fit to `1 - TV`, as in DeepSeek's DeepSpec.
   The draft's sliding-window KV is fake-quantized like vLLM's fp8 cache. It logs the expected acceptance per draft
   slot for greedy and probabilistic drafting on the held-out segments, and writes vLLM-loadable checkpoints.
5. **Measurement.** `tools/specdecode_bench.py` replays turns of an RL run's eval episodes at their real context
   lengths and runs AIME problems, and records each request's verify steps (vLLM's
   `per_request_spec_decode_metrics = "detailed"`), latency and accuracy.

Each extracted position takes a slot of every KV group on DeepSeek-V4's packed cache layout, so the extraction engines
run eager with a larger `gpu_memory_utilization`; requests longer than `max_model_len` are skipped.
