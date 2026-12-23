# sonic-moe autotune key checks

Checks for the `_make_bucketized_key` replacement in `src/prime_rl/trainer/models/layers/sonic_moe.py`, run on one H100 with `uv sync --all-extras`.

`key_check.py` builds autotune keys from meta tensors. It asserts that the weight-gradient GEMM's key (transposed `A`, `cu_seqlens_k` set) is the same for token counts in one bucket and differs across buckets, that upstream's key differs within a bucket, and that keys without `cu_seqlens_k` match upstream's.

```bash
uv run python benchmarks/scripts/sonic-moe-autotune-key/key_check.py
```

`autotune_ab.py` runs a SonicMoE forward and backward (8 experts, hidden 1024, intermediate 512) at several token counts and counts quack autotune sweeps per autotuner, with a fresh autotune disk cache per mode. Mode `upstream` restores upstream's key function after importing prime-rl's module.

```bash
for mode in patched upstream; do
  CUDA_VISIBLE_DEVICES=0 uv run python benchmarks/scripts/sonic-moe-autotune-key/autotune_ab.py --mode $mode --output-dir <dir>
done
```

Results (`autotune_ab_{patched,upstream}.json`), total sweeps across `gemm_tuned` and the two activation-epilogue autotuners:

| tokens | 2048 | 2304 | 2560 | 3072 | 5000 | 6000 |
|---|---|---|---|---|---|---|
| upstream key: sweeps | 6 | 2 | 2 | 2 | 6 | 2 |
| patched key: sweeps | 6 | 0 | 0 | 0 | 6 | 0 |

The extra upstream sweeps are the two weight-gradient `gemm_tuned` calls, about 1.9 to 2.2 s each at this size.
