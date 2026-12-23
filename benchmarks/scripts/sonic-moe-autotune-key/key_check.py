import sonicmoe.functional
import torch

upstream_make_bucketized_key = sonicmoe.functional._make_bucketized_key

import prime_rl.trainer.models.layers.sonic_moe  # noqa: E402, F401

patched_make_bucketized_key = sonicmoe.functional._make_bucketized_key

assert patched_make_bucketized_key is not upstream_make_bucketized_key, (
    "prime_rl.trainer.models.layers.sonic_moe did not patch sonicmoe.functional._make_bucketized_key"
)

from quack.gemm_interface import gemm_tuned  # noqa: E402


def wgrad_key(fn, tokens: int, hidden: int = 512, variable_input_rows: bool = True) -> tuple:
    input_rows = tokens if variable_input_rows else 1024
    with torch.device("meta"):
        a = torch.empty(input_rows, hidden, dtype=torch.bfloat16).T
        b = torch.empty(tokens, 256, dtype=torch.bfloat16)
        out = torch.empty(8, hidden, 256, dtype=torch.bfloat16)
        offsets = torch.empty(9, dtype=torch.int32)
        indices = torch.empty(tokens, dtype=torch.int32)
    return fn(gemm_tuned, (a, b), {"out": out, "cu_seqlens_k": offsets, "A_idx": indices})


def plain_key(fn, tokens: int, hidden: int = 512) -> tuple:
    with torch.device("meta"):
        a = torch.empty(tokens, hidden, dtype=torch.bfloat16)
        b = torch.empty(hidden, 256, dtype=torch.bfloat16)
        out = torch.empty(tokens, 256, dtype=torch.bfloat16)
    return fn(gemm_tuned, (a, b), {"out": out})


for variable_input_rows in (False, True):
    k2048 = wgrad_key(patched_make_bucketized_key, 2048, variable_input_rows=variable_input_rows)
    k2304 = wgrad_key(patched_make_bucketized_key, 2304, variable_input_rows=variable_input_rows)
    k3072 = wgrad_key(patched_make_bucketized_key, 3072, variable_input_rows=variable_input_rows)
    k4097 = wgrad_key(patched_make_bucketized_key, 4097, variable_input_rows=variable_input_rows)
    k2048_h768 = wgrad_key(patched_make_bucketized_key, 2048, hidden=768, variable_input_rows=variable_input_rows)

    assert k2048 == k2304 == k3072, f"Same-bucket keys differed for variable_input_rows={variable_input_rows}"
    assert k2048 != k4097, f"Cross-bucket keys collided for variable_input_rows={variable_input_rows}"
    assert k2048 != k2048_h768, f"Different-hidden keys collided for variable_input_rows={variable_input_rows}"
    print(f"PASS patched wgrad checks (variable_input_rows={variable_input_rows})")

u2048 = wgrad_key(upstream_make_bucketized_key, 2048, variable_input_rows=True)
u2304 = wgrad_key(upstream_make_bucketized_key, 2304, variable_input_rows=True)
assert u2048 != u2304, "Expected upstream key(2048) != key(2304) when variable_input_rows=True"
print("PASS upstream bug check: upstream wgrad key(2048) != key(2304) for variable_input_rows=True")

for tokens in (16, 64, 512, 2048, 2304, 3072, 4097, 6000):
    pk = plain_key(patched_make_bucketized_key, tokens)
    uk = plain_key(upstream_make_bucketized_key, tokens)
    assert pk == uk, f"Plain key mismatch at tokens={tokens}: patched={pk} vs upstream={uk}"
print("PASS non-cu_seqlens_k checks: patched == upstream for tokens in (16, 64, 512, 2048, 2304, 3072, 4097, 6000)")

print("ALL KEY CHECKS PASSED")
