"""Keep reduction order and precision stable across different token counts."""

import torch
import torch.nn.functional as F


def canonical_picks(indices: torch.Tensor) -> torch.Tensor:
    """C4 has at most 262144 compressed entries at 1M context. Padding trails the valid picks."""
    pad = 2**31 - 1
    ordered = indices.int().masked_fill(indices < 0, pad).sort(dim=-1).values
    return ordered.masked_fill(ordered == pad, -1).to(indices.dtype)


def order_picks():
    from prime_rl.trainer.models.deepseek_v4.attention import DeepseekV4Indexer

    if getattr(DeepseekV4Indexer, "_ordered", False):
        return
    old = DeepseekV4Indexer.forward

    def ordered(self, *args, **kwargs):
        return canonical_picks(old(self, *args, **kwargs))

    DeepseekV4Indexer.forward = ordered
    DeepseekV4Indexer._ordered = True


def fixed_projection(x, fn, num_tokens):
    from vllm.third_party import deep_gemm

    n, k = fn.shape
    rows = (n + 7) // 8 * 8
    weight = F.pad(fn.float(), (0, 0, 0, rows - n)) if rows != n else fn.float()
    proj = x.new_empty(1, num_tokens, rows, dtype=torch.float32)
    squares = x.new_empty(1, num_tokens, dtype=torch.float32)
    deep_gemm.tf32_hc_prenorm_gemm(x.view(num_tokens, k), weight, proj, squares, 1)
    return proj[0, :, :n].contiguous(), squares[0]


def fix_mhc():
    from prime_rl.trainer.models.kernels.deepseek_v4 import dsv4_mhc_pre

    dsv4_mhc_pre._deep_gemm_projection = fixed_projection


def common():
    fix_mhc()
    torch.backends.cuda.preferred_blas_library("cublaslt")
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = (False, False)


def _trainer_forward(self, x):
    rows = x.numel() // x.shape[-1]
    if rows >= 512 or rows == 0:
        return self._parity_original(x)
    padded = F.pad(x.reshape(rows, -1), (0, 0, 0, 512 - rows))
    return self._parity_original(padded)[:rows].reshape(*x.shape[:-1], -1)


def install_trainer():
    from prime_rl.trainer.models.layers.mxfp8_linear import MXFP8Linear

    common()
    order_picks()
    if not hasattr(MXFP8Linear, "_parity_original"):
        MXFP8Linear._parity_original = MXFP8Linear.forward
        MXFP8Linear.forward = _trainer_forward


def _apply(self, layer, x, bias=None):
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        mxfp8_e4m3_quantize,
    )

    # CuTe-DSL stores B in column-major format, block scales swizzled 32x4x4.
    weight = layer.weight
    k, _ = weight.shape
    if not isinstance(x, torch.Tensor):
        raise TypeError("Strict MXFP8 expects eager BF16 activations")
    rows = x.numel() // k
    a = x.reshape(rows, k)
    if rows < 512:
        a = F.pad(a, (0, 0, 0, 512 - rows))
    data, scale = mxfp8_e4m3_quantize(a, is_sf_swizzled_layout=True)
    vals = torch._scaled_mm(
        data,
        weight,
        scale_a=scale.view(torch.float8_e8m0fnu),
        scale_b=layer.weight_scale.view(torch.float8_e8m0fnu),
        out_dtype=layer.params_dtype,
    )
    vals = vals[:rows, : layer.output_size_per_partition]
    if bias is not None:
        vals = vals + bias
    return vals.reshape(*x.shape[:-1], layer.output_size_per_partition)


def install_vllm():
    from vllm.model_executor.kernels.linear.mxfp8.flashinfer import (
        FlashInferCutedslMxfp8LinearKernel,
    )

    common()
    FlashInferCutedslMxfp8LinearKernel.apply_weights = _apply
