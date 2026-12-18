"""Fused Mini SiTU and MXFP8 activation packing for vLLM 0.35 DeepGEMM."""

from contextvars import ContextVar

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _situ_mxfp8(x, q, scales, layout, stride, WIDTH: tl.constexpr, ROWS: tl.constexpr):
    first = tl.program_id(0) * ROWS
    # Each aligned expert segment has a live prefix followed by -1 padding.
    if tl.load(layout + first) < 0:
        return
    row = first + tl.arange(0, ROWS)
    col = tl.program_id(1) * 128 + tl.arange(0, 128)
    offset = row[:, None] * (2 * WIDTH) + col[None, :]
    gate = tl.load(x + offset).to(tl.float32)
    up = tl.load(x + offset + WIDTH).to(tl.float32)
    # Match the CUDA SiTU sigmoid and round through BF16 before quantization.
    sigmoid = 0.5 + 0.5 * libdevice.tanh(gate * 0.5)
    y = (4.0 * libdevice.tanh(gate * 0.25) * sigmoid) * (25.0 * libdevice.tanh(up * (1.0 / 25.0)))
    y = tl.reshape(y.to(tl.bfloat16).to(tl.float32), (ROWS, 4, 32))
    scale = tl.maximum(1e-10, tl.max(tl.abs(y), axis=2) * (1.0 / 448.0))
    # Round up to UE8M0 and pack four adjacent scale bytes per int32.
    exponent = (scale.to(tl.int32, bitcast=True) + 0x7FFFFF) >> 23
    inv = ((254 - exponent) << 23).to(tl.float32, bitcast=True)
    packed = tl.sum(exponent << (8 * tl.arange(0, 4))[None, :], axis=1)
    tl.store(scales + row + tl.program_id(1) * stride, packed)
    tl.store(q + row[:, None] * WIDTH + col[None, :], tl.reshape(y * inv[:, :, None], (ROWS, 128)))


def install() -> None:
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.experts import deep_gemm_moe as dg
    from vllm.platforms import current_platform

    cls = dg.DeepGemmExperts
    if getattr(cls, "_inkling2_fused_situ", False):
        return
    permute = dg.deepgemm_moe_permute
    original = cls._act_mul_quant
    # vLLM drops the MXFP8 row map between permutation and activation.
    row_map = ContextVar("inkling2_row_map", default=None)

    def remember_layout(*args, **kwargs):
        result = permute(*args, **kwargs)
        _, _, layout, _, alignment = result
        usable = kwargs.get("block_size") == 32 and not kwargs.get("use_psum_layout") and alignment % 16 == 0
        row_map.set(layout if usable else None)
        return result

    def act_mul_quant(self, input, output, activation, expert_ends=None, expert_alignment=0):
        layout = row_map.get()
        row_map.set(None)
        m, width = output.shape
        if (
            activation == MoEActivation.SITU
            and self.mxfp8
            and layout is not None
            and layout.shape == (m,)
            and m > 0
            and m % 16 == 0
            and width == 1152
            and input.shape == (m, 2 * width)
            and input.dtype == torch.bfloat16
            and output.dtype == torch.float8_e4m3fn
            and input.is_contiguous()
            and output.is_contiguous()
            and self.activation_config.activation_situ_beta == 4.0
            and self.activation_config.activation_situ_linear_beta == 25.0
            and dg.DeepGemmQuantScaleFMT.from_oracle() == dg.DeepGemmQuantScaleFMT.UE8M0
            and current_platform.is_device_capability(100)
        ):
            scales = torch.empty_strided((m, width // 128), (1, m), dtype=torch.int32, device=input.device)
            _situ_mxfp8[(m // 16, width // 128)](input, output, scales, layout, m, width, 16)
            return output, scales
        return original(self, input, output, activation, expert_ends, expert_alignment)

    dg.deepgemm_moe_permute = remember_layout
    cls._act_mul_quant = act_mul_quant
    cls._inkling2_fused_situ = True
