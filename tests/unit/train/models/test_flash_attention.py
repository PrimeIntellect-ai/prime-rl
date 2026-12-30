import math
import os

import pytest
import torch
import torch.distributed as dist

from prime_rl.trainer.models.afmoe.modeling_afmoe import AfmoeFlashAttention
from prime_rl.trainer.models.gpt_oss.attention import GptOssAttention
from prime_rl.trainer.models.layers import attn
from prime_rl.trainer.models.layers.attn import AttentionConfig, FlashAttention
from prime_rl.trainer.models.layers.ulysses_attn import substitute_ulysses_attn

pytestmark = [pytest.mark.gpu]

# At 128, head_dim**-0.5 and FA4's default 1 / math.sqrt(head_dim) are different doubles that round to the same float32.
NUM_HEADS, NUM_KV_HEADS, HEAD_DIM = 4, 2, 128
CU_SEQLENS, MAX_SEQLEN = (0, 5, 8), 5
# YaRN attention rescaling as DeepSeek applies it: the default times mscale**2, mscale = 0.1 * ln(factor) + 1.
YARN_SCALE = HEAD_DIM**-0.5 * (0.1 * math.log(40) + 1) ** 2


def build_attention(flash_attn_version: int, softmax_scale: float | None) -> FlashAttention:
    config = AttentionConfig(
        hidden_size=NUM_HEADS * HEAD_DIM,
        head_dim=HEAD_DIM,
        num_attention_heads=NUM_HEADS,
        num_key_value_heads=NUM_KV_HEADS,
        is_causal=True,
        attention_bias=False,
        use_qk_norm=False,
        rms_norm_eps=1e-6,
    )
    attention = FlashAttention(config, flash_attn_version=flash_attn_version)
    if softmax_scale is not None:
        attention.scaling = softmax_scale
    return attention


def packed_inputs() -> tuple[list[torch.Tensor], torch.Tensor]:
    """Two packed documents as [tokens, heads, dim] q/k/v. Seeded on CPU, so every rank draws the same values."""
    torch.manual_seed(0)
    qkv = [torch.randn(CU_SEQLENS[-1], heads, HEAD_DIM) for heads in (NUM_HEADS, NUM_KV_HEADS, NUM_KV_HEADS)]
    return [t.cuda().to(torch.bfloat16) for t in qkv], torch.tensor(CU_SEQLENS, dtype=torch.int32).cuda()


def library_attention(flash_attn_version: int):
    """Each library's own autograd entry point, as (q, k, v, cu_seqlens, softmax_scale) -> output."""
    kernel = {4: attn._flash_attn_fwd, 3: attn._flash_attn_3_fwd, 2: attn._flash_attn_varlen_forward}
    if kernel[flash_attn_version] is None:
        pytest.skip(f"flash-attention {flash_attn_version} is not installed")
    if flash_attn_version == 3 and torch.cuda.get_device_capability()[0] != 9:
        pytest.skip("flash-attention 3 needs an SM90 GPU")
    if flash_attn_version == 4 and torch.cuda.get_device_capability()[0] not in (9, 10, 11):
        pytest.skip("flash-attention 4 needs an SM90 or SM100/SM110 GPU")
    module = {4: "flash_attn.cute", 3: "flash_attn_interface", 2: "flash_attn.flash_attn_interface"}
    # flash-attn's stub flash_attn/cute can shadow FA4's (scripts/fix-flash-attn-cute.sh).
    varlen_func = getattr(pytest.importorskip(module[flash_attn_version]), "flash_attn_varlen_func", None)
    if varlen_func is None:
        pytest.skip(f"{module[flash_attn_version]} has no flash_attn_varlen_func")
    if flash_attn_version == 4:
        return lambda q, k, v, cu_seqlens, softmax_scale: varlen_func(
            q, k, v, cu_seqlens_q=cu_seqlens, cu_seqlens_k=cu_seqlens, softmax_scale=softmax_scale, causal=True
        )[0]
    return lambda q, k, v, cu_seqlens, softmax_scale: varlen_func(
        q, k, v, cu_seqlens, cu_seqlens, MAX_SEQLEN, MAX_SEQLEN, softmax_scale=softmax_scale, causal=True
    )


def dense_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float) -> torch.Tensor:
    """Causal softmax(scale * q @ k^T) @ v in fp32, one packed document at a time."""
    outputs = []
    for start, end in zip(CU_SEQLENS, CU_SEQLENS[1:]):
        doc_q, doc_k, doc_v = (t[start:end].float().transpose(0, 1) for t in (q, k, v))
        doc_k, doc_v = (t.repeat_interleave(NUM_HEADS // NUM_KV_HEADS, dim=0) for t in (doc_k, doc_v))
        future = torch.ones(end - start, end - start, dtype=torch.bool, device=q.device).triu(1)
        scores = (scale * doc_q @ doc_k.transpose(-1, -2)).masked_fill(future, float("-inf"))
        outputs.append((scores.softmax(dim=-1) @ doc_v).transpose(0, 1))
    return torch.cat(outputs)


def output_and_grads(compute, q, k, v) -> tuple[torch.Tensor, list[torch.Tensor]]:
    q, k, v = (t.detach().clone().requires_grad_() for t in (q, k, v))
    output = compute(q, k, v)
    output.float().square().sum().backward()
    return output.detach(), [t.grad for t in (q, k, v)]


@pytest.mark.parametrize("flash_attn_version", [2, 3, 4])
@pytest.mark.parametrize("softmax_scale", [None, YARN_SCALE], ids=["default", "yarn"])
def test_flash_attention_applies_softmax_scale(flash_attn_version: int, softmax_scale: float | None):
    library = library_attention(flash_attn_version)
    attention = build_attention(flash_attn_version, softmax_scale)
    (q, k, v), cu_seqlens = packed_inputs()

    actual, actual_grads = output_and_grads(
        lambda q, k, v: attention._compute_attention(q, k, v, cu_seqlens, MAX_SEQLEN), q, k, v
    )
    expected, expected_grads = output_and_grads(lambda q, k, v: library(q, k, v, cu_seqlens, softmax_scale), q, k, v)

    # At the default, the module's explicit head_dim**-0.5 must reproduce the kernel's own default bit for bit.
    tolerances = {"rtol": 0, "atol": 0} if softmax_scale is None else {}
    torch.testing.assert_close(actual, expected, **tolerances)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual_grad, expected_grad, **tolerances)
    # The comparisons above only show that both paths agree; this one pins what the scale means.
    torch.testing.assert_close(actual.float(), dense_attention(q, k, v, attention.scaling), rtol=3e-2, atol=3e-2)


@pytest.fixture(scope="module")
def cp_process_group():
    if int(os.environ.get("WORLD_SIZE", 1)) != 2:
        pytest.skip("run with torchrun --nproc-per-node=2")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    yield dist.group.WORLD
    dist.destroy_process_group()


def test_ulysses_flash_attention_keeps_softmax_scale(cp_process_group, monkeypatch):
    library = library_attention(4)
    # substitute_ulysses_attn rebinds these on the classes; registering them first makes monkeypatch restore them.
    for owner, name in (
        (FlashAttention, "_compute_attention"),
        (AfmoeFlashAttention, "_compute_attention"),
        (GptOssAttention, "compute_attention"),
    ):
        monkeypatch.setattr(owner, name, getattr(owner, name))
    attention = build_attention(4, YARN_SCALE)
    (q, k, v), cu_seqlens = packed_inputs()
    expected, expected_grads = output_and_grads(lambda q, k, v: library(q, k, v, cu_seqlens, YARN_SCALE), q, k, v)

    substitute_ulysses_attn(cp_process_group, attn_impl="flash_attention_4")
    tokens_per_rank = CU_SEQLENS[-1] // 2
    local_rank = int(os.environ["LOCAL_RANK"])
    local = slice(local_rank * tokens_per_rank, (local_rank + 1) * tokens_per_rank)
    actual, actual_grads = output_and_grads(
        lambda q, k, v: attention._compute_attention(q, k, v, cu_seqlens, MAX_SEQLEN), q[local], k[local], v[local]
    )

    torch.testing.assert_close(actual, expected[local], rtol=3e-2, atol=3e-2)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual_grad, expected_grad[local], rtol=5e-2, atol=5e-2)
