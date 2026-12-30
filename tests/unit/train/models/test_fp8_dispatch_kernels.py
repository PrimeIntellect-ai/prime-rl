import pytest
import torch

from prime_rl.trainer.distributed.per_rank import gathered_fp8 as fp8
from prime_rl.trainer.models.kernels.fp8_utils import GROUP_ALIGNMENT

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9,
        reason="the FP8 casts use Triton fp8e4nv, which needs one Hopper (SM90) or newer GPU",
    ),
]

TOKENS, COLS, SLOTS = 1024, 1792, 8
OWN_SHIFT = 7


def bits(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.uint8)


@pytest.fixture
def scattered():
    """Tokens with a wide per-column dynamic range, scattered by `scatter_quant` to the rows of a random slot map,
    with the middle rows sent to the own-rank destination at an offset, and every row's token."""
    torch.manual_seed(0)
    x = (torch.randn(TOKENS, COLS, device="cuda") * torch.logspace(-3, 2, COLS, device="cuda")).bfloat16()
    picks = torch.rand(TOKENS, SLOTS, device="cuda") < 0.6
    rows = int(picks.sum())
    index = torch.full((TOKENS, SLOTS), -1, dtype=torch.int32, device="cuda")
    index[picks] = torch.randperm(rows, device="cuda", dtype=torch.int32)
    own_lo, own_hi = rows // 4, rows // 2
    blocks = COLS // GROUP_ALIGNMENT
    out = torch.zeros((rows, COLS), dtype=torch.float8_e4m3fn, device="cuda")
    out_scale = torch.zeros((rows, blocks), dtype=torch.float32, device="cuda")
    own = torch.zeros((own_hi - own_lo + OWN_SHIFT, COLS), dtype=torch.float8_e4m3fn, device="cuda")
    own_scale = torch.zeros((own.shape[0], blocks), dtype=torch.float32, device="cuda")
    fp8.scatter_quant(x, index, out, out_scale, (own, own_scale, own_lo, own_hi, OWN_SHIFT))
    assert not bits(out[own_lo:own_hi]).any(), "rows of the own-rank range also went to the send buffer"
    out[own_lo:own_hi] = own[OWN_SHIFT:]
    out_scale[own_lo:own_hi] = own_scale[OWN_SHIFT:]
    token_of_row = torch.empty(rows, dtype=torch.int64, device="cuda")
    token_of_row[index[picks].long()] = torch.arange(TOKENS, device="cuda").unsqueeze(1).expand(TOKENS, SLOTS)[picks]
    return x, out, out_scale, token_of_row


def test_scatter_quant_writes_the_cast_the_receiver_would_make(scattered):
    """`scatter_quant` writes every slot's row with bitwise the FP8 values and scales `gather_quant` makes from the
    same BF16 token, including the rows it sends to the own-rank destination."""
    x, out, out_scale, token_of_row = scattered
    ref, ref_scale = fp8.gather_quant(x, token_of_row)
    assert torch.equal(bits(out), bits(ref))
    assert torch.equal(out_scale, ref_scale)


def test_gather_fp8_matches_gather_quant_layout(scattered):
    """`gather_fp8` of the FP8 rows gives bitwise `gather_quant`'s values and MN-major scales for any row order."""
    x, out, out_scale, token_of_row = scattered
    order = torch.randint(0, out.shape[0], (3 * out.shape[0] + 5,), device="cuda")
    got, got_scale = fp8.gather_fp8(out, out_scale, order)
    want, want_scale = fp8.gather_quant(x, token_of_row[order])
    assert torch.equal(bits(got), bits(want))
    assert torch.equal(got_scale, want_scale)
