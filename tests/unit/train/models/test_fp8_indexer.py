import pytest
import torch

import prime_rl.trainer.models.kernels.fp8_indexer as fp8_indexer_module
from prime_rl.trainer.models.kernels.fp8_indexer import (
    fp8_indexer,
    fp8_indexer_prequantized,
    per_token_group_quant_fp8,
    select_topk,
)

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9,
        reason="the indexer kernel quantizes to Triton fp8e4nv (e4m3), only supported on Hopper (SM90) and newer",
    ),
]

HEADS, DIM, TOPK = 64, 128, 512

# How many queries and keys, the kernel's `S_q` and `S_k`. NUM_K >= 2 * TOPK, so the selection has
# to discard some, and neither axis is a whole number of the kernel's widest tile, so its
# ragged-tail masking runs.
NUM_Q, NUM_K = 3000, 1060

# A segment is a run of queries over a run of keys. One segment, then three uneven ones, where
# `ks` stops being zero. One segment holds more than TOPK keys, which is what it takes for a query
# to have a full ranking to disagree about.
SEGMENTS = [((NUM_Q, NUM_K),), ((700, 200), (500, 260), (1800, 600))]
SEGMENT_IDS = ["one-segment", "three-segments"]

# FP8 quantization can only move a pick across the top-k boundary, so the two selections agree on
# nearly every key. `p1` is the 1st percentile over queries: a whole tile of queries going wrong
# is more than one percent of them, so it shows up there rather than hiding in the mean.
AGREEMENT_MEAN, AGREEMENT_P1 = 0.98, 0.97


@pytest.fixture(autouse=True)
def seed_rng():
    torch.manual_seed(0)


def ranges(segments: tuple[tuple[int, int], ...]) -> tuple[torch.Tensor, torch.Tensor]:
    """The half-open key range `[ks, ke)` each query may read, one segment after another.

    A segment's keys are contiguous, so its queries read a growing prefix of them: the first reads
    none of the segment at all, the last reads all of it.
    """
    assert sum(n_q for n_q, _ in segments) == NUM_Q
    assert sum(n_k for _, n_k in segments) == NUM_K
    ks, ke, base = [], [], 0
    for n_q, n_k in segments:
        ks.append(torch.full((n_q,), base, device="cuda"))
        ke.append(base + torch.arange(n_q, device="cuda") * n_k // (n_q - 1))
        base += n_k
    return torch.cat(ks), torch.cat(ke)


def eager_score_reference(q: torch.Tensor, k: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """`score[t,s] = sum_h w[t,h] relu(sum_d q[t,h,d] k[s,d])`, in float32.

    The kernel's own formula, through the `(NUM_Q, HEADS, NUM_K)` intermediate the kernel exists to
    avoid, so the only difference between the two is the kernel's FP8 quantization. The ReLU is
    in place because a second buffer that size is most of a gigabyte.
    """
    per_head = (q.float() @ k.float().T).relu_()
    return torch.einsum("th,ths->ts", w.float(), per_head)


def readable_mask(ks: torch.Tensor, ke: torch.Tensor) -> torch.Tensor:
    """`(NUM_Q, NUM_K)` bool: key `s` is in query `t`'s range `[ks[t], ke[t])`."""
    key_idx = torch.arange(NUM_K, device=ks.device)
    return (key_idx[None, :] >= ks[:, None]) & (key_idx[None, :] < ke[:, None])


def selected_mask(picks: torch.Tensor) -> torch.Tensor:
    """`(NUM_Q, NUM_K)` bool: which keys each query's picks name.

    A query's unused slots come back holding `NUM_K`, the kernel's "no pick" sentinel, so they
    scatter into one throwaway column that is sliced back off.
    """
    mask = torch.zeros(NUM_Q, NUM_K + 1, dtype=torch.bool, device=picks.device)
    return mask.scatter_(1, picks, True)[:, :NUM_K]


@pytest.mark.parametrize("segments", SEGMENTS, ids=SEGMENT_IDS)
def test_selection_agreement(segments):
    """The FP8 kernel's picks against the float32 reference's, as sets, per query.

    Both sides read the same bfloat16 tensors, so the only difference measured is the kernel's own
    FP8 quantization. A query with no more than `TOPK` readable keys has nothing to rank away and
    must name that whole set exactly; the statistics cover the saturated queries, the only ones a
    pick can move across the top-k boundary of.
    """
    ks, ke = ranges(segments)
    readable = readable_mask(ks, ke)

    q = torch.randn(NUM_Q, HEADS, DIM, device="cuda").bfloat16()
    k = torch.randn(NUM_K, DIM, device="cuda").bfloat16()
    w = torch.randn(NUM_Q, HEADS, device="cuda").bfloat16()

    scores = eager_score_reference(q, k, w).masked_fill(~readable, float("-inf"))
    # A query with fewer than TOPK readable keys fills its surplus picks from the -inf columns.
    ref_selected = selected_mask(scores.topk(TOPK, dim=-1).indices) & readable
    kernel_selected = selected_mask(fp8_indexer(q, k, w, ks.int(), ke.int(), TOPK).long())

    saturated = readable.sum(-1) > TOPK
    assert torch.equal(kernel_selected[~saturated], ref_selected[~saturated]), (
        "a query that could hold every key it may read did not pick them all"
    )
    assert saturated.any(), "vacuous probe: no query has more readable keys than it can pick"

    agreement = (ref_selected & kernel_selected).sum(-1)[saturated] / TOPK
    mean, p1 = agreement.mean().item(), agreement.quantile(0.01).item()
    assert mean > AGREEMENT_MEAN, f"mean set agreement {mean} below {AGREEMENT_MEAN}"
    assert p1 > AGREEMENT_P1, f"p1 set agreement {p1} below {AGREEMENT_P1}"


def test_selection_matches_float64_on_quantized_inputs():
    """The kernel's picks against float64 scores of its own FP8-quantized inputs.

    Only the kernel's float32 rounding differs from the reference, so the picks of every query agree
    up to a key or two at the top-k boundary.
    """
    ks, ke = ranges(SEGMENTS[0])
    readable = readable_mask(ks, ke)

    q = torch.randn(NUM_Q, HEADS, DIM, device="cuda").bfloat16()
    k = torch.randn(NUM_K, DIM, device="cuda").bfloat16()
    w = torch.randn(NUM_Q, HEADS, device="cuda").bfloat16()

    q_fp8, q_scales = per_token_group_quant_fp8(q.reshape(NUM_Q * HEADS, DIM), DIM)
    k_fp8, k_scales = per_token_group_quant_fp8(k, DIM)
    per_head = (q_fp8.double().view(NUM_Q, HEADS, DIM) @ k_fp8.double().T).relu_()
    head_weights = w.double() * q_scales.double().view(NUM_Q, HEADS)
    scores = torch.einsum("th,ths->ts", head_weights, per_head) * k_scales.double().view(1, NUM_K)
    ref_selected = selected_mask(scores.masked_fill(~readable, float("-inf")).topk(TOPK, dim=-1).indices) & readable
    kernel_selected = selected_mask(fp8_indexer(q, k, w, ks.int(), ke.int(), TOPK).long())

    n_picks = readable.sum(-1).clamp(max=TOPK)
    agreement = (ref_selected & kernel_selected).sum(-1)[n_picks > 0] / n_picks[n_picks > 0]
    assert agreement.min().item() >= 1 - 2 / TOPK


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="`logits_dtype` picks the SM100 logits dtype; other GPUs always compute FP32 logits",
)
def test_float32_logits_pick_the_float64_ranking():
    """With FP32 logits (DeepSeek-V4's default) every query picks exactly the float64 top-k of the kernel's own
    FP8-quantized inputs, unless its top-k boundary lies within FP32 rounding. BF16 logits round and tie at the
    boundary and miss it in about half of these queries."""
    ks, ke = ranges(SEGMENTS[0])
    readable = readable_mask(ks, ke)

    q = torch.randn(NUM_Q, HEADS, DIM, device="cuda").bfloat16()
    k = torch.randn(NUM_K, DIM, device="cuda").bfloat16()
    w = torch.randn(NUM_Q, HEADS, device="cuda").bfloat16()

    q_fp8, q_scales = per_token_group_quant_fp8(q.reshape(NUM_Q * HEADS, DIM), DIM)
    q_fp8, w = q_fp8.view(NUM_Q, HEADS, DIM), w.float() * q_scales.view(NUM_Q, HEADS)
    k_fp8, k_scales = per_token_group_quant_fp8(k, DIM)
    per_head = (q_fp8.double() @ k_fp8.double().T).relu_()
    scores = torch.einsum("th,ths->ts", w.double(), per_head) * k_scales.double().view(1, NUM_K)
    scores = scores.masked_fill(~readable, float("-inf"))
    ref_selected = selected_mask(scores.topk(TOPK, dim=-1).indices) & readable
    picks = fp8_indexer_prequantized(q_fp8, k, w, ks.int(), ke.int(), TOPK, logits_dtype="float32")
    kernel_selected = selected_mask(picks.long())

    ranked = scores.sort(dim=-1, descending=True).values
    saturated = readable.sum(-1) > TOPK
    boundary_gap = (ranked[:, TOPK - 1] - ranked[:, TOPK]) / ranked[:, 0].abs()
    decided = ~saturated | (boundary_gap > 1e-5)
    assert decided[saturated].float().mean() > 0.98, "vacuous probe: most top-k boundaries are near-ties"
    assert torch.equal(kernel_selected[decided], ref_selected[decided])


@pytest.mark.skipif(
    not torch.cuda.is_available() or not fp8_indexer_module._deep_select_supported(torch.device("cuda")),
    reason="DeepSelect not installed or not built for this GPU",
)
@pytest.mark.parametrize("topk", [512, 2048])
def test_deep_select_matches_torch_topk(topk, monkeypatch):
    """DeepSelect picks exactly the logits `torch.topk` picks; only which of several tied logits differs.
    Its unsorted output is the same, order included, on every call.

    Integer logits make ties common, at the top-k boundary too. Each row ends at a random `ke` past which
    logits are -inf, like the indexer's causal range.
    """
    rows, cols = 1024, 16384
    logits = torch.randint(-64, 64, (rows, cols), device="cuda").float()
    ke = torch.randint(1, cols + 1, (rows,), device="cuda", dtype=torch.int32)
    in_range = torch.arange(cols, device="cuda")[None, :] < ke[:, None]
    logits = logits.masked_fill(~in_range, float("-inf"))

    deep_select_picks = select_topk(logits, ke, topk, cols)
    for _ in range(3):
        assert torch.equal(select_topk(logits, ke, topk, cols), deep_select_picks)
    deep_select_picks = deep_select_picks.long()
    monkeypatch.setattr(fp8_indexer_module, "_deep_select_supported", lambda device: False)
    torch_picks = select_topk(logits, ke, topk, cols).long()

    def picked_values(picks):
        valid = picks < ke[:, None]
        values = logits.gather(1, picks.clamp(max=cols - 1)).masked_fill(~valid, float("-inf"))
        return values.sort(dim=1, descending=True).values

    assert torch.equal(picked_values(deep_select_picks), picked_values(torch_picks))

    def picked_set(picks):
        return picks.masked_fill(picks >= ke[:, None], cols).sort(dim=1).values

    ranked = logits.sort(dim=1, descending=True).values
    unique_boundary = (ranked[:, topk - 1] != ranked[:, topk]) | (ke <= topk)
    assert unique_boundary.any() and not unique_boundary.all()
    assert torch.equal(picked_set(deep_select_picks)[unique_boundary], picked_set(torch_picks)[unique_boundary])


@pytest.mark.parametrize("segments", SEGMENTS, ids=SEGMENT_IDS)
def test_query_chunks_match_one_pass(segments, monkeypatch):
    """Scoring the queries in chunks picks exactly what one pass over all of them picks.

    The keys are a few distinct rows repeated, so most scores tie and the picks depend on how
    `topk` breaks ties. Chunks of 512 queries leave a ragged last chunk.
    """
    ks, ke = ranges(segments)
    q = torch.randn(NUM_Q, HEADS, DIM, device="cuda").bfloat16()
    k = torch.randn(7, DIM, device="cuda").bfloat16()[torch.randint(0, 7, (NUM_K,), device="cuda")]
    w = torch.randn(NUM_Q, HEADS, device="cuda").bfloat16()

    one_pass = fp8_indexer(q, k, w, ks.int(), ke.int(), TOPK)
    monkeypatch.setattr(fp8_indexer_module, "LOGITS_CHUNK_BYTES", 1)
    chunked = fp8_indexer(q, k, w, ks.int(), ke.int(), TOPK)

    assert torch.equal(chunked, one_pass)


@pytest.mark.parametrize("logits_dtype", ["bfloat16", "float32"])
@pytest.mark.parametrize("segments", SEGMENTS, ids=SEGMENT_IDS)
def test_host_row_lengths_match_full_width(segments, logits_dtype, monkeypatch):
    """Logits only as wide as each chunk's longest row, sized from the host row lengths, pick exactly
    what full-width logits pick. Chunks of 512 queries give each chunk its own width."""
    ks, ke = ranges(segments)
    q = torch.randn(NUM_Q, HEADS, DIM, device="cuda").bfloat16()
    k = torch.randn(NUM_K, DIM, device="cuda").bfloat16()
    w = torch.randn(NUM_Q, HEADS, device="cuda").bfloat16()
    q_fp8, q_scales = per_token_group_quant_fp8(
        q.reshape(NUM_Q * HEADS, DIM).contiguous(), group_size=DIM, use_ue8m0=True, eps=fp8_indexer_module.FP8_EPS
    )
    q_fp8, w = q_fp8.view(NUM_Q, HEADS, DIM), w * q_scales.view(NUM_Q, HEADS)
    monkeypatch.setattr(fp8_indexer_module, "LOGITS_CHUNK_BYTES", 1)

    full = fp8_indexer_prequantized(q_fp8, k, w, ks.int(), ke.int(), TOPK, logits_dtype=logits_dtype)
    host_row_lengths = (ke - ks).clamp_min(0).int().cpu()[None]
    narrow = fp8_indexer_prequantized(
        q_fp8, k, w, ks.int(), ke.int(), TOPK, host_row_lengths=host_row_lengths, logits_dtype=logits_dtype
    )

    assert torch.equal(narrow, full)
