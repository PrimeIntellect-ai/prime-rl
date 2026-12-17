import pytest
import torch

from prime_rl.trainer.distributed.per_rank import gathered_fp8
from prime_rl.trainer.distributed.per_rank.compute import gathered_routes

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="pad_routes runs Triton kernels on one GPU"),
]

ALIGN = 128


def routed_slots(rows_per_expert: list[int], top_k: int, seed: int) -> torch.Tensor:
    """A shuffled ``[S, top_k]`` slot map whose packed rows are ``rows_per_expert`` per local expert, -1 elsewhere."""
    num_rows = sum(rows_per_expert)
    generator = torch.Generator().manual_seed(seed)
    tokens = -(-num_rows // top_k) + 7
    flat = torch.full((tokens * top_k,), -1, dtype=torch.int32)
    flat[torch.randperm(flat.numel(), generator=generator)[:num_rows]] = torch.arange(num_rows, dtype=torch.int32)
    return flat.view(tokens, top_k).cuda()


def reference_pad(slots: torch.Tensor, rows_per_expert: list[int]) -> dict[str, torch.Tensor]:
    """The padded maps built on the host: each expert's rows shifted to start at its 128-aligned padded offset."""
    counts = torch.tensor(rows_per_expert)
    padded = (counts + ALIGN - 1) // ALIGN * ALIGN
    starts, padded_starts = counts.cumsum(0) - counts, padded.cumsum(0) - padded
    row_shift = torch.repeat_interleave(padded_starts - starts, counts)
    flat = slots.reshape(-1).cpu().long()
    num_slots, num_padded = flat.numel(), int(padded.sum())
    shifted = torch.where(flat >= 0, flat + row_shift[flat.clamp(min=0)], -1)
    token_of_row = torch.full((num_padded,), -1, dtype=torch.int32)
    slot_of_row = torch.full((num_padded,), num_slots, dtype=torch.int64)
    live = flat >= 0
    token_of_row[shifted[live]] = (torch.arange(num_slots)[live] // slots.shape[1]).to(torch.int32)
    slot_of_row[shifted[live]] = torch.arange(num_slots)[live]
    return {
        "slots": shifted.to(torch.int32).view(slots.shape),
        "token_of_row": token_of_row,
        "slot_of_row": slot_of_row,
        "cu_seqlens": torch.cat((torch.zeros(1, dtype=torch.int64), padded.cumsum(0))).to(torch.int32),
        "expert_of_row": torch.repeat_interleave(torch.arange(len(rows_per_expert)), padded).to(torch.int32),
    }


@pytest.mark.parametrize(
    "rows_per_expert",
    [[5, 130, 0, 256, 1, 127], [128, 128, 128, 128], [0, 0, 300, 0], [1000 + e for e in range(64)]],
    ids=["ragged", "aligned", "empty_experts", "64_experts"],
)
def test_pad_routes_matches_the_host_reference(rows_per_expert):
    """`pad_routes` builds, on the device, the same padded slot map, row tokens, row slots, expert bounds and row
    experts as a host-side reference, including experts with no rows and experts already 128-aligned."""
    slots = routed_slots(rows_per_expert, top_k=4, seed=len(rows_per_expert))
    routes = gathered_routes(slots, torch.tensor(rows_per_expert, device="cuda"), sum(rows_per_expert))
    num_padded = gathered_fp8.padded_rows(torch.tensor(rows_per_expert))
    padded = gathered_fp8.pad_routes(routes, num_padded)
    expected = reference_pad(slots, rows_per_expert)
    assert num_padded == expected["token_of_row"].numel()
    for name, reference in expected.items():
        actual = getattr(padded, name).cpu()
        assert actual.dtype == reference.dtype, f"{name}: {actual.dtype} != {reference.dtype}"
        assert torch.equal(actual, reference), f"{name} differs from the host reference"
