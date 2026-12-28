"""The gathered dispatch's transfers on the copy-engine all-to-all (``model.moe.dispatch.copy_engine``,
`distributed.copy_engine`): every transfer is pulled by copy engines on a stream of its own, which take no SMs, and the
dispatcher waits for it where its result is first needed, so that the shared expert's forward runs while the combine's
rows travel, its backward while the combine's gradient travels, and the up-projection's weight gradient while the
dispatch's gradient travels (`gathered_dispatcher`).

The writer of every transfer's rows writes them straight into the sender's symmetric-memory slot (the dispatch's
scatters, the compute's weighted sum and input gradient, the scatter of the combine's gradient), and the rows a rank
sends to itself straight to their destination. A sender's payloads have their regions in its slot one after the
other, 16-byte aligned; a receiver finds its rows in every sender's region from the `transport.Splits` of the
transfer, the split matrix every rank receives with the counts.
"""

import torch
import torch.distributed as dist
from torch import Tensor

from prime_rl.trainer.distributed.copy_engine import Copy, engine
from prime_rl.trainer.distributed.per_rank.transport import _TRANSPORTS, Splits, Transport, Writer

_ALIGN = 16


def _ticket(value: int) -> Tensor:
    return torch.tensor(float(value), dtype=torch.float64)


def _id(ticket: Tensor) -> int:
    return int(ticket.item())


def _regions(row_bytes: list[int], rows: int) -> tuple[list[int], int]:
    """The byte offsets of payloads of ``rows`` rows of ``row_bytes`` each, one after the other in a slot, 16-byte
    aligned, and their end."""
    offsets, offset = [], 0
    for b in row_bytes:
        offsets.append(offset)
        offset += -(-rows * b // _ALIGN) * _ALIGN
    return offsets, offset


class CopyEngineTransport(Transport):
    """`transport.Transport` on the copy-engine all-to-all of ``group`` (see the module docstring)."""

    def __init__(self, group: dist.ProcessGroup) -> None:
        super().__init__(f"copy_engine:{group.group_name}")
        self.group_name = group.group_name
        self.rank, self.world = group.rank(), group.size()

    def start(self, splits: Splits | None, groups: list[list[Tensor]], write: Writer, reserve: int = 0) -> Tensor:
        """Write this rank's rows into its next slot and start pulling every peer's rows here, one group after the
        other. Slots too small for any sender's regions grow, to at least ``reserve`` (`CopyEngineAllToAll.fit`):
        every rank computes the same regions, from the split matrix."""
        assert splits is not None
        payloads = [p for group in groups for p in group]
        row_bytes = [p.shape[1] * p.element_size() for p in payloads]
        layouts = [_regions(row_bytes, rows) for rows in splits.peer_send_rows]
        needed = max(end for _, end in layouts)
        eng = engine(self.group_name, max(needed, reserve))
        eng.fit(needed, reserve)
        epoch, slot = eng.acquire()
        rank = self.rank
        rows = splits.send_rows
        lo, hi, shift = splits.own(rank)
        outs = [
            slot[offset : offset + rows * b].view(p.dtype).view(rows, *p.shape[1:])
            for b, offset, p in zip(row_bytes, layouts[rank][0], payloads)
        ]
        write(outs, [(p, lo, hi, shift) for p in payloads])
        # Rotated: the i-th copies of all ranks read from i different ranks, so no rank's links serve two readers at once.
        sources = [(rank + i) % self.world for i in range(1, self.world)]
        copy_groups, k = [], 0
        for group in groups:
            copies = []
            for src in sources:
                for j, dst in enumerate(group):
                    b = row_bytes[k + j]
                    src_offset = layouts[src][0][k + j] + splits.peer_first[src] * b
                    copies.append(Copy(dst, splits.recv_first[src] * b, src, src_offset, splits.recv[src] * b))
            copy_groups.append((copies, tuple(group)))
            k += len(group)
        return _ticket(eng.start(epoch, copy_groups))

    def peek(self, ticket: Tensor, group: int) -> tuple[Tensor, ...]:
        return engine(self.group_name).peek(_id(ticket), group)

    def wait(self, ticket: Tensor) -> tuple[Tensor, ...]:
        return engine(self.group_name).wait(_id(ticket))


def copy_engine_transport(group: dist.ProcessGroup) -> Transport:
    return _TRANSPORTS.get(f"copy_engine:{group.group_name}") or CopyEngineTransport(group)
