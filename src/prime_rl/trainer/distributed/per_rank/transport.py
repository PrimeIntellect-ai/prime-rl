"""How the gathered dispatcher's rows move between the expert-parallel ranks: a transfer starts (`Transport.start`)
and returns a ticket, and the caller waits for it where its result is first needed (`Transport.wait`; `peek` takes one
group of its tensors early). The dispatcher makes the same calls in the same order on every transport:

- `LocalTransport`, without expert parallelism: the rows are written straight to their destination;
- `NcclTransport`: a blocking all-to-all per tensor at the start, so the wait returns at once;
- `copy_engine_transport.CopyEngineTransport`: peer-to-peer copies on copy engines, which take no SMs, waited for
  where the result is needed, so that compute runs while the rows travel.

A transfer's rows are laid out by `Splits`. A sender writes the rows it sends (destination-major) through a `Writer`,
which receives one ``[send rows, C]`` tensor per payload and, where the transport delivers them directly, the rows the
rank sends to itself (`OwnRows`); a receiver gets each source's rows from that source's first row on.

Every rank of the group must start the same transfers in the same order. A ticket is a CPU float64 scalar holding the
transfer's id, so that it can pass between custom ops and carry the reverse transfer's ticket as its gradient.
"""

import itertools
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch import Tensor

from prime_rl.trainer.distributed.per_rank.ops import OwnRows

Writer = Callable[[list[Tensor], list[OwnRows | None]], None]


@dataclass(frozen=True)
class Splits:
    """The rows of one transfer as this rank sees them: the rows it sends to every rank (``send``), from row
    ``send_first[d]`` of its ``send_rows`` send rows on, and receives from every rank (``recv``), into rows
    ``recv_first[s]:`` of its ``recv_rows`` received rows; and for every source rank, the rows of its send buffer
    (``peer_send_rows``) and the first of them it sends here (``peer_first``)."""

    send: list[int]
    recv: list[int]
    send_first: list[int]
    recv_first: list[int]
    send_rows: int
    recv_rows: int
    peer_send_rows: list[int]
    peer_first: list[int]

    @staticmethod
    def from_matrix(matrix: list[list[int]], rank: int) -> "Splits":
        """Rows packed back to back: ``matrix[s][d]`` rows from every rank s to every rank d."""
        send = matrix[rank]
        recv = [row[rank] for row in matrix]
        return Splits(
            send=send,
            recv=recv,
            send_first=_starts(send),
            recv_first=_starts(recv),
            send_rows=sum(send),
            recv_rows=sum(recv),
            peer_send_rows=[sum(row) for row in matrix],
            peer_first=[sum(row[:rank]) for row in matrix],
        )

    def own(self, rank: int) -> tuple[int, int, int]:
        """The rows this rank sends to itself: send rows ``lo:hi`` to received rows ``shift:``."""
        lo = self.send_first[rank]
        return lo, lo + self.send[rank], self.recv_first[rank]


def _starts(counts: list[int]) -> list[int]:
    return [sum(counts[:i]) for i in range(len(counts))]


def splits(host: Tensor, rank: int, to_experts: bool) -> Splits | None:
    """A transfer's `Splits` from the ``[ranks, ranks]`` split matrix of the dispatch (rows from every rank to every
    rank) that the dispatcher passes its ops. ``to_experts`` is the dispatch's direction (the dispatch and the
    combine's gradient); otherwise the reverse one (the combine and the dispatch's gradient). None for one rank (an
    empty ``host``), which sends every row to itself."""
    if host.numel() == 0:
        return None
    matrix = host.tolist()
    if not to_experts:
        matrix = [list(row) for row in zip(*matrix)]
    return Splits.from_matrix(matrix, rank)


def ticket_fake() -> Tensor:
    return torch.empty((), dtype=torch.float64)


class Transport(ABC):
    """Starts transfers among the ranks of one group and hands out their received tensors (see the module
    docstring). ``name`` keys it for the custom ops (`transport_named`)."""

    rank: int
    world: int

    def __init__(self, name: str) -> None:
        self.name = name
        _TRANSPORTS[name] = self

    @abstractmethod
    def start(self, splits: Splits | None, groups: list[list[Tensor]], write: Writer, reserve: int = 0) -> Tensor:
        """Start a transfer of the rows ``write`` writes, into ``groups`` (lists of receive tensors, ``[recv_rows,
        ...]`` contiguous; a group's tensors are complete together, each group after the one before). ``reserve`` is
        the largest transfer's bytes per rank, for a transport that sizes buffers. Returns the ticket."""

    @abstractmethod
    def peek(self, ticket: Tensor, group: int) -> tuple[Tensor, ...]:
        """Group ``group``'s tensors, complete on the current stream; the ticket stays."""

    @abstractmethod
    def wait(self, ticket: Tensor) -> tuple[Tensor, ...]:
        """All the transfer's tensors, complete on the current stream; the ticket goes."""


class _Immediate(Transport):
    """A transport whose transfers complete when they start: the tensors are kept until the wait."""

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self._ids = itertools.count(1)
        self._pending: dict[int, list[list[Tensor]]] = {}

    def _keep(self, groups: list[list[Tensor]]) -> Tensor:
        ticket = next(self._ids)
        self._pending[ticket] = groups
        return torch.tensor(float(ticket), dtype=torch.float64)

    def peek(self, ticket: Tensor, group: int) -> tuple[Tensor, ...]:
        return tuple(self._pending[int(ticket.item())][group])

    def wait(self, ticket: Tensor) -> tuple[Tensor, ...]:
        groups = self._pending.pop(int(ticket.item()), None)
        if groups is None:
            raise RuntimeError(f"{self.name}: transfer {int(ticket.item())} is unknown or was already waited for")
        return tuple(t for group in groups for t in group)


class LocalTransport(_Immediate):
    """One rank: the writer writes straight into the receive tensors."""

    rank, world = 0, 1

    def __init__(self) -> None:
        super().__init__("local")

    def start(self, splits: Splits | None, groups: list[list[Tensor]], write: Writer, reserve: int = 0) -> Tensor:
        write([t for group in groups for t in group], [None] * sum(len(group) for group in groups))
        return self._keep(groups)


class NcclTransport(_Immediate):
    """A blocking all-to-all (NCCL, or gloo off CUDA) per payload, on the current stream."""

    def __init__(self, group: dist.ProcessGroup) -> None:
        super().__init__(f"nccl:{group.group_name}")
        self.group = group
        self.rank, self.world = group.rank(), group.size()

    def start(self, splits: Splits | None, groups: list[list[Tensor]], write: Writer, reserve: int = 0) -> Tensor:
        assert splits is not None
        payloads = [t for group in groups for t in group]
        sends = [t.new_empty((splits.send_rows, *t.shape[1:])) for t in payloads]
        write(sends, [None] * len(payloads))
        for send, recv in zip(sends, payloads):
            # As bytes: the collectives may not take every payload dtype (FP8).
            dist.all_to_all_single(
                recv.view(torch.uint8), send.view(torch.uint8), splits.recv, splits.send, group=self.group
            )
        return self._keep(groups)


_TRANSPORTS: dict[str, Transport] = {}


def transport_named(name: str) -> Transport:
    return _TRANSPORTS[name]


def local_transport() -> Transport:
    return _TRANSPORTS.get("local") or LocalTransport()


def nccl_transport(group: dist.ProcessGroup) -> Transport:
    return _TRANSPORTS.get(f"nccl:{group.group_name}") or NcclTransport(group)
