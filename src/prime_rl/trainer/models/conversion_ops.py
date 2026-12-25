"""Declarative, invertible state-dict conversion operators.

Every prime-rl model converts between the HuggingFace checkpoint layout and
the PrimeRL training layout. A model declares that conversion as a chain of
small operators, each of which knows how to go *both* directions:

    forward  (``hf_to_prime``):  HF checkpoint  ->  PrimeRL training layout
    backward (``prime_to_hf``):  PrimeRL training layout  ->  HF checkpoint

A model declares a flat list of ``ConvOp``\\ s (with concrete, fully-templated
keys). :func:`apply_hf_to_prime` plays them in order;
:func:`apply_prime_to_hf` plays each op's backward in reverse order. The
conversion is thus defined once and the inverse falls out for free.

Design constraints:

* **Sharding-aware, no gathers.** Pure name ops (:class:`Rename`,
  :class:`PrefixRename`, :class:`Drop`) are value-agnostic, so they operate on
  DTensors/local shards untouched. :class:`Stack` stacks/unstacks along a
  new (expert) dim and takes an ``index_offset`` so a rank can unstack just its *local* experts into
  globally-numbered per-expert keys — no all-gather. Any op that genuinely
  needs a full tensor is the caller's responsibility to gather first (via the
  trainer's ``resolve_dtensors``); none of the ops here gather on their own.
* **Every op is present-guarded** — it no-ops when its inputs are absent — so
  the same per-layer op list can be emitted for every layer and simply skips
  dense / non-matching layers.
* **"Backward" means "emit the HF checkpoint layout"**, not necessarily
  a strict mathematical inverse.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Callable

import torch
from torch import Tensor
from torch.overrides import TorchFunctionMode

StateDict = dict[str, Tensor]


class ConvOp(ABC):
    @property
    def preserves_rows(self) -> bool:
        """True if converting the inputs sliced to ``[a:b]`` along dim 0 gives the outputs sliced to ``[a:b]`` along dim 0.
        The streaming loader then converts each rank's dim-0 shard alone. False is always safe: it only reads whole tensors."""
        return False

    @abstractmethod
    def hf_to_prime(self, sd: StateDict) -> None: ...

    @abstractmethod
    def prime_to_hf(self, sd: StateDict) -> None: ...


class ChunkedConvOp(ConvOp):
    """Convert one runtime weight into independent, final HF-format packets.

    The iterator must yield exactly ``shard_count`` entries, one per shard.
    Ranks that do not receive the resolved rows yield ``None``.
    The caller supplies row resolution, which may gather distributed rows.
    Other conversion operations must not depend on or transform these packet keys.
    """

    runtime_weight: str
    shard_count: int

    @abstractmethod
    def iter_prime_to_hf(
        self, weight: Tensor, resolve_rows: Callable[[Tensor, int, int], Tensor | None]
    ) -> Iterator[StateDict | None]: ...

    def source_shard_keys(self) -> list[str] | None:
        """Ordered HF shard keys concatenated along dim 0 by ``hf_to_prime``, or None if not a dim-0 concat."""
        return None

    def prime_to_hf(self, sd: StateDict) -> None:
        if self.runtime_weight not in sd:
            return
        weight = sd.pop(self.runtime_weight)
        for packet in self.iter_prime_to_hf(weight, lambda value, start, stop: value[start:stop]):
            if packet is not None:
                sd.update(packet)


def apply_hf_to_prime(sd: StateDict, ops: list[ConvOp]) -> StateDict:
    """Play the chain forward (HF -> prime), in place."""
    for op in ops:
        op.hf_to_prime(sd)
    return sd


def apply_prime_to_hf(sd: StateDict, ops: list[ConvOp]) -> StateDict:
    """Play each op's backward in reverse order (prime -> HF), in place."""
    for op in reversed(ops):
        op.prime_to_hf(sd)
    return sd


# --------------------------------------------------------------------------- #
# Name operators (value-agnostic — safe on DTensors / shards, no gather)
# --------------------------------------------------------------------------- #


@dataclass
class Rename(ConvOp):
    """Rename a single key. ``hf`` is the HF name, ``prime`` the PrimeRL name."""

    hf: str
    prime: str

    def hf_to_prime(self, sd: StateDict) -> None:
        if self.hf in sd:
            sd[self.prime] = sd.pop(self.hf)

    def prime_to_hf(self, sd: StateDict) -> None:
        if self.prime in sd:
            sd[self.hf] = sd.pop(self.prime)


@dataclass
class PrefixRename(ConvOp):
    """Rename every key under a prefix (e.g. ``backbone.`` <-> ``model.``,
    ``mixer.`` <-> ``mamba.``, ``block_sparse_moe.`` <-> ``mlp.``)."""

    hf: str
    prime: str

    @staticmethod
    def _swap(sd: StateDict, old: str, new: str) -> None:
        for key in [k for k in sd if k.startswith(old)]:
            sd[new + key[len(old) :]] = sd.pop(key)

    def hf_to_prime(self, sd: StateDict) -> None:
        self._swap(sd, self.hf, self.prime)

    def prime_to_hf(self, sd: StateDict) -> None:
        self._swap(sd, self.prime, self.hf)


@dataclass
class Drop(ConvOp):
    """Drop keys (by exact name or prefix) that have no counterpart in the
    other format. Symmetric: removes matching keys whenever present, in either
    direction — covers prime-only runtime buffers dropped on the way to HF
    (``tokens_per_expert``, ``reorderer``) and HF-only keys dropped on the way
    to prime (e.g. NemotronH ``mtp.*`` multi-token-prediction heads). Only use
    for keys that are genuinely absent from one side, so neither direction
    needs to recreate them."""

    name: str
    is_prefix: bool = False

    def matches(self, key: str) -> bool:
        return key.startswith(self.name) if self.is_prefix else key == self.name

    def _drop(self, sd: StateDict) -> None:
        for key in [k for k in sd if self.matches(k)]:
            del sd[key]

    def hf_to_prime(self, sd: StateDict) -> None:
        self._drop(sd)

    def prime_to_hf(self, sd: StateDict) -> None:
        self._drop(sd)


@dataclass
class Passthrough(Drop):
    """A :class:`Drop` of HF keys the trainer never holds but inference still loads (e.g. a frozen vision tower):
    the weight export copies them unchanged from the source checkpoint."""


LAYER_INDEX = re.compile(r"layers\.(\d+)\.")


@dataclass
class DropLayersFrom(ConvOp):
    """Drop every ``layers.{i}.*`` key with ``i >= first``: the checkpoint layers a model truncated to ``first`` lacks."""

    first: int

    def _drop(self, sd: StateDict) -> None:
        for key in [k for k in sd if (match := LAYER_INDEX.match(k)) and int(match.group(1)) >= self.first]:
            del sd[key]

    def hf_to_prime(self, sd: StateDict) -> None:
        self._drop(sd)

    def prime_to_hf(self, sd: StateDict) -> None:
        self._drop(sd)


# --------------------------------------------------------------------------- #
# Value operators
# --------------------------------------------------------------------------- #


@dataclass
class Stack(ConvOp):
    """Stack a variable-cardinality ``{e}``-indexed group of keys into one
    tensor along a NEW leading dim, and unstack back.

    ``item`` is the per-element key pattern with an ``{e}`` placeholder, e.g.
    ``"…mlp.experts.{e}.gate_proj.weight"``; ``stacked`` is the combined key.
    Not MoE-specific — any indexed group (experts, layers, ...) fits.

    * forward: collect contiguous elements ``0..N-1`` and ``torch.stack`` them.
    * backward: unstack along ``dim`` into per-element keys, numbering from
      ``index_offset`` (0 for a full tensor; the global id of local row 0 when
      serving a shard — so a rank can unstack just its local slice into
      globally-numbered keys without gathering).
    """

    stacked: str
    item: str
    dim: int = 0
    index_offset: int = 0

    def hf_to_prime(self, sd: StateDict) -> None:
        items: list[Tensor] = []
        e = 0
        while self.item.format(e=e) in sd:
            items.append(sd.pop(self.item.format(e=e)))
            e += 1
        if items:
            sd[self.stacked] = torch.stack(items, dim=self.dim)

    def prime_to_hf(self, sd: StateDict) -> None:
        if self.stacked not in sd:
            return
        t = sd.pop(self.stacked)
        for e in range(t.shape[self.dim]):
            sd[self.item.format(e=self.index_offset + e)] = t.select(self.dim, e)


@dataclass
class SplitConcat(ConvOp):
    """Split one tensor into fixed parts along an EXISTING dim, and concat back.

    ``parts`` is ``[(key, size), ...]``; ``size=None`` means an equal split
    across all parts. Forward (HF -> prime) splits ``combined`` into the part
    keys (views); backward concatenates them back. Used e.g. for the
    transformers-v5 fused ``gate_up_proj`` (two equal halves on dim 1), but is
    a general structural primitive.
    """

    combined: str
    parts: list[tuple[str, "int | None"]]
    dim: int = 0

    @property
    def preserves_rows(self) -> bool:
        return self.dim != 0

    def _sizes(self, total: int) -> list[int]:
        if all(size is None for _, size in self.parts):
            n = len(self.parts)
            assert total % n == 0, f"{self.combined}: dim {self.dim} size {total} not divisible by {n} parts"
            return [total // n] * n
        sizes: list[int] = []
        for _, size in self.parts:
            assert size is not None
            sizes.append(int(size))
        return sizes

    def hf_to_prime(self, sd: StateDict) -> None:
        if self.combined not in sd:
            return
        t = sd.pop(self.combined)
        offset = 0
        for (key, _), size in zip(self.parts, self._sizes(t.shape[self.dim])):
            sd[key] = t.narrow(self.dim, offset, size)
            offset += size

    def prime_to_hf(self, sd: StateDict) -> None:
        if not all(key in sd for key, _ in self.parts):
            return
        tensors = [sd.pop(key) for key, _ in self.parts]
        sd[self.combined] = torch.cat(tensors, dim=self.dim)


@dataclass
class MapValue(ConvOp):
    """Apply a value transform to one key: ``forward`` runs HF->prime, ``backward`` prime->HF. For non-structural
    conversions, such as a dtype the checkpoint stores a tensor in."""

    prime: str  # the PrimeRL-side key the value lives under (after any rename)
    forward: Callable[[Tensor], Tensor]
    backward: Callable[[Tensor], Tensor]

    def hf_to_prime(self, sd: StateDict) -> None:
        if self.prime in sd:
            sd[self.prime] = self.forward(sd[self.prime])

    def prime_to_hf(self, sd: StateDict) -> None:
        if self.prime in sd:
            sd[self.prime] = self.backward(sd[self.prime])


@dataclass
class SqueezeLeading(ConvOp):
    """Backward-only: if a prime key carries a leading singleton dim that HF
    doesn't expect, drop it (GLM shared experts stored as ``(1, …)``). Forward
    is a no-op — prime tolerates either shape and the dim is only stripped when
    emitting HF."""

    key: str

    def hf_to_prime(self, sd: StateDict) -> None:
        return None

    def prime_to_hf(self, sd: StateDict) -> None:
        if self.key in sd and sd[self.key].shape[0] == 1:
            sd[self.key] = sd[self.key][0]


# --------------------------------------------------------------------------- #
# Control flow
# --------------------------------------------------------------------------- #


@dataclass
class Conditional(ConvOp):
    """Run ``then`` or ``else_`` depending on a predicate over the state dict.

    The predicate is evaluated independently in each direction against the
    *current* state dict (``hf_to_prime`` sees HF keys, ``prime_to_hf`` sees
    PrimeRL keys), so the branch chosen on the way back can legitimately differ
    from the way out (e.g. accept a fused *or* per-expert HF input, but always
    emit per-expert)."""

    predicate: Callable[[StateDict], bool]
    then: list[ConvOp]
    else_: list[ConvOp] = field(default_factory=list)

    def hf_to_prime(self, sd: StateDict) -> None:
        apply_hf_to_prime(sd, self.then if self.predicate(sd) else self.else_)

    def prime_to_hf(self, sd: StateDict) -> None:
        branch = self.then if self.predicate(sd) else self.else_
        apply_prime_to_hf(sd, branch)


@dataclass
class Sequence(ConvOp):
    """Bundle several ops into one (forward in order, backward reversed). Lets a
    helper return a single ``ConvOp`` built from base ops."""

    ops: list[ConvOp]

    def hf_to_prime(self, sd: StateDict) -> None:
        apply_hf_to_prime(sd, self.ops)

    def prime_to_hf(self, sd: StateDict) -> None:
        apply_prime_to_hf(sd, self.ops)


def key_present(name: str) -> Callable[[StateDict], bool]:
    return lambda sd: name in sd


# --------------------------------------------------------------------------- #
# Shared composition helper for Llama-style routed experts (prime gate_proj=gate,
# down_proj=down, up_proj=up). Used by several models' converting_<model>.py.
# --------------------------------------------------------------------------- #

GATE_DOWN_UP = (("gate_proj", "gate_proj"), ("down_proj", "down_proj"), ("up_proj", "up_proj"))


def routed_experts_op(
    prefix: str,
    *,
    hf_experts: str,
    prime_experts: str,
    proj_order=GATE_DOWN_UP,
    hf_proj_suffix: str = ".weight",
    fused: bool = False,
) -> ConvOp:
    """Compose the routed-experts conversion for one layer from base ops.

    Per-expert HF weights <-> stacked prime tensors is a :class:`Stack` per
    proj. ``hf_experts``/``prime_experts`` are the (relative) expert container
    names (e.g. ``mlp.experts`` / ``block_sparse_moe.experts``); ``proj_order``
    maps prime projection names to the HF per-expert proj name.

    With ``fused`` set, the transformers-v5 fused ``gate_up_proj`` input is also
    accepted: a :class:`Conditional` on its presence splits it (dim 1) into
    gate_proj/up_proj and renames ``down_proj``; otherwise the per-expert
    ``Stack``s run. Prime always stores split gate/down/up projections, so the
    backward path always goes through the per-expert ``Stack`` unstack (the
    fused key is absent in prime, so the conditional takes the else branch)."""
    stacks: list[ConvOp] = [
        Stack(
            stacked=f"{prefix}.{prime_experts}.{wn}",
            item=f"{prefix}.{hf_experts}.{{e}}.{hf_proj}{hf_proj_suffix}",
        )
        for wn, hf_proj in proj_order
    ]
    if not fused:
        return Sequence(stacks)
    gate_up = f"{prefix}.{hf_experts}.gate_up_proj"
    fused_then = [
        SplitConcat(
            combined=gate_up,
            parts=[
                (f"{prefix}.{prime_experts}.gate_proj", None),
                (f"{prefix}.{prime_experts}.up_proj", None),
            ],
            dim=1,
        ),
        Rename(f"{prefix}.{hf_experts}.down_proj", f"{prefix}.{prime_experts}.down_proj"),
    ]
    return Conditional(key_present(gate_up), then=fused_then, else_=stacks)


class _RecordConcatenations(TorchFunctionMode):
    """Record ``torch.cat`` calls on meta tensors so concat outputs survive conversion."""

    def __init__(self) -> None:
        self.concatenations: dict[int, tuple[Tensor, tuple[Tensor, ...], int, int]] = {}

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        result = func(*args, **kwargs)
        if func is torch.cat and kwargs.get("out") is None:
            parts = args[0] if args else kwargs["tensors"]
            dim = args[1] if len(args) > 1 else kwargs.get("dim", 0)
            self.concatenations[id(result)] = (result, tuple(parts), dim, result._version)
        return result


def _lora_shapes_match(base: torch.Size, lora_a: torch.Size, lora_b: torch.Size, lead: int) -> bool:
    if len(base) - lead < 2 or len(lora_a) != len(base) or len(lora_b) != len(base):
        return False
    return (
        lora_a[:-2] == base[:-2]
        and lora_b[:-2] == base[:-2]
        and lora_b[-2] == base[-2]
        and lora_a[-1] == base[-1]
        and lora_b[-1] == lora_a[-2]
    )


def view_mapping(
    ops: list[ConvOp],
    shapes: dict[str, torch.Size],
    loras: dict[str, tuple[str, str, float]] | None = None,
) -> dict[str, dict] | None:
    """Each HF tensor of the prime -> HF conversion of a state dict with these keys and shapes, as
    ``{"from": prime_key, "index": [...]}`` views, ``{"base", "lora_a", "lora_b", "scale"}`` LoRA
    merges, or ``{"concat": [...], "dim": int}`` concatenations. Found by playing the real
    conversion on meta tensors. None when an HF tensor needs another transform."""
    loras = loras or {}
    adapter_keys: set[str] = set()
    for base_key, (lora_a, lora_b, _) in loras.items():
        if base_key not in shapes or lora_a not in shapes or lora_b not in shapes:
            return None
        adapter_keys.add(lora_a)
        adapter_keys.add(lora_b)

    base_shapes = {key: shape for key, shape in shapes.items() if key not in adapter_keys}
    if any("lora_A" in key or "lora_B" in key or ".base_layer." in key for key in base_shapes):
        return None

    prime = {key: torch.empty(shape, device="meta") for key, shape in base_shapes.items()}
    tensor_id_to_key = {id(tensor): key for key, tensor in prime.items()}
    used_loras: set[str] = set()

    def _entry(tensor: Tensor) -> dict | None:
        base = tensor if tensor._base is None else tensor._base
        lead = base.dim() - tensor.dim()
        if (
            id(base) not in tensor_id_to_key
            or base._version != 0
            or lead < 0
            or tensor.shape != base.shape[lead:]
            or tensor.stride() != base.stride()[lead:]
        ):
            return None
        index, offset = [], tensor.storage_offset()
        for stride in base.stride()[:lead]:
            index.append(offset // stride)
            offset %= stride
        source = tensor_id_to_key[id(base)]
        view = {"from": source, "index": index}
        if source not in loras:
            return view
        lora_a, lora_b, scale = loras[source]
        if not _lora_shapes_match(shapes[source], shapes[lora_a], shapes[lora_b], lead):
            return None
        used_loras.add(source)
        return {
            "base": view,
            "lora_a": {"from": lora_a, "index": index},
            "lora_b": {"from": lora_b, "index": index},
            "scale": scale,
        }

    with _RecordConcatenations() as recorder:
        converted = apply_prime_to_hf(dict(prime), ops)

    views = {}
    for name, tensor in converted.items():
        if id(tensor) in recorder.concatenations:
            _, parts, dim, version = recorder.concatenations[id(tensor)]
            if tensor._version != version or len(parts) < 2 or type(dim) is not int:
                return None
            part_entries = [_entry(part) for part in parts]
            if any(part is None for part in part_entries):
                return None
            views[name] = {"concat": part_entries, "dim": dim}
        else:
            entry = _entry(tensor)
            if entry is None:
                return None
            views[name] = entry
    if used_loras != set(loras):
        return None
    return views
