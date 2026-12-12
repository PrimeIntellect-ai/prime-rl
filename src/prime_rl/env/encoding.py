"""msgpack encoding for the env-serve wire."""

import dataclasses
import sys
from datetime import date, datetime
from enum import Enum
from pathlib import Path
from uuid import UUID

import msgpack
import msgspec
import numpy as np
from pydantic_core import to_jsonable_python

# Marker key inside the encoded payload so a decoder can recognize a
# tensor round-trip without disturbing arbitrary user dicts.
TENSOR_TAG = "__torch_tensor__"


@dataclasses.dataclass(slots=True)
class PackedTask:
    """A group's task and, until its last send, the last full request.
    The request ID travels in its own frame, so matching runs can share bytes."""

    raw: msgspec.Raw
    repeat: bool
    _cached: tuple[bytes, bytes] | None = dataclasses.field(default=None, init=False, repr=False)

    def pack_request(self, fields: dict) -> bytes:
        key = msgspec.msgpack.encode(fields) if self.repeat else None
        if self._cached is not None and self._cached[0] == key:
            return self._cached[1]
        packet = msgspec.msgpack.encode({**fields, "task_data": self.raw})
        if key is not None:
            self._cached = key, packet
        return packet


def _encode_array_like(arr: "np.ndarray") -> dict:
    return {
        TENSOR_TAG: True,
        "dtype": str(arr.dtype),
        "shape": list(arr.shape),
        "data": arr.tobytes(),
    }


def msgpack_encoder(obj):
    """
    Custom encoder for non-standard types.

    IMPORTANT: msgpack traverses lists/dicts in optimized C code. This function
    is ONLY called for types msgpack doesn't recognize. This avoids the massive
    performance penalty of recursing through millions of tokens in Python.

    Handles: Path, UUID, sets, Enum, datetime, Pydantic models, numpy scalars,
    numpy arrays, torch tensors, and dataclasses (e.g. renderers'
    ``MultiModalData`` / ``PlaceholderRange``). Tensors and ndarrays are
    encoded as ``{__torch_tensor__: True, dtype, shape, data}``.
    Other types use Pydantic's JSON conversions; unsupported types still raise.
    Does NOT handle: lists, dicts, basic types (msgpack does this natively in C).
    """
    if isinstance(obj, (Path, UUID)):
        return str(obj)
    elif isinstance(obj, (set, frozenset)):
        return list(obj)
    elif isinstance(obj, Enum):
        return obj.value
    elif isinstance(obj, (datetime, date)):
        return obj.isoformat()
    elif isinstance(obj, (np.integer, np.floating)):
        return obj.item()
    elif isinstance(obj, np.ndarray):
        return _encode_array_like(obj)
    elif (_torch := sys.modules.get("torch")) is not None and isinstance(obj, _torch.Tensor):
        # Read torch off ``sys.modules`` instead of importing: text-only
        # consumers never load torch, so this branch stays cold for them.
        # Any tensor reaching the encoder implies torch is already in the
        # process (you can't construct one otherwise).
        arr = obj.detach().cpu().contiguous().numpy()
        return _encode_array_like(arr)
    elif hasattr(obj, "model_dump"):
        return obj.model_dump()
    elif dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return dataclasses.asdict(obj)
    else:
        return to_jsonable_python(obj)


def pack(payload: object) -> bytes:
    return msgpack.packb(payload, default=msgpack_encoder, use_bin_type=True)


def unpack(data: bytes | memoryview) -> object:
    # Env-defined dicts (`info`, `metrics`, task data) may be keyed by int.
    return msgpack.unpackb(data, raw=False, strict_map_key=False)
