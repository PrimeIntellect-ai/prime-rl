"""JSON for the files prime-rl writes and reads: compact UTF-8, NaN as null, numpy as numbers."""

from typing import Any

import msgspec
import numpy as np

decode = msgspec.json.decode


def _float32(values: Any) -> Any:
    """Each value at the shortest decimal that round-trips as float32: 0.1, not 0.10000000149011612."""
    return np.asarray(values, dtype=np.float32).astype(str).astype(np.float64).tolist()


def _numpy(obj: Any) -> Any:
    if isinstance(obj, (np.ndarray, np.generic)):
        if obj.dtype.kind == "f" and obj.dtype.itemsize < 8:
            return _float32(obj)
        return obj.tolist()
    raise NotImplementedError


def _numpy_or_str(obj: Any) -> Any:
    if isinstance(obj, (np.ndarray, np.generic)):
        return _numpy(obj)
    if obj is None or isinstance(obj, bool):  # only reaches the hook as a dict key
        return "null" if obj is None else str(obj).lower()
    return str(obj)


_encoder = msgspec.json.Encoder(enc_hook=_numpy)
_lenient_encoder = msgspec.json.Encoder(enc_hook=_numpy_or_str)


def encode(obj: Any, *, lenient: bool = False) -> bytes:
    """``lenient`` writes values and keys JSON can't represent as their ``str()``."""
    return (_lenient_encoder if lenient else _encoder).encode(obj)


def encode_line(obj: Any, *, lenient: bool = False) -> bytes:
    return encode(obj, lenient=lenient) + b"\n"


def encode_indented(obj: Any) -> bytes:
    return msgspec.json.format(encode(obj), indent=2)
