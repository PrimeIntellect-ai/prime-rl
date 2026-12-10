import enum

import numpy as np
import pytest

from prime_rl.utils.json_codec import decode, encode


class Color(enum.Enum):
    RED = "red"


def test_numpy():
    assert encode(np.array([0.1, -1.25, np.nan, 1e-7], dtype=np.float32)) == b"[0.1,-1.25,null,1e-7]"
    assert encode({"f16": np.float16(0.1), "i": np.int64(7)}) == b'{"f16":0.099975586,"i":7}'
    wide = np.random.default_rng(0).standard_normal(10_000).astype(np.float32) * np.float32(1e30)
    assert np.array_equal(np.asarray(decode(encode(wide)), dtype=np.float32), wide)


def test_lenient():
    keyed = {1: "a", None: "b", False: "c", Color.RED: "d", "e": ValueError("bad")}
    assert encode(keyed, lenient=True) == b'{"1":"a","null":"b","false":"c","red":"d","e":"bad"}'


@pytest.mark.parametrize("raw", [b'{"a": 1', b"", b'"\xff"', b"NaN"])
def test_invalid_input_raises_value_error(raw):
    with pytest.raises(ValueError):
        decode(raw)
