from types import SimpleNamespace

import numpy as np
import pytest

from prime_rl.transports.batch.materialize import _pack_routed_experts
from prime_rl.transports.batch.types import RoutedExperts


def _sample(rows: int | None):
    if rows is None:
        return SimpleNamespace(routed_experts=None)
    return SimpleNamespace(routed_experts=RoutedExperts(data=bytes(range(rows * 2)), shape=[rows, 1, 2], dtype="uint8"))


def test_routing_on_every_sample_is_concatenated():
    packed = _pack_routed_experts([_sample(2), _sample(3)])
    assert packed.shape == [5, 1, 2]
    assert packed.data == bytes(range(4)) + bytes(range(6))


def test_no_routing_packs_none():
    assert _pack_routed_experts([_sample(None), _sample(None)]) is None


def test_mixed_routing_drops_it_for_the_micro_batch():
    # A rollout restored from a checkpoint taken before router replay was on carries no routing.
    assert _pack_routed_experts([_sample(2), _sample(None)]) is None


def test_promote_routed_experts_preserves_wide_ids_and_padding_rows():
    from prime_rl.transports.payload import _fill_missing_routing

    wide = np.array([256, 513, 2, 1000], dtype=np.uint16)
    original = RoutedExperts(data=wide.tobytes(), shape=[2, 1, 2], dtype="uint16")
    samples = [_sample(1), SimpleNamespace(routed_experts=original), _sample(None)]
    samples[-1].token_ids = range(4)
    ref = SimpleNamespace(fields=["routed_experts"], routed_shape=[1, 2], routed_dtype="uint8")
    _fill_missing_routing(samples, [ref] * 3)
    packed = _pack_routed_experts(samples)
    assert packed.shape == [7, 1, 2] and packed.dtype == "uint16"
    np.testing.assert_array_equal(np.frombuffer(packed.data, packed.dtype), [0, 1, *wide, 0, 1, *wide, 0, 1])
    assert original.data == wide.tobytes() and samples[0].routed_experts.dtype == "uint8"


def test_misaligned_routing_cannot_borrow_bytes_from_next_agent():
    samples = [_sample(1), _sample(1)]
    samples[0].routed_experts.data = bytes(1)
    samples[1].routed_experts.data = bytes(3)
    with pytest.raises(AssertionError, match="bytes"):
        _pack_routed_experts(samples)
