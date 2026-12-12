from types import SimpleNamespace

from prime_rl.transports.batch.materialize import _pack_routed_experts
from prime_rl.transports.batch.types import RoutedExperts


def _sample(rows: int | None):
    if rows is None:
        return SimpleNamespace(routed_experts=None)
    return SimpleNamespace(
        routed_experts=RoutedExperts(data=bytearray(range(rows * 2)), shape=[rows, 1, 2], dtype="uint8")
    )


def test_routing_on_every_sample_is_concatenated():
    packed = _pack_routed_experts([_sample(2), _sample(3)])
    assert packed.shape == [5, 1, 2]
    assert isinstance(packed.data, bytearray)
    assert packed.data == bytes(range(4)) + bytes(range(6))

    sample = _sample(2)
    single = _pack_routed_experts([sample])
    assert single.data is sample.routed_experts.data
    assert single.shape is not sample.routed_experts.shape


def test_no_routing_packs_none():
    assert _pack_routed_experts([_sample(None), _sample(None)]) is None


def test_mixed_routing_drops_it_for_the_micro_batch():
    # A rollout restored from a checkpoint taken before router replay was on carries no routing.
    assert _pack_routed_experts([_sample(2), _sample(None)]) is None
