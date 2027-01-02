import asyncio
import gc
from array import array

import pytest

from prime_rl.utils.staging import StagedBytes, StagingBuffer


@pytest.mark.parametrize("kind", ["bytes", "byte_view", "typed_view", "multidimensional_view", "zero_dimensional_view"])
def test_spilled_buffers_keep_every_byte_and_can_be_read_again(kind):
    data = bytes(range(8))
    if kind == "byte_view":
        data = memoryview(data)
    elif kind == "typed_view":
        data = memoryview(array("I", [0x01020304, 0x05060708]))
    elif kind == "multidimensional_view":
        data = memoryview(data).cast("B", shape=(2, 4))
    elif kind == "zero_dimensional_view":
        data = memoryview(array("I", [0x01020304])).cast("B").cast("I", shape=())
    expected = bytes(data)
    payload = StagedBytes(data)
    queue = StagingBuffer("test", max_bytes=0)
    asyncio.run(queue.stage([payload]))
    assert payload.read() == expected
    assert payload.read() == expected
    assert queue.spilled_bytes == len(expected)
    del queue
    assert payload.read() == expected


def test_typed_view_counts_its_full_ram_budget_and_releases_it():
    payload = StagedBytes(memoryview(array("I", [1, 2])))
    expected = bytes(payload.data)
    queue = StagingBuffer("test", max_bytes=len(expected))
    asyncio.run(queue.stage([payload]))
    assert queue.resident_bytes == len(expected)
    overflow = StagedBytes(b"x")
    asyncio.run(queue.stage([overflow]))
    assert overflow.read() == b"x"
    assert queue.spilled_bytes == 1
    assert bytes(payload.read()) == expected
    del payload
    gc.collect()
    assert queue.resident_bytes == 0


def test_mixed_spilled_batch_keeps_offsets_and_bytes_after_owner_release():
    data = [memoryview(array("I", [1, 2])), b"middle", memoryview(array("I", [3])).cast("B").cast("I", shape=())]
    expected = [bytes(item) for item in data]
    payloads = [StagedBytes(item) for item in data]
    queue = StagingBuffer("test", max_bytes=0)
    asyncio.run(queue.stage(payloads))
    assert queue.spilled_bytes == sum(map(len, expected))
    del queue
    assert [payload.read() for payload in payloads] == expected
    assert [payload.read() for payload in reversed(payloads)] == list(reversed(expected))
