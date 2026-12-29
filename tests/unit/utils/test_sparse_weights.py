import random

import numpy as np
import pytest

from prime_rl.utils.sparse_weights import Header, Index, Layout, PartBuffer, Piece, checksum, held_pages

LAYOUT = Layout(
    "BF16",
    (
        Piece("experts", (300, 512), 0, 70_000),
        Piece("norm", (8,), 0, 8),
        Piece("experts", (300, 512), 100_000, 53_600),
    ),
)


@pytest.mark.parametrize(
    ("rows", "pages"),
    [
        ({"experts": (0, 1)}, [0]),
        # The first piece ends in row 136, and the second one begins in row 195
        ({"experts": (128, 129)}, [1]),
        ({"experts": (137, 195)}, []),
        ({"experts": (0, 300), "norm": (0, 1)}, [0, 1, 2, 3]),
        ({"absent": (0, 300)}, []),
    ],
)
def test_an_engine_reads_only_the_pages_with_its_rows(rows, pages):
    assert held_pages(LAYOUT, rows).tolist() == pages


def test_the_log_keeps_the_last_updates_as_they_were_written():
    """Whatever their sizes. It drops an update before it writes over it."""
    buffer, choose = PartBuffer(LAYOUT, 2, 10_000), random.Random(0)
    buffer.attach(np.zeros(buffer.num_bytes, np.uint8))
    written, sizes = {}, []
    for version in range(300):
        num_changes = choose.choice([0, 10, 3_000, 10_000])
        sizes.append(num_changes)
        base = version if version in (0, 200) else version - 1
        update, index = buffer.begin(version, base, num_changes)
        header = Header.unpack(buffer.data[: Header.STRUCT.size].tobytes())
        start, end = update.index_at, header.changes_at(update)[1] + 2 * num_changes
        assert end <= buffer.num_bytes
        assert all(end <= x.index_at or header.changes_at(x)[1] + 2 * x.num_changes <= start for x in header.updates)
        written[version] = choose.randbytes(end - start - end % 8)
        buffer.data[start:][: len(written[version])] = np.frombuffer(written[version], np.uint8)
        buffer.seal(update, index)

        header = Header.unpack(buffer.data[: Header.STRUCT.size].tobytes())
        versions = [update.version for update in header.updates]
        assert versions == list(range(versions[0], version + 1))
        assert len(versions) > 2 or version < 2 or sum(sizes[-3:]) > buffer.capacity / 2 or 200 in versions
        for update in header.updates:
            assert buffer.data[update.index_at :][: len(written[update.version])].tobytes() == written[update.version]
            index = Index(buffer.data[update.index_at :][: header.index_bytes], header.num_pages, header.num_pieces)
            assert checksum(index.words) == update.index_checksum
        assert [x.version for x in header.updates_to(version, None)] == versions
        if len(versions) > 1:
            assert [x.version for x in header.updates_to(version, versions[0])] == versions[1:]
        assert header.updates_to(version, versions[0] - 2) is None
