import pytest

from prime_rl.utils.sparse_weights import Layout, Piece, held_pages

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
