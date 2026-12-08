"""Pairing a branch's inline images with its expanded image placeholder runs (``trajectories._branch_mm``)."""

from types import SimpleNamespace

import numpy as np
import pytest

from prime_rl.orchestrator.trajectories import _branch_mm


def branch(parts: list[list[str] | str], token_types: list[int] | None):
    """A branch whose nodes carry ``parts`` (a list of part types, or a plain string message) and ``token_types``."""
    nodes = []
    for content in parts:
        if isinstance(content, str):
            message = SimpleNamespace(content=content)
        else:
            message = SimpleNamespace(
                content=[
                    SimpleNamespace(type=kind, image_url=SimpleNamespace(url=f"data:image/png;base64,{i}"))
                    for i, kind in enumerate(content)
                ]
            )
        nodes.append(SimpleNamespace(message=message))
    return SimpleNamespace(nodes=nodes, mm_token_type_ids=None if token_types is None else np.array(token_types))


def test_text_only_branch_has_no_refs():
    assert _branch_mm(branch(["hello"], None)) == (None, None)
    assert _branch_mm(branch(["hello"], [0, 0, 0])) == (None, None)


def test_images_pair_with_runs_in_order():
    token_types, refs = _branch_mm(branch([["text", "image_url"], ["image_url"]], [0, 1, 1, 0, 0, 1, 1, 1, 0]))
    assert token_types is not None
    assert [(ref.offset, ref.length) for ref in refs.images] == [(1, 2), (5, 3)]


def test_placeholder_runs_without_image_parts_fail():
    # An image the renderer expanded but whose part is not `image_url` would otherwise train as text.
    with pytest.raises(ValueError, match="images=0, runs=1"):
        _branch_mm(branch([["input_image"]], [0, 1, 1, 0]))


def test_image_parts_without_token_types_fail():
    with pytest.raises(ValueError, match="no expanded multimodal prompt tokens"):
        _branch_mm(branch([["image_url"]], None))


def test_count_mismatch_fails():
    with pytest.raises(ValueError, match="images=2, runs=1"):
        _branch_mm(branch([["image_url", "image_url"]], [0, 1, 1, 0]))
