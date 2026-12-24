from types import SimpleNamespace

import pytest
import torch

from prime_rl.trainer.models.qwen3_5.vision import materialize_qwen_vl_images
from prime_rl.transports.batch import MMImageRef, MMRefs

_IMAGE_URL = (
    "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)


def _refs(length: int) -> MMRefs:
    return MMRefs(images=[MMImageRef(url=_IMAGE_URL, offset=1, length=length)])


def test_qwen_images_materialize_and_validate_expansion():
    class ImageProcessor:
        merge_size = 1

        def __call__(self, *, images, return_tensors):
            assert len(images) == 1 and images[0].mode == "RGB" and return_tensors == "pt"
            return {
                "pixel_values": torch.ones(2, 3),
                "image_grid_thw": torch.tensor([[1, 1, 2]]),
            }

    processor = SimpleNamespace(image_processor=ImageProcessor())
    assert set(materialize_qwen_vl_images(_refs(2), processor)) == {"pixel_values", "image_grid_thw"}
    with pytest.raises(ValueError, match="placeholder lengths differ"):
        materialize_qwen_vl_images(_refs(1), processor)


def test_shuffle_images_swaps_only_same_size_images():
    from prime_rl.trainer.vlm import shuffle_images

    grids = torch.tensor([[1, 2, 2], [1, 1, 2], [1, 2, 2], [1, 2, 2]])
    blocks = [torch.full((int(grid.prod()), 3), index) for index, grid in enumerate(grids)]
    shuffled, moved = shuffle_images({"pixel_values": torch.cat(blocks), "image_grid_thw": grids}, seed=0)
    assert moved == 3
    lengths = grids.prod(-1).tolist()
    out = torch.split(shuffled["pixel_values"], lengths)
    assert out[1].unique().tolist() == [1]  # no partner of its size: unchanged
    sources = [block[0, 0].item() for block in out]
    assert sorted(sources[i] for i in (0, 2, 3)) == [0, 2, 3]
    assert all(sources[i] != i for i in (0, 2, 3))
    assert shuffled["image_grid_thw"] is grids
