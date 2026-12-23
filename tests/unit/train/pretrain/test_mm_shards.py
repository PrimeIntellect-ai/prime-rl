import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from prime_rl.configs.components.trainer.data import PretrainDataConfig
from prime_rl.trainer.models.moonvit import MoonViTConfig, exif_transpose, plan_resize, process_image
from prime_rl.trainer.pretrain.data import setup_token_dataset
from prime_rl.trainer.pretrain.mm_shards import IMAGE, MMFormat, MMShardWriter, Rejected

EOS, START, IMG, END = 151643, 151652, 151655, 151653
VISION = MoonViTConfig(max_patches=64)
FORMAT = MMFormat(14, 2, IMG, START, END, max_image_tokens=16, tokenizer="test", renderer="test")


def encoded(image: Image.Image, kind: str, **save) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, kind, **save)
    return buffer.getvalue()


def make_images():
    """RGB, RGBA and palette PNGs and an EXIF-rotated JPEG, each larger than the cap."""
    rng = np.random.default_rng(0)
    rgb = Image.fromarray(rng.integers(0, 256, (200, 300, 3), dtype=np.uint8))
    rgba = Image.fromarray(rng.integers(0, 256, (120, 90, 4), dtype=np.uint8))
    exif = Image.Exif()
    exif[0x0112] = 6
    return [
        encoded(rgb, "PNG"),
        encoded(rgba, "PNG"),
        encoded(rgb.convert("P", palette=Image.Palette.ADAPTIVE), "PNG"),
        encoded(rgb.resize((150, 100)), "JPEG", exif=exif),
    ]


def document(images: list[bytes], first: int) -> tuple[list[int], list[int], list]:
    """Text, the images in their delimiters, then three targets and EOS."""
    tokens, flags, placed = [first, first + 1], [0, 0], []
    for data in images:
        image = exif_transpose(Image.open(io.BytesIO(data)))
        plan = plan_resize(image.width, image.height, VISION)
        placed.append((len(tokens) + 1, data, plan.width, plan.height))
        tokens += [START, *[IMG] * plan.num_tokens, END]
        flags += [0] * (plan.num_tokens + 2)
    return [*tokens, first + 2, first + 3, first + 4, EOS], [*flags, 1, 1, 1, 1], placed


def write_shard(path: Path, documents: list[list[int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.array([token for document in documents for token in document], dtype="<u4").tofile(path)
    np.cumsum([len(document) for document in documents], dtype="<u8").tofile(f"{path}.index")
    Path(f"{path}.metadata").write_text("test|4\n0\n")


def test_multimodal_documents_round_trip(tmp_path):
    """Multimodal documents written next to text come back whole in the rows: their images as process_image gives
    them, mm_token_type_ids at exactly their image tokens (not at image ids in text), their loss mask from their flags,
    and nothing predicted across their edges. A shifted sidecar raises; the writer rejects malformed documents."""
    images = make_images()
    writer = MMShardWriter(tmp_path / "mm", "test|4", FORMAT, max_tokens=64)
    documents = [document(images[k : k + 2], 1000 + 10 * k) for k in range(3)] + [document(images[3:], 2000)]
    for tokens, flags, placed in documents * 3:
        writer.add(np.array(tokens), np.array(flags), placed)
    writer.close()
    FORMAT.write(tmp_path / "mm")
    text = [[*range(n, n + length), EOS] for n, length in zip(range(0, 3000, 100), [7, 20, 3, 15, 9] * 6)]
    text[0][2:4] = [IMG, START]
    write_shard(tmp_path / "text" / "00.ds", text)
    config = PretrainDataConfig(
        source=[{"name": "text", "path": tmp_path / "text"}, {"name": "mm", "path": tmp_path / "mm"}],
        seq_len=64,
        batch_size=4,
    )
    dataset = setup_token_dataset(config, dp_rank=0, dp_size=1)
    expected = {
        first: [process_image(Image.open(io.BytesIO(d)), VISION) for _, d, _, _ in placed]
        for (first, *_), _, placed in documents
    }
    flags_of = {tokens[0]: flags for tokens, flags, _ in documents}
    cursor, seen = dataset.sampler.start(), 0
    for _ in range(6):
        step, cursor = dataset.sampler.plan(cursor)
        for row in range(4):
            segments = step.row_segments(row)
            sample = dataset.sample(segments)
            ids, mask = sample["input_ids"], sample["loss_mask"]
            in_mm = np.repeat(segments[:, 0] == 1, segments[:, 3] - segments[:, 2])
            type_ids = sample["mm_token_type_ids"]
            if type_ids is None:
                assert not in_mm.any()
                continue
            assert np.array_equal(type_ids == 1, in_mm & (ids == IMG))
            pixels, grids = [], []
            start, ended = 0, False
            for source, _, begin, end, _, doc_end in segments.tolist():
                length = end - begin
                if source == 1:
                    first = int(ids[start])
                    scored = np.append(np.array(flags_of[first][1:]) > 0, False)
                    assert np.array_equal(mask[start : start + length], scored)
                    # A text document that ended before predicts nothing.
                    assert not (ended and mask[start - 1])
                    pixels += [p for p, _ in expected[first]]
                    grids += [g for _, g in expected[first]]
                    seen += 1
                start, ended = start + length, end == doc_end
            assert np.array_equal(sample["mm_kwargs"]["pixel_values"].numpy(), np.concatenate(pixels))
            assert sample["mm_kwargs"]["image_grid_thw"].tolist() == [list(g) for g in grids]
    assert seen > 4
    # A sidecar that points an image at other tokens.
    records = np.fromfile(tmp_path / "mm" / "part-00000.ds.images", dtype=IMAGE)
    records["token"][0] += 1
    records.tofile(tmp_path / "mm" / "part-00000.ds.images")
    with pytest.raises(ValueError, match="part-00000.ds: the image at token"):
        segments = np.array([[1, dataset.sampler.first_files[1], 0, len(documents[0][0]), 0, len(documents[0][0])]])
        dataset.sample(segments)
    tokens, flags, placed = documents[0]
    for bad, reason in (
        ((tokens, [*flags[:3], 1, *flags[4:]], placed), "mismatch"),
        ((tokens, flags, [(placed[0][0], placed[0][1], 28, 28), placed[1]]), "mismatch"),
        ((tokens + [5] * 64, flags + [0] * 64, placed), "too_long"),
        ((tokens, [0] * len(flags), placed), "no_target"),
    ):
        with pytest.raises(Rejected, match=reason):
            writer.add(np.array(bad[0]), np.array(bad[1]), bad[2])
