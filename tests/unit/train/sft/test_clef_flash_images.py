"""A Clef record's images, loaded and rendered as vLLM loads and renders a request's."""

import json

import numpy as np
import pytest
import torch
from datasets import Dataset
from PIL import Image

from prime_rl.configs.trainer import ModelConfig
from prime_rl.trainer.data import CatDataset, cat_collate
from prime_rl.trainer.sft.clef_flash import images as clef_images
from prime_rl.trainer.sft.clef_flash.data import ClefFlashSource
from prime_rl.trainer.sft.clef_flash.images import has_stray_image_token, load_image, render_images
from prime_rl.trainer.sft.clef_flash.prompt import (
    IMAGE_PLACEHOLDER,
    ClefFlashPrompt,
    DecisionLimits,
    StructuredDecisionError,
    parse_questions,
)
from prime_rl.trainer.vlm import setup_processor
from tests.unit.train.models.qwen3_5.clef_flash_release import tiny_config, tokenizer, write_processor
from tests.unit.train.sft.image_urls import EPS, TALL, WIDE, data_url, images_of_every_kind

QUESTIONS = {"q": {"type": "choice", "instructions": "What is it?", "criteria": {"cat": None, "dog": None}}}
IMAGES = [data_url(WIDE), data_url(TALL)]
# An image has a token per merged 2x2 block of 16x16 patches
TOKENS = [3 * 2, 2 * 4]
IMAGE_TOKEN = tiny_config().image_token_id


@pytest.fixture(scope="module")
def processor(tmp_path_factory):
    directory = tmp_path_factory.mktemp("release")
    tiny_config().save_pretrained(directory)
    write_processor(directory)
    processor = setup_processor(ModelConfig(name=str(directory)))
    assert processor is not None
    return processor


@pytest.fixture
def prompt() -> ClefFlashPrompt:
    return ClefFlashPrompt(tokenizer())


def encode(prompt: ClefFlashPrompt, prefix: list[int], state: str = "A photo.") -> list[int]:
    return prompt.encode(parse_questions(QUESTIONS, DecisionLimits(64, 26)), state, prefix)[0]


def test_renders_the_images_as_the_processor_does(prompt, processor):
    """The processor on the placeholders and a newline, after the system prompt."""
    prefix, mm_kwargs, mm_token_type_ids = render_images(prompt, IMAGES, processor, IMAGE_TOKEN)
    reference = processor(text=[IMAGE_PLACEHOLDER * 2 + "\n"], images=[WIDE, TALL], return_tensors="pt")

    media = reference["input_ids"][0].tolist()
    assert prefix == prompt.prefix + media
    assert mm_token_type_ids == [0] * len(prompt.prefix) + reference["mm_token_type_ids"][0].tolist()
    assert mm_token_type_ids == [int(token == IMAGE_TOKEN) for token in prefix]
    assert mm_kwargs.keys() == {"pixel_values", "image_grid_thw"}
    for key, value in mm_kwargs.items():
        assert torch.equal(value, reference[key]), key
    assert mm_kwargs["image_grid_thw"].tolist() == [[1, 4, 6], [1, 8, 4]]

    # Each image's placeholder holds its own tokens
    runs = "".join("i" if token == IMAGE_TOKEN else " " for token in prefix).split()
    assert [len(run) for run in runs] == TOKENS
    assert has_stray_image_token(encode(prompt, prefix), IMAGE_TOKEN, sum(TOKENS)) is False


def test_the_placeholder_is_vllms():
    strategies = pytest.importorskip("vllm.entrypoints.openai.decisions.strategies")
    assert IMAGE_PLACEHOLDER == strategies.ClefFlashStrategy.PLACEHOLDERS["image"]


def test_images_count_toward_the_prompt_bound(prompt, processor):
    prefix = render_images(prompt, IMAGES, processor, IMAGE_TOKEN)[0]
    full = encode(prompt, prefix)
    prompt.max_length = len(full) - 3
    cut = encode(prompt, prefix)
    assert len(cut) == len(full) - 3
    assert cut[: len(prefix)] == prefix  # the images are whole, the state is cut
    assert "\nA pho\n\nSCHEMA FIELDS:" in prompt.tokenizer.decode(cut)

    prompt.max_length = len(encode(prompt, prefix, state="")) - 1
    with pytest.raises(StructuredDecisionError):
        encode(prompt, prefix, state="")
    encode(prompt, prompt.prefix, state="")  # the same questions fit without the images


@pytest.mark.parametrize("kind", images_of_every_kind())
def test_loads_an_image_as_vllm_loads_it(kind):
    media = pytest.importorskip("vllm.multimodal.media.image")
    url = images_of_every_kind()[kind]
    reference = media.ImageMediaIO().load_base64("image/png", url.partition(",")[2]).media
    image = load_image(url)
    assert image.mode == reference.mode == "RGB" and image.size == reference.size
    assert image.tobytes() == reference.tobytes()


def test_transparency_is_white_and_orientation_is_applied():
    assert load_image(data_url(Image.new("RGBA", (2, 2), (255, 0, 0, 0)))).getpixel((0, 0)) == (255, 255, 255)
    assert load_image(images_of_every_kind()["rgba"]).mode == "RGB"
    assert load_image(images_of_every_kind()["rotated jpeg"]).size == (64, 96)


@pytest.mark.parametrize(
    "url, error",
    [
        ("data:image/png;base64,AAAA", "Failed to load image: cannot identify image file"),
        ("data:image/png;base64,!", "Only base64 data is allowed"),
        (EPS, "Failed to load image: cannot identify image file"),  # not allowed, so Ghostscript is not looked for
    ],
)
def test_an_image_that_does_not_load_is_refused(prompt, processor, url, error):
    with pytest.raises(ValueError, match=error):
        load_image(url)
    with pytest.raises(StructuredDecisionError, match=f"media: {error}"):
        render_images(prompt, [IMAGES[0], url], processor, IMAGE_TOKEN)


def test_an_image_the_processor_refuses_is_refused(prompt, processor, monkeypatch):
    # Its aspect ratio is over the processor's bound
    with pytest.raises(StructuredDecisionError, match="media: "):
        render_images(prompt, [data_url(Image.new("RGB", (4096, 16)))], processor, IMAGE_TOKEN)
    monkeypatch.setattr(clef_images, "MAX_IMAGE_PIXELS", 96 * 64 - 1)
    with pytest.raises(StructuredDecisionError, match=r"media: Image dimensions 96x64 \(6144 pixels\) exceed"):
        render_images(prompt, IMAGES[:1], processor, IMAGE_TOKEN)


@pytest.mark.parametrize("images", [None, IMAGES])
def test_a_stray_image_token_is_found(prompt, processor, images):
    prefix, _, mm_token_type_ids = (
        render_images(prompt, images, processor, IMAGE_TOKEN) if images else (prompt.prefix, None, [])
    )
    expected = sum(mm_token_type_ids)
    assert not has_stray_image_token(encode(prompt, prefix), IMAGE_TOKEN, expected)
    assert has_stray_image_token(encode(prompt, prefix, "A <|image_pad|>."), IMAGE_TOKEN, expected)
    # An image token cut with the state is not in the prompt
    full = encode(prompt, prefix, "A photo.<|image_pad|>")
    prompt.max_length = len(full) - 1
    assert encode(prompt, prefix, "A photo.<|image_pad|>") == encode(prompt, prefix)
    assert not has_stray_image_token(encode(prompt, prefix, "A photo.<|image_pad|>"), IMAGE_TOKEN, expected)


def test_text_and_image_records_pack_together(prompt, processor):
    samples = []
    for images in (None, IMAGES[:1], IMAGES):
        prefix, mm_kwargs, types = (
            render_images(prompt, images, processor, IMAGE_TOKEN) if images else (prompt.prefix, None, None)
        )
        ids = encode(prompt, prefix)
        samples.append(
            {
                "input_ids": np.array(ids),
                "position_ids": np.arange(len(ids)),
                "loss_mask": np.zeros(len(ids), dtype=bool),
                "target_ids": np.zeros(len(ids), dtype=np.int64),
                "seq_lens": [len(ids)],
                "mm_kwargs": mm_kwargs,
                "mm_token_type_ids": None if types is None else np.array(types + [0] * (len(ids) - len(types))),
            }
        )
    length = sum(len(sample["input_ids"]) for sample in samples)
    (packed,) = CatDataset(samples, seq_len=length + 5, pad_to_multiple_of=length + 5)
    batch = cat_collate([packed])
    assert batch["mm_kwargs"]["image_grid_thw"].tolist() == [[1, 4, 6], [1, 4, 6], [1, 8, 4]]
    for key, value in batch["mm_kwargs"].items():
        assert torch.equal(value, torch.cat([sample["mm_kwargs"][key] for sample in samples[1:]]))
    is_image = batch["input_ids"] == IMAGE_TOKEN
    assert is_image.sum() == TOKENS[0] + sum(TOKENS)
    assert torch.equal(batch["mm_token_type_ids"], is_image.long())


def test_a_tokenizer_with_another_image_token_is_refused(prompt, processor):
    rows = Dataset.from_list([{"state": json.dumps("A photo."), "questions": json.dumps(QUESTIONS)}])
    ClefFlashSource(rows, prompt, processor=processor, image_token_id=IMAGE_TOKEN)
    with pytest.raises(ValueError, match="is not the model's image token"):
        ClefFlashSource(rows, prompt, processor=processor, image_token_id=IMAGE_TOKEN + 1)
