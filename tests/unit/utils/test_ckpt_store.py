from pathlib import Path

import pytest
from obstore.store import LocalStore
from pydantic import ValidationError

import prime_rl.utils.ckpt_store as ckpt_store
from prime_rl.configs.blocks.model import BaseModelConfig
from prime_rl.utils.ckpt_store import fetch_remote_model_files, is_model_file, remote_model_files_dir

STEP_URL = "s3://bucket/run/checkpoints/step_7"
MODEL_FILES = [
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
    "vocab.json",
    "merges.txt",
    "modeling_custom.py",
]
CHECKPOINT_FILES = [
    "model.safetensors",
    "model.safetensors.index.json",
    "pytorch_model.bin",
    ".metadata",
    "trainer/.metadata",
    "trainer/__0_0.distcp",
    "trainer/mapping.json",
    "orchestrator/progress.pt",
    "weight/model.safetensors",
]


@pytest.fixture
def remote(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "remote"
    for name in MODEL_FILES + CHECKPOINT_FILES:
        path = root / "step_7" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name)
    stores = {"s3://bucket/run/checkpoints": LocalStore(root)}
    monkeypatch.setattr(ckpt_store, "from_url", lambda url: stores[url])
    return root


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("config.json", True),
        ("tokenizer.model", True),
        ("qwen.tiktoken", True),
        ("preprocessor_config.json", True),
        ("chat_template.jinja", True),
        ("model.safetensors", False),
        ("model.safetensors.index.json", False),
        ("__0_0.distcp", False),
        ("optimizer.pt", False),
        (".metadata", False),
    ],
)
def test_only_small_model_files_are_fetched(name: str, expected: bool):
    assert is_model_file(name) is expected


def test_fetches_model_files_of_a_remote_step_without_weights(
    remote: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    local_dir = fetch_remote_model_files(STEP_URL, cache_dir=tmp_path / "cache")

    assert local_dir == remote_model_files_dir(STEP_URL, tmp_path / "cache")
    assert local_dir.name == "step_7"
    assert sorted(path.name for path in local_dir.iterdir()) == sorted(MODEL_FILES)
    assert (local_dir / "config.json").read_text() == "config.json"
    assert not [p for p in local_dir.parent.iterdir() if p.name.endswith(".partial")]
    # Subsequent calls reuse the atomically published cache directory without re-fetching.
    monkeypatch.setattr(ckpt_store, "from_url", lambda url: pytest.fail("should reuse cached model files"))
    assert fetch_remote_model_files(STEP_URL, cache_dir=tmp_path / "cache") == local_dir
    assert sorted(path.name for path in local_dir.iterdir()) == sorted(MODEL_FILES)


def test_a_remote_step_without_config_json_is_rejected(remote: Path, tmp_path: Path):
    (remote / "step_7" / "config.json").unlink()

    with pytest.raises(FileNotFoundError, match="has no config.json"):
        fetch_remote_model_files(STEP_URL, cache_dir=tmp_path / "cache")

    dest_dir = remote_model_files_dir(STEP_URL, tmp_path / "cache")
    assert not dest_dir.exists()
    assert not list((tmp_path / "cache").rglob("*.partial"))


def test_fetches_named_chat_templates_without_other_nested_files(remote: Path, tmp_path: Path):
    files = {
        "tool_use.jinja": "root template",
        "additional_chat_templates/tool_use.jinja": "named template",
        "additional_chat_templates/model.safetensors": "not a template",
        "trainer/other.jinja": "not model files",
    }
    for name, contents in files.items():
        path = remote / "step_7" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(contents)

    local_dir = fetch_remote_model_files(STEP_URL, cache_dir=tmp_path / "cache")

    assert (local_dir / "tool_use.jinja").read_text() == "root template"
    assert (local_dir / "additional_chat_templates/tool_use.jinja").read_text() == "named template"
    assert not (local_dir / "additional_chat_templates/model.safetensors").exists()
    assert not (local_dir / "trainer").exists()


@pytest.mark.parametrize(
    "bad_name",
    [
        "http://bucket/run/step_7",
        "ftp://bucket/run/step_7",
        "s3://bucket/run/not_a_step",
        "s3://bucket/run/step_7?foo=bar",
    ],
)
def test_model_name_rejects_invalid_remote_urls(bad_name: str):
    with pytest.raises(ValidationError, match="model.name"):
        BaseModelConfig(name=bad_name)


def test_model_name_accepts_valid_remote_step_url():
    assert BaseModelConfig(name=STEP_URL).name == STEP_URL
