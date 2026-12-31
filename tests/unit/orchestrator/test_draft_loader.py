import asyncio
import json
from pathlib import Path

from transformers import Qwen3Config

from prime_rl.orchestrator.draft import DraftLoader
from prime_rl.trainer.draft.dflash import DFlashDraftModel, export_dflash_draft


class FakeAdminPlane:
    def __init__(self, broken: set[Path], split: set[Path]):
        self.broken, self.split = broken, split
        self.loaded: list[Path] = []

    async def update_draft_weights(self, weight_dir: Path) -> None:
        self.loaded.append(weight_dir)
        if weight_dir in self.broken:
            raise RuntimeError("load failed")

    async def draft_digests(self) -> list[str]:
        return ["a", "b"] if self.loaded[-1] in self.split else ["a", "a"]


def test_failed_draft_loads_restore_the_last_good_draft():
    v1, v2, v3, v4 = (Path(f"/drafts/v{i}") for i in range(1, 5))
    admin = FakeAdminPlane(broken={v2}, split={v3})
    loader = DraftLoader(admin, served=v1, draft=v1)
    asyncio.run(loader.sync())
    assert admin.loaded == []

    for rejected in (v2, v3):
        loader.draft = rejected
        asyncio.run(loader.sync())
        assert admin.loaded[-2:] == [rejected, v1]
        assert (loader.served, loader.draft, loader.take_rejected()) == (v1, v1, rejected)
    assert loader.take_rejected() is None

    loader.draft = v4
    asyncio.run(loader.sync())
    assert (loader.served, loader.good) == (v4, v4)
    assert (loader.loads, loader.failures) == (3, 2)


def publish(tmp_path: Path, name: str, intermediate_size: int = 64) -> Path:
    """Publish a drafter the way the trainer does."""
    config = Qwen3Config(
        vocab_size=48,
        hidden_size=32,
        intermediate_size=intermediate_size,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        layer_types=["full_attention"],
        num_target_layers=4,
        dflash_config={"block_size": 4, "mask_token_id": 47, "target_layer_ids": [0, 2]},
    )
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config.to_dict()))
    export_dflash_draft(DFlashDraftModel(config), tmp_path / name, config_path)
    return tmp_path / name


def test_follow_mode_serves_the_newest_good_trainer_draft(tmp_path):
    served, drafts = publish(tmp_path, "served"), tmp_path / "draft"
    admin = FakeAdminPlane(broken={drafts / "step_6"}, split=set())
    loader = DraftLoader(admin, served=served, draft=served, follow=drafts)

    step_2 = publish(tmp_path, "draft/step_2")
    (drafts / "step_3").mkdir()  # no `.finished`: not published
    asyncio.run(loader.sync())
    assert loader.served == step_2

    publish(tmp_path, "draft/step_4", intermediate_size=96)  # fails the swap check, so it never reaches the engines
    asyncio.run(loader.sync())
    assert admin.loaded == [step_2]

    step_6 = publish(tmp_path, "draft/step_6")  # fails to load, once
    for _ in range(2):
        asyncio.run(loader.sync())
    assert admin.loaded == [step_2, step_6, step_2] and loader.served == step_2
