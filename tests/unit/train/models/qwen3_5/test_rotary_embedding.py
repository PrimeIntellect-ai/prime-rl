import pytest
import torch

from prime_rl.trainer.models.qwen3_5 import Qwen3_5MoeTextConfig, Qwen3_5TextConfig
from prime_rl.trainer.models.qwen3_5.rotary_embedding import Qwen3_5RotaryEmbedding


@pytest.mark.parametrize("config_cls", [Qwen3_5TextConfig, Qwen3_5MoeTextConfig])
def test_legacy_linear_rope_scaling(config_cls):
    base = Qwen3_5RotaryEmbedding(config_cls())
    scaled = Qwen3_5RotaryEmbedding(config_cls(rope_scaling={"type": "linear", "factor": 2.0}))

    torch.testing.assert_close(scaled.inv_freq, base.inv_freq / 2)
