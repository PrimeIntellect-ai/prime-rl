import pytest
import torch

from prime_rl.configs.components.trainer.data import FakeDataLoaderConfig
from prime_rl.trainer.rl.data import FakeDataLoader, validate_score_centering_data


@pytest.mark.parametrize("generate_samples", [False, True])
def test_fake_dataloader_score_centering_support_passes_validation(generate_samples: bool, monkeypatch):
    monkeypatch.setattr("prime_rl.trainer.rl.data.get_world", lambda: type("W", (), {"world_size": 1, "rank": 0})())
    vocab_size = 256
    topk = 16
    loader = FakeDataLoader(
        FakeDataLoaderConfig(batch_size=1, generate_samples=generate_samples, doc_len=32 if generate_samples else None),
        seq_len=32,
        dp_world_size=1,
        score_centering_topk=topk,
        vocab_size=vocab_size,
    )
    batches = loader.get_batch()
    assert len(batches) == 1
    mb = batches[0]
    assert mb["support_ids"] is not None
    assert mb["support_logprobs"] is not None
    assert mb["support_offsets"] is not None
    assert mb["support_replayed"] is not None
    assert mb["support_offsets"].shape == (33,)
    assert mb["support_ids"].shape == (32 * topk,)
    assert mb["support_replayed"].dtype == torch.bool
    assert not mb["support_replayed"].any()
    assert mb["sparse_head_backward"] is False
    validate_score_centering_data(mb, vocab_size=vocab_size)
