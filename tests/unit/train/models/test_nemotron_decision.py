"""NemotronForDecision: a ministral3 config.json with ``is_causal: false`` builds it, step directories copy the files
vLLM reads the prompt from, and on GPUs it matches transformers' Ministral 3 attending in both directions within each
read. On the tiny checkpoint of nemotron_decision_release.py."""

from copy import deepcopy

import pytest
import torch
from transformers.models.ministral3.modeling_ministral3 import Ministral3ForCausalLM

from prime_rl.configs.trainer import ModelConfig
from prime_rl.trainer.ckpt import setup_model_files
from prime_rl.trainer.model import get_model
from prime_rl.trainer.models.layers.lm_head import inject_prime_lm_head
from prime_rl.trainer.models.nemotron_decision import NemotronForDecision
from prime_rl.utils.utils import default_dtype
from tests.unit.train.models.nemotron_decision_release import tiny_config, tokenizer, write_release


def test_the_checkpoint_builds_the_class_and_a_causal_ministral3_is_refused(tmp_path):
    write_release(tmp_path / "release")
    model = get_model(ModelConfig(name=str(tmp_path / "release"), attn="flash_attention_2"))
    assert type(model) is NemotronForDecision
    assert all(not layer.self_attn.is_causal for layer in model.model.layers)

    write_release(tmp_path / "causal", is_causal=True)
    with pytest.raises(ValueError, match="implements ministral3 only as NemotronForDecision"):
        get_model(ModelConfig(name=str(tmp_path / "causal"), attn="flash_attention_2"))


def test_a_step_directory_holds_the_files_vllm_reads_the_prompt_from(tmp_path):
    write_release(tmp_path / "release")
    files = setup_model_files(ModelConfig(name=str(tmp_path / "release")), tokenizer(), None)
    files.save(tmp_path / "step_1")
    for name in ("decision.json", "decision_template.jinja"):
        assert (tmp_path / "step_1" / name).read_text() == (tmp_path / "release" / name).read_text()


def models(config) -> tuple[Ministral3ForCausalLM, NemotronForDecision]:
    """transformers' Ministral 3 and NemotronForDecision with the same random weights, in BF16 on the GPU."""
    with torch.device("cuda"), default_dtype(torch.bfloat16):
        reference = Ministral3ForCausalLM._from_config(deepcopy(config), attn_implementation="eager")
        model = NemotronForDecision.from_config(config, attn_implementation="flash_attention_2")
    model.load_state_dict(reference.state_dict())
    inject_prime_lm_head(model, chunk_size=None)
    return reference, model


@pytest.mark.gpu
def test_each_read_attends_to_itself_in_both_directions_as_transformers_ministral3():
    torch.manual_seed(0)
    reference, model = models(tiny_config())
    # Two reads in one packed row; each passes the RoPE's original length (8), where the query scale starts
    lengths = [13, 10]
    input_ids = torch.randint(0, model.config.vocab_size, (1, sum(lengths)), device="cuda")
    position_ids = torch.cat([torch.arange(length) for length in lengths]).unsqueeze(0).cuda()
    seq_lens = torch.tensor(lengths, device="cuda")

    logits = model(input_ids, position_ids, seq_lens=seq_lens)["logits"]

    expected = []
    for segment, positions in zip(input_ids.split(lengths, dim=1), position_ids.split(lengths, dim=1)):
        # A 4D mask of zeros: every token attends to every token of its read
        mask = torch.zeros(1, 1, segment.shape[1], segment.shape[1], device="cuda", dtype=torch.bfloat16)
        expected.append(reference(segment, attention_mask=mask, position_ids=positions).logits)
    torch.testing.assert_close(logits, torch.cat(expected, dim=1).float(), atol=2e-2, rtol=2e-2)

    # The first token of a read sees its last token, and nothing of the other read
    changed = input_ids.clone()
    changed[0, lengths[0] - 1] = (changed[0, lengths[0] - 1] + 1) % model.config.vocab_size
    changed[0, -1] = (changed[0, -1] + 1) % model.config.vocab_size
    changed_logits = model(changed, position_ids, seq_lens=seq_lens)["logits"]
    assert not torch.equal(changed_logits[0, 0], logits[0, 0])
    changed[0, lengths[0] - 1] = input_ids[0, lengths[0] - 1]
    torch.testing.assert_close(
        model(changed, position_ids, seq_lens=seq_lens)["logits"][0, : lengths[0]], logits[0, : lengths[0]]
    )
