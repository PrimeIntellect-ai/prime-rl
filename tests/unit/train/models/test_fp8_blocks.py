import pytest
import torch

from prime_rl.trainer.models.kernels.fp8_blocks import Fp8Blocks, cast_weight

pytestmark = [pytest.mark.gpu]


def bits(blocks: Fp8Blocks) -> list[torch.Tensor]:
    return [blocks.data.view(torch.uint8), blocks.scale, blocks.data_t.view(torch.uint8), blocks.scale_t]


def expert_master(seed: int) -> torch.Tensor:
    generator = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(8, 256, 512, generator=generator, device="cuda") * 0.02


@pytest.mark.parametrize("interleave", [False, True])
def test_the_cast_of_an_fp32_master_is_the_cast_of_its_bf16_rounding(interleave):
    master = expert_master(seed=0)
    assert not torch.equal(master, master.bfloat16().float())

    from_fp32 = cast_weight(master, interleave=interleave)
    from_bf16 = cast_weight(master.bfloat16(), interleave=interleave)

    for got, expected in zip(bits(from_fp32), bits(from_bf16)):
        assert torch.equal(got, expected)


@pytest.mark.parametrize("interleave", [False, True])
def test_a_tiny_update_of_a_bf16_exact_master_flips_no_fp8_code(interleave):
    master = expert_master(seed=1).bfloat16().float()
    generator = torch.Generator(device="cuda").manual_seed(2)
    direction = torch.randint(0, 2, master.shape, generator=generator, device="cuda").float() * 2 - 1
    updated = master + 1e-9 * direction
    assert (updated != master).float().mean() > 0.5

    for got, expected in zip(
        bits(cast_weight(updated, interleave=interleave)), bits(cast_weight(master, interleave=interleave))
    ):
        assert torch.equal(got, expected)
