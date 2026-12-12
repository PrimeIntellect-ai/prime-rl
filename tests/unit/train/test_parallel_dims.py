from prime_rl.trainer.model import even_expert_shard_dim
from prime_rl.trainer.parallel_dims import auto_ep


def test_auto_ep_divides_island_and_experts():
    assert auto_ep(fsdp_island_size=6, num_experts=128, cp=1) == 2
    assert auto_ep(fsdp_island_size=16, num_experts=128, cp=1) == 8
    assert auto_ep(fsdp_island_size=8, num_experts=128, cp=4) == 8
    assert auto_ep(fsdp_island_size=6, num_experts=128, cp=3) == 1


def test_even_expert_shard_dim_keeps_even_experts_and_packing_dims():
    # GLM-5.3 on 6 nodes: 32 local experts over 6 ranks shard on the last dim that divides
    assert even_expert_shard_dim((32, 4096, 6144), shard_size=6, packing_dim=1) == 2
    assert even_expert_shard_dim((32, 6144, 2048), shard_size=6, packing_dim=None) == 1
    # Experts that divide keep FSDP's dim 0
    assert even_expert_shard_dim((32, 4096, 6144), shard_size=4, packing_dim=1) is None
    # Qwen3-30B-A3B, ep 2 on 6 GPUs: gate_up (64, 2I=1536, H=2048) packs on dim 1, which must stay unsharded
    assert even_expert_shard_dim((64, 1536, 2048), shard_size=3, packing_dim=1) is None
    assert even_expert_shard_dim((64, 2048, 768), shard_size=3, packing_dim=None) == 2
