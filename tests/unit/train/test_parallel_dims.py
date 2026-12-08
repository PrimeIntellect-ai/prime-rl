import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor.parallel import parallelize_module
from torch.testing._internal.distributed.fake_pg import FakeStore

import prime_rl.trainer.parallel_dims as parallel_dims_module
from prime_rl.trainer.distributed.expert_parallel import ExpertWeightParallel
from prime_rl.trainer.parallel_dims import ParallelDims, auto_ep

WORLD_SIZE, NUM_ROWS = 16, 32


def test_auto_ep_divides_island_and_experts():
    assert auto_ep(fsdp_island_size=6, num_experts=128, cp=1) == 2
    assert auto_ep(fsdp_island_size=16, num_experts=128, cp=1) == 8
    assert auto_ep(fsdp_island_size=8, num_experts=128, cp=4) == 8
    assert auto_ep(fsdp_island_size=6, num_experts=128, cp=3) == 1


@pytest.mark.parametrize(
    ("dp_replicate", "cp", "ep", "shared", "separate", "communicators_on_main"),
    [
        (1, 1, 8, {"ep": "dp_shard_in_ep"}, (), 5),
        (1, 8, 8, {"ep": "cp", "dp": "dp_shard_mod_ep"}, (), 6),
        (1, 2, 8, {}, ("ep",), 7),
        (2, 1, 8, {"ep": "dp_shard_in_ep"}, (), 9),
        (2, 1, 1, {"dp_shard_cp": "dp_shard"}, (), 7),
        (1, 2, 1, {"dp": "dp_shard"}, (), 5),
    ],
)
def test_one_dimension_submeshes_reuse_the_dimension_group(
    dp_replicate, cp, ep, shared, separate, communicators_on_main, monkeypatch
):
    monkeypatch.setattr(parallel_dims_module, "device_type", "cpu")
    dist.init_process_group("fake", store=FakeStore(), rank=5, world_size=WORLD_SIZE)
    try:
        dims = ParallelDims(dp_replicate=dp_replicate, dp_shard=-1, cp=cp, pp=1, ep=ep, world_size=WORLD_SIZE)
        world_mesh = dims.world_mesh
        dim_groups = [world_mesh.get_group(name) for name in world_mesh.mesh_dim_names]
        for submesh, dim in shared.items():
            assert dims.get_mesh(submesh).get_group() is world_mesh.get_group(dim)
        for submesh in separate:
            assert all(dims.get_mesh(submesh).get_group() is not group for group in dim_groups)
        assert len(dist.distributed_c10d._world.pg_map) == communicators_on_main - len(shared)

        if ep > 1:
            shard_mesh, fsdp_dims = dims.get_mesh("ep"), ("dp_shard_mod_ep",)
        else:
            shard_mesh, fsdp_dims = dims.get_mesh("head"), ("dp_shard_mod_head",)
        if dp_replicate > 1:
            fsdp_dims = ("dp_replicate", *fsdp_dims)
        module = nn.Module()
        module.weight = nn.Parameter(torch.empty(NUM_ROWS, 4))
        parallelize_module(module, shard_mesh, ExpertWeightParallel())
        fully_shard(module, mesh=world_mesh[fsdp_dims])
        assert module.weight.device_mesh.mesh_dim_names == (*fsdp_dims, *shard_mesh.mesh_dim_names)
        assert module.weight.device_mesh.mesh.numel() == WORLD_SIZE
        module.unshard()
        assert module.weight.to_local().shape == (NUM_ROWS // shard_mesh.size(), 4)
    finally:
        dist.destroy_process_group()
