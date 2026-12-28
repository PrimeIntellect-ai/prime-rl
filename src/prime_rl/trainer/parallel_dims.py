# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
#
# Modifications copyright (c) 2025 Prime Intellect, Inc.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import time
from dataclasses import dataclass, field
from functools import cached_property

import torch.distributed as dist
from torch._utils import _get_available_device_type
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh

from prime_rl.configs.components.trainer.model import TrainerModelConfig
from prime_rl.utils.logger import format_time, get_logger

device_type = _get_available_device_type() or "cuda"

__all__ = ["ParallelDims"]


@dataclass
class ParallelDims:
    dp_replicate: int
    dp_shard: int
    cp: int
    pp: int
    ep: int
    world_size: int

    _world_mesh: DeviceMesh | None = None
    _submeshes: dict = field(default_factory=dict)

    def __post_init__(self):
        self._validate()

    def _validate(self):
        dp_replicate, dp_shard, cp, pp, ep = (
            self.dp_replicate,
            self.dp_shard,
            self.cp,
            self.pp,
            self.ep,
        )
        for d in (dp_replicate, cp, pp, ep):
            assert d >= 1, "Parallelism degree should be >= 1, except for dp_shard"

        assert dp_shard == -1 or dp_shard >= 1, " dp_shard must -1 or >=1."
        if dp_shard < 0:
            self.dp_shard = dp_shard = self.world_size // (dp_replicate * cp * pp)
        assert dp_shard >= 1

        assert dp_replicate * dp_shard * cp * pp == self.world_size, (
            f"Invalid parallel dims: dp_replicate({dp_replicate}) * dp_shard({dp_shard}) * "
            f"cp({cp}) * pp({pp}) != WORLD_SIZE({self.world_size})"
        )

        if ep > 1:
            # EP would borrow all cp and some dp_shard degree
            if ep % cp != 0 or (dp_shard * cp) % ep != 0:
                raise ValueError(
                    f"EP borrows all CP ranks and part of dp_shard: ep ({ep}) must be a multiple of cp ({cp}) "
                    f"and divide dp_shard * cp ({dp_shard * cp})"
                )

    def build_mesh(self) -> DeviceMesh:
        mesh = self._build_mesh_with_ep() if self.ep > 1 else self._build_mesh_without_ep()
        self._submeshes["head"] = self._submeshes["dp_shard_cp"]
        return mesh

    def _build_mesh_with_ep(self) -> DeviceMesh:
        # With ep, dp_shard and ep are derived submeshes:
        # dp_shard = dp_shard_mod_ep * dp_shard_in_ep
        # ep = dp_shard_in_ep * cp
        dp_shard_mod_ep = self.dp_shard * self.cp // self.ep
        dp_shard_in_ep = self.ep // self.cp

        dims = []
        names = []
        for d, name in zip(
            [
                self.pp,
                self.dp_replicate,
                dp_shard_mod_ep,
                dp_shard_in_ep,
                self.cp,
                1,
            ],
            ["pp", "dp_replicate", "dp_shard_mod_ep", "dp_shard_in_ep", "cp", "dp_shard_mod_head"],
        ):
            # dp_shard_mod_ep is needed even if it's 1, whose FSDP wrapping
            # helps the MoE layers do mixed precision training
            if d > 1 or name in ("dp_shard_mod_ep", "dp_shard_mod_head"):
                dims.append(d)
                names.append(name)

        self.logger.info(f"Building {len(dims)}-D device mesh with {names}, {dims}")
        t0 = time.perf_counter()
        mesh = init_device_mesh(device_type, dims, mesh_dim_names=names)
        self.logger.debug(f"Built device mesh in {format_time(time.perf_counter() - t0)}")

        # Create all the submesh here to ensure all required process groups are
        # initialized:
        # Mesh for data loading and per-step token counts
        dp_mesh_dim_names = []
        # Mesh for param sharding
        dp_shard_cp_mesh_dim_names = []
        # Mesh for loss all-reduce
        dp_cp_mesh_dim_names = []
        # Mesh for ep
        ep_mesh_dim_names = []

        if self.dp_replicate_enabled:
            dp_mesh_dim_names.append("dp_replicate")
            dp_cp_mesh_dim_names.append("dp_replicate")
        # dp_shard_mod_ep is always needed, even if it's 1
        dp_mesh_dim_names.append("dp_shard_mod_ep")
        dp_shard_cp_mesh_dim_names.append("dp_shard_mod_ep")
        dp_cp_mesh_dim_names.append("dp_shard_mod_ep")
        if "dp_shard_in_ep" in names:
            dp_mesh_dim_names.append("dp_shard_in_ep")
            dp_shard_cp_mesh_dim_names.append("dp_shard_in_ep")
            dp_cp_mesh_dim_names.append("dp_shard_in_ep")
            ep_mesh_dim_names.append("dp_shard_in_ep")
        if self.cp_enabled:
            dp_shard_cp_mesh_dim_names.append("cp")
            dp_cp_mesh_dim_names.append("cp")
            ep_mesh_dim_names.append("cp")

        self._submeshes["dp"] = _flatten_or_slice(mesh, dp_mesh_dim_names, "dp")
        self._submeshes["dp_shard_cp"] = mesh[tuple(dp_shard_cp_mesh_dim_names)]._flatten(mesh_dim_name="dp_shard_cp")
        self._submeshes["dp_cp"] = mesh[tuple(dp_cp_mesh_dim_names)]._flatten(mesh_dim_name="dp_cp")
        self._submeshes["ep"] = _flatten_or_slice(mesh, ep_mesh_dim_names, "ep")

        if self.dp_replicate_enabled:
            parent = mesh[tuple(["dp_replicate"] + dp_shard_cp_mesh_dim_names)]
            hsdp_tensor = parent.mesh.reshape(self.dp_replicate, -1)
            self._submeshes["hsdp"] = DeviceMesh(
                device_type, hsdp_tensor, mesh_dim_names=("dp_replicate", "dp_shard_cp")
            )
        else:
            self._submeshes["hsdp"] = self._submeshes["dp_shard_cp"]

        return mesh

    def _build_mesh_without_ep(self) -> DeviceMesh:
        dims = []
        names = []
        for d, name in zip(
            [self.pp, self.dp_replicate, self.dp_shard, self.cp, 1],
            ["pp", "dp_replicate", "dp_shard", "cp", "dp_shard_mod_head"],
        ):
            if d > 1 or name == "dp_shard" or (name == "dp_shard_mod_head" and self.dp_shard * self.cp > 1):
                dims.append(d)
                names.append(name)

        self.logger.info(f"Building {len(dims)}-D device mesh with {names}, {dims}")
        t0 = time.perf_counter()
        mesh = init_device_mesh(device_type, dims, mesh_dim_names=names)
        self.logger.debug(f"Built device mesh in {format_time(time.perf_counter() - t0)}")

        # Create all the submesh here to ensure all required process groups are
        # initialized:
        # Mesh for data loading and per-step token counts
        dp_mesh_dim_names = []
        # Mesh for param sharding
        dp_shard_cp_mesh_dim_names = []
        # Mesh for loss all-reduce
        dp_cp_mesh_dim_names = []

        if self.dp_replicate_enabled:
            dp_mesh_dim_names.append("dp_replicate")
            dp_cp_mesh_dim_names.append("dp_replicate")
        dp_mesh_dim_names.append("dp_shard")
        dp_shard_cp_mesh_dim_names.append("dp_shard")
        dp_cp_mesh_dim_names.append("dp_shard")
        if self.cp_enabled:
            dp_shard_cp_mesh_dim_names.append("cp")
            dp_cp_mesh_dim_names.append("cp")

        if dp_mesh_dim_names != []:
            self._submeshes["dp"] = _flatten_or_slice(mesh, dp_mesh_dim_names, "dp")
        if dp_shard_cp_mesh_dim_names != []:
            self._submeshes["dp_shard_cp"] = _flatten_or_slice(mesh, dp_shard_cp_mesh_dim_names, "dp_shard_cp")
        if dp_cp_mesh_dim_names != []:
            self._submeshes["dp_cp"] = mesh[tuple(dp_cp_mesh_dim_names)]._flatten(mesh_dim_name="dp_cp")

        if self.dp_replicate_enabled:
            parent = mesh[tuple(["dp_replicate"] + dp_shard_cp_mesh_dim_names)]
            hsdp_tensor = parent.mesh.reshape(self.dp_replicate, -1)
            self._submeshes["hsdp"] = DeviceMesh(
                device_type, hsdp_tensor, mesh_dim_names=("dp_replicate", "dp_shard_cp")
            )
        else:
            self._submeshes["hsdp"] = self._submeshes["dp_shard_cp"]

        return mesh

    @property
    def world_mesh(self) -> DeviceMesh:
        # doing late init so ParallelDims can still be used as a lightweight
        # dataclass without having to initialize the world mesh
        if self._world_mesh is None:
            self._world_mesh = self.build_mesh()
        return self._world_mesh

    def get_mesh(self, name: str) -> DeviceMesh:
        mesh = self.world_mesh  # ensure lazy init has run
        if name in self._submeshes:
            return self._submeshes[name]
        return mesh[name]

    def dense_fsdp_shards(self) -> int:
        """The FSDP ranks a dense weight is sharded over."""
        return self.get_mesh("dp_shard_cp").size()

    def expert_fsdp_shards(self) -> int:
        """The FSDP ranks a routed-expert weight is sharded over."""
        return self.get_mesh("dp_shard_mod_ep" if self.ep_enabled else "dp_shard_cp").size()

    @property
    def data_parallel(self) -> tuple[int, int]:
        """This rank's data-parallel rank and the data-parallel size. Ranks of different data-parallel ranks read
        different micro-batches; the ranks of a context-parallel group read the same ones."""
        mesh = self.get_mesh("dp")
        return mesh.get_local_rank(), mesh.size()

    @property
    def dp_enabled(self):
        return self.dp_replicate > 1 or self.dp_shard > 1

    @property
    def dp_replicate_enabled(self):
        return self.dp_replicate > 1

    @property
    def dp_shard_enabled(self):
        return self.dp_shard > 1

    @property
    def cp_enabled(self):
        return self.cp > 1

    @property
    def pp_enabled(self):
        return self.pp > 1

    @property
    def ep_enabled(self):
        return self.ep > 1

    @cached_property
    def fsdp_gradient_divide_factor(self) -> int:
        return self.dp_replicate * self.dp_shard * self.cp

    @cached_property
    def logger(self):
        return get_logger()


def _flatten_or_slice(mesh: DeviceMesh, dim_names: list[str], name: str) -> DeviceMesh:
    """The 1-D mesh over ``dim_names``, sliced for one dimension so it reuses that dimension's communicator."""
    if len(dim_names) == 1:
        return mesh[dim_names[0]]
    return mesh[tuple(dim_names)]._flatten(mesh_dim_name=name)


def _num_experts(config: TrainerModelConfig) -> int | None:
    """Return the routed expert count from the HuggingFace config, or None for non-MoE models."""
    from transformers import AutoConfig

    model_config = AutoConfig.from_pretrained(config.name, trust_remote_code=config.trust_remote_code)
    model_config = getattr(model_config, "text_config", model_config)
    for attr in ("num_experts", "n_routed_experts", "num_local_experts"):
        if num_experts := getattr(model_config, attr, None):
            return num_experts
    return None


def auto_ep(fsdp_island_size: int, num_experts: int, cp: int) -> int:
    """Largest EP degree up to 8 that divides the FSDP island and the expert count and is a multiple of cp."""
    return max(
        ep
        for ep in range(1, min(fsdp_island_size, 8) + 1)
        if fsdp_island_size % ep == 0 and num_experts % ep == 0 and (ep == 1 or ep % cp == 0)
    )


def resolve_ep(config: TrainerModelConfig) -> None:
    """Resolve ``ep="auto"`` in-place to a concrete integer: ``auto_ep`` for MoE models, 1 otherwise."""
    if config.ep != "auto":
        return

    world_size = dist.get_world_size()
    num_experts = _num_experts(config)

    if num_experts is None:
        config.ep = 1
        get_logger().info("EP auto: model is not MoE, resolving ep=1")
        return

    dp_replicate = config.dp_replicate
    fsdp_island_size = world_size // dp_replicate  # pp is always 1
    resolved_ep = auto_ep(fsdp_island_size, num_experts, config.cp)

    config.ep = resolved_ep
    if resolved_ep == 1:
        get_logger().info(
            f"EP auto: no ep>1 divides fsdp_island_size={fsdp_island_size} and num_experts={num_experts} "
            f"and is a multiple of cp={config.cp}, resolving ep=1"
        )
    else:
        get_logger().info(
            f"EP auto: world_size={world_size}, dp_replicate={dp_replicate}, num_experts={num_experts}, "
            f"cp={config.cp} -> resolved ep={resolved_ep}"
        )


def get_parallel_dims(config: TrainerModelConfig) -> ParallelDims:
    assert isinstance(config.ep, int), (
        f"config.ep must be resolved to an int before get_parallel_dims; got {config.ep!r}. "
        "Call resolve_ep(config) first."
    )

    # Initialize parallel dimensions
    parallel_dims = ParallelDims(
        dp_replicate=config.dp_replicate,
        dp_shard=-1,
        cp=config.cp,
        pp=1,
        ep=config.ep,
        world_size=dist.get_world_size(),
    )

    return parallel_dims
