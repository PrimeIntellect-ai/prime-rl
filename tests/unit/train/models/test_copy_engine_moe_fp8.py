"""The FP8 fused-gather experts over the copy-engine dispatch against an fp32 reference of the same MoE layer, with the
routing fixed (``routed_experts``) so that both compute the same routes. FSDP all-gathers the expert weights in FP8, as
in training: at EP over all ranks from one rank's shard, and at half that EP from the shards of two ranks, whose
gathered blocks and scales must equal the cast of the whole weight bit for bit. FP8 quantization puts the outputs and
gradients at 2e-2 to 8e-2 relative error from fp32 (the bf16 shared expert at about 5e-3); each tensor's bound is 1.5x
its largest measured error, and a layout bug puts them near 1. In the fourth step the first rank has no tokens, and in
the fifth no token routes to the last EP rank's experts, so that rank receives no rows.

Run with ``torchrun --nproc-per-node=8 -m pytest tests/unit/train/models/test_copy_engine_moe_fp8.py``."""

import copy
import os

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.distributed.fsdp._fully_shard._fsdp_init import _get_mesh_info
from torch.distributed.tensor import DTensor

from prime_rl.configs.trainer import ActivationCheckpointConfig, ModelConfig
from prime_rl.trainer.activation_checkpointing import get_activation_checkpoint_wrapper
from prime_rl.trainer.model import _expert_shard_placement_fn
from prime_rl.trainer.models.fusions import fuse_gate_up_projections
from prime_rl.trainer.models.kernels.fp8_blocks import cast_weight
from prime_rl.trainer.models.layers.fp8_expert_weights import Fp8ExpertWeight
from prime_rl.trainer.models.layers.mlp import FeedForward
from prime_rl.trainer.models.layers.moe import MoE, MoEArgs
from prime_rl.trainer.moe_runtime import configure_moe_runtime
from prime_rl.trainer.parallel_dims import ParallelDims

DIM, HIDDEN, SHARED_HIDDEN, NUM_EXPERTS, TOP_K = 2048, 768, 1024, 64, 8
TOLERANCE = {
    "output": 3.7e-2,
    "input_grad": 4.6e-2,
    "router.gate.weight": 1.15e-1,
    "experts.gate_up_proj": 9.4e-2,
    "experts.down_proj": 1.0e-1,
    "shared_expert.gate_proj.weight": 7e-3,
    "shared_expert.up_proj.weight": 7e-3,
    "shared_expert.down_proj.weight": 7e-3,
}
FP8_ARM = {
    "compute": {"type": "deepgemm_fp8", "backend": "fused_gather", "fp8_all_gather": True},
    "dispatch": {"type": "copy_engine"},
}


@pytest.fixture(scope="module")
def world_size():
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    if world_size < 2:
        pytest.skip("run with torchrun --nproc-per-node=2 or more")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    yield world_size
    dist.destroy_process_group()


def _moe() -> MoE:
    torch.manual_seed(0)
    args = MoEArgs(
        num_experts=NUM_EXPERTS,
        score_func="softmax",
        route_norm=True,
        score_before_experts=False,
        top_k=TOP_K,
        load_balance_coeff=None,
    )
    with torch.device("cuda"):
        moe = MoE.from_args(args, dim=DIM, hidden_dim=HIDDEN, shared_expert=FeedForward(DIM, SHARED_HIDDEN))
        moe.init_weights(0.02, torch.device("cuda"))
    fuse_gate_up_projections(moe.experts)
    return moe


def _fp8_layer(moe: MoE, ac: str, compiled: bool, world_size: int, ep: int) -> tuple[torch.nn.Module, ParallelDims]:
    model = torch.nn.Module()
    model.model = torch.nn.Module()
    model.model.layers = torch.nn.ModuleList([moe])
    config = ModelConfig.model_validate({"ep": ep, "moe": FP8_ARM})
    dims = ParallelDims(dp_replicate=1, dp_shard=world_size, cp=1, pp=1, ep=ep, world_size=world_size)
    configure_moe_runtime(model, config, dims)
    layer = moe
    if ac != "none":
        layer = get_activation_checkpoint_wrapper(ActivationCheckpointConfig(mode=ac))(moe)
    if compiled:
        torch._dynamo.config.capture_scalar_outputs = True
        torch._dynamo.config.capture_dynamic_output_shape_ops = True
        layer.compile()
    expert_mesh_info = _get_mesh_info(dims.get_mesh("dp_shard_mod_ep"))
    fully_shard(
        layer,
        mesh=dims.get_mesh("dp_shard_cp"),
        mp_policy=MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32),
        shard_placement_fn=_expert_shard_placement_fn(moe.experts, expert_mesh_info, lambda parameter: None),
    )
    layer.set_gradient_divide_factor(1.0)
    return layer, dims


def _check_fp8_all_gather(layer: torch.nn.Module, moe: MoE, reference: MoE, dims: ParallelDims) -> None:
    """The all-gathered FP8 blocks and scales of this EP rank's experts against the cast of their whole weight."""
    local_experts = NUM_EXPERTS // dims.ep
    first = dims.get_mesh("ep").get_local_rank() * local_experts
    layer.unshard()
    for name, interleave in (("gate_up_proj", True), ("down_proj", False)):
        weight = getattr(moe.experts, name)
        weight = weight.to_local() if isinstance(weight, DTensor) else weight
        assert isinstance(weight, Fp8ExpertWeight)
        full = getattr(reference.experts, name).detach()[first : first + local_experts]
        data, scale = cast_weight(full.contiguous(), interleave)
        assert torch.equal(weight._data.view(torch.uint8), data.view(torch.uint8)), name
        assert torch.equal(weight._scale, scale), name
    layer.reshard()


def _reference(moe: MoE, x: torch.Tensor, routed_experts: torch.Tensor) -> torch.Tensor:
    tokens = x.view(-1, DIM)
    top_scores, selected, *_ = moe.router(tokens, routed_experts=routed_experts.view(-1, TOP_K))
    out = moe.shared_expert(tokens)
    for expert in range(NUM_EXPERTS):
        token, slot = (selected == expert).nonzero(as_tuple=True)
        gate, up = (tokens[token] @ moe.experts.gate_up_proj[expert].T).chunk(2, dim=-1)
        rows = (F.silu(gate) * up) @ moe.experts.down_proj[expert].T
        out = out.index_add(0, token, rows * top_scores[token, slot, None])
    return out.view_as(x)


def _inputs(
    num_tokens: int, seed: int, num_experts: int = NUM_EXPERTS
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn((1, num_tokens, DIM), generator=generator, device="cuda").bfloat16()
    grad = torch.randn((1, num_tokens, DIM), generator=generator, device="cuda").bfloat16()
    routes = torch.rand((num_tokens, num_experts), generator=generator, device="cuda").topk(TOP_K, dim=1).indices
    return x, grad, routes.view(1, num_tokens, TOP_K)


def _grads(layer: torch.nn.Module) -> dict[str, torch.Tensor]:
    grads = {}
    for name, parameter in layer.named_parameters():
        name = name.removeprefix("_checkpoint_wrapped_module.").removeprefix("_orig_mod.")
        grads[name] = parameter.grad.full_tensor() if isinstance(parameter.grad, DTensor) else parameter.grad
        parameter.grad = None
    return grads


@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
@pytest.mark.parametrize("ac", ["none", "full", "selective"])
@pytest.mark.parametrize("ep_divisor", [1, 2], ids=["ep_all", "ep_half"])
def test_fp8_copy_engine_matches_fp32_reference(world_size, ep_divisor, ac, compiled):
    torch._dynamo.reset()
    rank = dist.get_rank()
    moe = _moe()
    reference = copy.deepcopy(moe).float()
    layer, dims = _fp8_layer(moe, ac, compiled, world_size, world_size // ep_divisor)
    _check_fp8_all_gather(layer, moe, reference, dims)
    far = []
    for step in range(5):
        num_tokens = 0 if step == 3 and rank == 0 else 2048 + 256 * rank + 1024 * (step % 4)
        num_experts = NUM_EXPERTS - NUM_EXPERTS // dims.ep if step == 4 else NUM_EXPERTS
        x, grad, routes = _inputs(num_tokens, 100 * step + rank, num_experts)
        if compiled:
            torch._dynamo.maybe_mark_dynamic(x, 1)
            torch._dynamo.maybe_mark_dynamic(routes, 1)
        x_fp8 = x.clone().requires_grad_()
        out = layer(x_fp8, routes)
        (out.float() * grad.float()).sum().backward()
        actual = {"output": out.detach(), "input_grad": x_fp8.grad, **_grads(layer)}

        x_ref = x.float().requires_grad_()
        out_ref = _reference(reference, x_ref, routes)
        (out_ref * grad.float()).sum().backward()
        expected = {"output": out_ref.detach(), "input_grad": x_ref.grad}
        for name, parameter in reference.named_parameters():
            dist.all_reduce(parameter.grad)
            expected[name] = parameter.grad
            parameter.grad = None

        assert actual.keys() == expected.keys()
        for name in expected:
            if expected[name].numel() == 0:
                continue
            error = ((actual[name].float() - expected[name]).norm() / expected[name].norm()).item()
            if rank == 0:
                print(f"ep={dims.ep} ac={ac} compiled={compiled} step {step} {name}: {error:.3e}")
            if not error < TOLERANCE[name]:
                far.append(f"step {step} {name}: {error:.3e}")
    assert not far, f"FP8 copy_engine is far from the fp32 reference: {far}"
