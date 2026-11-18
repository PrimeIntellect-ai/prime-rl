"""The FP8 fused-gather experts over the copy-engine dispatch against an fp32 reference of the same MoE layer, with the
routing fixed (``routed_experts``) so that both compute the same routes. FSDP all-gathers the expert weights in FP8, as
in training. FP8 quantization puts the outputs and gradients at about 5e-2 relative error from fp32; a layout bug puts
them near 1.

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
from prime_rl.trainer.models.layers.mlp import FeedForward
from prime_rl.trainer.models.layers.moe import MoE, MoEArgs
from prime_rl.trainer.moe_runtime import configure_moe_runtime
from prime_rl.trainer.parallel_dims import ParallelDims

DIM, HIDDEN, SHARED_HIDDEN, NUM_EXPERTS, TOP_K = 2048, 768, 1024, 64, 8
TOLERANCE = 1e-1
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


def _fp8_layer(moe: MoE, ac: str, compiled: bool, world_size: int) -> torch.nn.Module:
    model = torch.nn.Module()
    model.model = torch.nn.Module()
    model.model.layers = torch.nn.ModuleList([moe])
    config = ModelConfig.model_validate({"ep": world_size, "moe": FP8_ARM})
    dims = ParallelDims(dp_replicate=1, dp_shard=world_size, cp=1, pp=1, ep=world_size, world_size=world_size)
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
    return layer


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


def _inputs(num_tokens: int, seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn((1, num_tokens, DIM), generator=generator, device="cuda").bfloat16()
    grad = torch.randn((1, num_tokens, DIM), generator=generator, device="cuda").bfloat16()
    routes = torch.rand((num_tokens, NUM_EXPERTS), generator=generator, device="cuda").topk(TOP_K, dim=1).indices
    return x, grad, routes.view(1, num_tokens, TOP_K)


def _grads(layer: torch.nn.Module) -> dict[str, torch.Tensor]:
    grads = {}
    for name, parameter in layer.named_parameters():
        name = name.removeprefix("_checkpoint_wrapped_module.").removeprefix("_orig_mod.")
        grad = parameter.grad
        if name.startswith("experts."):
            grad = grad.to_local() if isinstance(grad, DTensor) else grad
        else:
            grad = grad.full_tensor() if isinstance(grad, DTensor) else grad
        grads[name] = grad
        parameter.grad = None
    return grads


@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
@pytest.mark.parametrize("ac", ["none", "full", "selective"])
def test_fp8_copy_engine_matches_fp32_reference(world_size, ac, compiled):
    torch._dynamo.reset()
    rank = dist.get_rank()
    moe = _moe()
    reference = copy.deepcopy(moe).float()
    layer = _fp8_layer(moe, ac, compiled, world_size)
    local_experts = NUM_EXPERTS // world_size
    far = []
    for step in range(3):
        x, grad, routes = _inputs(2048 + 256 * rank + 1024 * step, 100 * step + rank)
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
            if name.startswith("experts."):
                expected[name] = parameter.grad[rank * local_experts : (rank + 1) * local_experts]
            else:
                expected[name] = parameter.grad
            parameter.grad = None

        assert actual.keys() == expected.keys()
        for name in expected:
            error = ((actual[name].float() - expected[name]).norm() / expected[name].norm()).item()
            if rank == 0:
                print(f"ac={ac} compiled={compiled} step {step} {name}: {error:.3e}")
            if not error < TOLERANCE:
                far.append(f"step {step} {name}: {error:.3e}")
    assert not far, f"FP8 copy_engine is far from the fp32 reference: {far}"
