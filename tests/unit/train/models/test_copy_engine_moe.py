"""The copy-engine dispatch against the NCCL fused-gather dispatch (bit for bit) and the fused-gather compute against
the default grouped-GEMM path (within bf16 tolerance), on one MoE layer with a shared expert.

A compiled router that normalizes its scores (softmax, route_norm) is compared within a tolerance: Inductor fuses its
reductions differently with each graph around them, so its routing weights differ by a few fp32 ulps between the two
arms before they reach either dispatch. The same router run eagerly beside the compiled rest, and a compiled sigmoid
router without normalization (pointwise, identical in both graphs), are compared bit for bit. The copy-engine arm runs
first, and its backward starts at the layer's output, so that a copy-engine op is the first CUDA work of autograd's
device thread. The step with an empty rank runs eagerly only: compiled, Inductor drops that rank's NCCL all-to-alls
(whose outputs are empty), so the two NCCL arms hang there.

Run with ``torchrun --nproc-per-node=8 -m pytest tests/unit/train/models/test_copy_engine_moe.py``."""

import gc
import os
import weakref

import pytest
import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor

from prime_rl.configs.trainer import ActivationCheckpointConfig, ModelConfig
from prime_rl.trainer.activation_checkpointing import get_activation_checkpoint_wrapper
from prime_rl.trainer.distributed import copy_engine
from prime_rl.trainer.models.fusions import fuse_gate_up_projections
from prime_rl.trainer.models.layers.mlp import FeedForward
from prime_rl.trainer.models.layers.moe import MoE, MoEArgs
from prime_rl.trainer.moe_runtime import configure_moe_runtime
from prime_rl.trainer.parallel_dims import ParallelDims

DIM, HIDDEN, SHARED_HIDDEN, NUM_EXPERTS, TOP_K = 2048, 768, 1024, 64, 8

ARMS = {
    "default": {"compute": {"type": "bf16", "backend": "torch"}, "dispatch": {"type": "torch"}},
    "torch_fused_gather": {"compute": {"type": "bf16", "backend": "fused_gather"}, "dispatch": {"type": "torch"}},
    "copy_engine": {"compute": {"type": "bf16", "backend": "fused_gather"}, "dispatch": {"type": "copy_engine"}},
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


ROUTERS = {
    "softmax_norm": ("softmax", True, False),
    "softmax_norm_eager_router": ("softmax", True, True),
    "sigmoid": ("sigmoid", False, False),
}
CASES = [(ac, False, router) for ac in ("none", "full", "selective") for router in ("softmax_norm", "sigmoid")]
CASES += [(ac, True, router) for ac in ("none", "full", "selective") for router in ROUTERS]


def _layer(arm: str, ac: str, compiled: bool, router: str, world_size: int) -> torch.nn.Module:
    torch.manual_seed(0)
    score_func, route_norm, eager_router = ROUTERS[router]
    args = MoEArgs(
        num_experts=NUM_EXPERTS,
        score_func=score_func,
        route_norm=route_norm,
        score_before_experts=False,
        top_k=TOP_K,
        load_balance_coeff=None,
    )
    with torch.device("cuda"):
        moe = MoE.from_args(args, dim=DIM, hidden_dim=HIDDEN, shared_expert=FeedForward(DIM, SHARED_HIDDEN))
        moe.init_weights(0.02, torch.device("cuda"))
    if eager_router:
        moe.router.forward = torch.compiler.disable(moe.router.forward)
    fuse_gate_up_projections(moe.experts)
    for parameter in moe.parameters():
        parameter.data = parameter.data.bfloat16()
    model = torch.nn.Module()
    model.model = torch.nn.Module()
    model.model.layers = torch.nn.ModuleList([moe])
    config = ModelConfig.model_validate({"ep": world_size, "moe": ARMS[arm]})
    dims = ParallelDims(dp_replicate=1, dp_shard=world_size, cp=1, pp=1, ep=world_size, world_size=world_size)
    configure_moe_runtime(model, config, dims)
    layer = moe
    if ac != "none":
        layer = get_activation_checkpoint_wrapper(ActivationCheckpointConfig(mode=ac))(moe)
    if compiled:
        torch._dynamo.config.capture_scalar_outputs = True
        torch._dynamo.config.capture_dynamic_output_shape_ops = True
        layer.compile()
    return layer


def _step(layer: torch.nn.Module, num_tokens: int, seed: int, routed_experts: int | None) -> dict[str, torch.Tensor]:
    """One forward and backward; with ``routed_experts``, every token picks its experts among the first ones only."""
    generator = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn((1, num_tokens, DIM), generator=generator, device="cuda").bfloat16().requires_grad_()
    grad = torch.randn((1, num_tokens, DIM), generator=generator, device="cuda").bfloat16()
    if num_tokens > 1:
        torch._dynamo.mark_dynamic(x, 1)
    if routed_experts is None:
        out = layer(x)
    else:
        choices = torch.rand((1, num_tokens, routed_experts), generator=generator, device="cuda")
        routed = choices.argsort(dim=-1)[..., :TOP_K]
        torch._dynamo.mark_dynamic(routed, 1)
        out = layer(x, routed)
    out.backward(grad)
    results = {"output": out.detach(), "input_grad": x.grad}
    for name, parameter in layer.named_parameters():
        grad = parameter.grad.to_local() if isinstance(parameter.grad, DTensor) else parameter.grad
        results[name.removeprefix("_checkpoint_wrapped_module.").removeprefix("_orig_mod.")] = grad
        parameter.grad = None
    return results


def _run(arm: str, ac: str, compiled: bool, router: str, world_size: int) -> list[dict[str, torch.Tensor]]:
    """Five steps with a different token count on every rank: the second larger than the first, the third large enough
    that the copy-engine slots grow (and the old buffer is freed), in the fourth no token routes to the last rank's
    experts, which receive no rows, and in the fifth (eager only) the first rank has no tokens."""
    torch._dynamo.reset()
    torch.cuda.synchronize()
    dist.barrier()
    copy_engine._ENGINES.clear()
    layer = _layer(arm, ac, compiled, router, world_size)
    rank = dist.get_rank()
    steps = [_step(layer, 2048 + 256 * rank + 1024 * step, 100 * step + rank, None) for step in range(2)]
    if arm == "copy_engine":
        (engine,) = copy_engine._ENGINES.values()
        slot_bytes, old_buffer = engine.slot_bytes, weakref.ref(engine.buffer)
        del engine
    steps.append(_step(layer, 2048 + 256 * rank + 8192, 300 + rank, None))
    if arm == "copy_engine":
        gc.collect()
        assert next(iter(copy_engine._ENGINES.values())).slot_bytes > slot_bytes, "the slots did not grow"
        assert old_buffer() is None, "the old slots are still referenced"
    steps.append(_step(layer, 2048 + 256 * rank, 200 + rank, NUM_EXPERTS - NUM_EXPERTS // world_size))
    if not compiled:
        steps.append(_step(layer, 0 if rank == 0 else 2048 + 256 * rank, 400 + rank, None))
    return steps


@pytest.mark.parametrize(("ac", "compiled", "router"), CASES)
def test_copy_engine_matches_nccl_fused_gather_and_default(world_size, ac, compiled, router):
    copy_engine_arm = _run("copy_engine", ac, compiled, router, world_size)
    reference = _run("torch_fused_gather", ac, compiled, router, world_size)
    default = _run("default", ac, compiled, router, world_size)
    exact = not compiled or router != "softmax_norm"
    differ, far = [], []
    for step, (expected, actual, baseline) in enumerate(zip(reference, copy_engine_arm, default, strict=True)):
        assert expected.keys() == actual.keys() == baseline.keys()
        for name in expected:
            twin_error = (actual[name].float() - expected[name].float()).norm() / expected[name].float().norm()
            if (not torch.equal(actual[name], expected[name])) if exact else twin_error >= 1e-3:
                count = (actual[name] != expected[name]).sum().item()
                largest = (actual[name].float() - expected[name].float()).abs().max().item()
                differ.append(
                    f"step {step} {name}: {count}/{expected[name].numel()} differ, max {largest:.3e}, "
                    f"relative {twin_error:.2e}"
                )
            error = (expected[name].float() - baseline[name].float()).norm() / baseline[name].float().norm()
            if error >= 1e-2:
                far.append(f"step {step} {name}: {error:.2e}")
    assert not differ, f"copy_engine differs from torch + fused_gather: {differ}"
    assert not far, f"fused_gather is far from the default path: {far}"
