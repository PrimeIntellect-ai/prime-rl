from functools import partial

import pytest
import torch
from functorch.compile import min_cut_rematerialization_partition, nop
from pydantic import ValidationError
from torch import nn
from torch._dynamo.backends.common import aot_autograd
from torch.utils.checkpoint import CheckpointPolicy, SelectiveCheckpointContext

from prime_rl.configs.components.trainer.model import ActivationCheckpointConfig
from prime_rl.trainer.activation_checkpointing import (
    ATTENTION_SELECTIVE_TARGETS,
    TokenChunkedCheckpointWrapper,
    _mandatory_checkpoint_policy,
    _matches_name,
    _selective_checkpoint_policy,
    get_activation_checkpoint_wrapper,
)
from prime_rl.trainer.models.layers.moe import MoE, TokenChoiceTopKRouter

_TEST_ATTN_FWD_CALLS = 0


@torch.library.custom_op("prime_rl_attn::_test_varlen_attn", mutates_args=())
def _test_varlen_attn(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    global _TEST_ATTN_FWD_CALLS
    _TEST_ATTN_FWD_CALLS += 1
    scale = q.shape[-1] ** -0.5
    scores = torch.matmul(q, k.transpose(-1, -2)) * scale
    lse = torch.logsumexp(scores, dim=-1)
    probs = torch.exp(scores - lse.unsqueeze(-1))
    out = torch.matmul(probs, v)
    return out, lse


@_test_varlen_attn.register_fake
def _(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(q), q.new_empty(q.shape[:-1])


@torch.library.custom_op("prime_rl_attn::_test_varlen_attn_backward", mutates_args=())
def _test_varlen_attn_backward(
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    scale = q.shape[-1] ** -0.5
    scores = torch.matmul(q, k.transpose(-1, -2)) * scale
    probs = torch.exp(scores - lse.unsqueeze(-1))
    dv = torch.matmul(probs.transpose(-1, -2), dout)
    dprobs = torch.matmul(dout, v.transpose(-1, -2))
    dsum = (dout * out).sum(dim=-1, keepdim=True)
    dscores = probs * (dprobs - dsum) * scale
    dq = torch.matmul(dscores, k)
    dk = torch.matmul(dscores.transpose(-1, -2), q)
    return dq, dk, dv


@_test_varlen_attn_backward.register_fake
def _(
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)


def _test_varlen_attn_setup_context(ctx, inputs, output) -> None:
    q, k, v = inputs
    out, lse = output
    ctx.save_for_backward(q, k, v, out, lse)


def _test_varlen_attn_autograd(ctx, dout: torch.Tensor, _dlse: torch.Tensor | None):
    q, k, v, out, lse = ctx.saved_tensors
    return _test_varlen_attn_backward(dout, q, k, v, out, lse)


_test_varlen_attn.register_autograd(_test_varlen_attn_autograd, setup_context=_test_varlen_attn_setup_context)


class MiniAttentionBlock(nn.Module):
    def __init__(self, dim: int = 16, mlp_dim: int = 32) -> None:
        super().__init__()
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        self.mlp_up = nn.Linear(dim, mlp_dim, bias=False)
        self.mlp_down = nn.Linear(mlp_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        attn_out, _ = _test_varlen_attn(q, k, v)
        h = x + self.o_proj(attn_out)
        return h + self.mlp_down(nn.functional.silu(self.mlp_up(h)))


class IdentityExperts(nn.Module):
    num_experts = 2
    token_group_alignment = 1

    def forward(self, x: torch.Tensor, _token_counts: torch.Tensor) -> torch.Tensor:
        return x


class TokenLocalBlock(nn.Module):
    is_token_local = True

    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(8, 8)
        self.embed = nn.Embedding(4, 8)

    def forward(self, hidden_states: torch.Tensor, scale: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
        return hidden_states + scale * torch.tanh(self.proj(hidden_states)) + self.embed(token_ids)


class TwoProjections(nn.Module):
    is_token_local = True

    def __init__(self) -> None:
        super().__init__()
        self.first = nn.Linear(8, 8, bias=False)
        self.second = nn.Sequential(nn.Linear(8, 8, bias=False))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.second(torch.relu(self.first(x))).sin()


def test_selective_policy_saves_default_and_custom_targets():
    context = SelectiveCheckpointContext(is_recompute=False)
    policy = partial(_selective_checkpoint_policy, matched_module_targets=set())

    assert policy(context, torch.ops.aten.topk.default) is CheckpointPolicy.MUST_SAVE
    assert policy(context, torch.ops.aten._scaled_dot_product_flash_attention.default) is CheckpointPolicy.MUST_SAVE
    assert policy(context, torch.ops.aten.mm.default) is CheckpointPolicy.MUST_SAVE
    assert policy(context, torch.ops.aten.addmm.default) is CheckpointPolicy.MUST_SAVE
    assert policy(context, torch.ops.aten.bmm.default) is CheckpointPolicy.MUST_SAVE
    assert policy(context, torch.ops.aten._grouped_mm.default) is CheckpointPolicy.MUST_SAVE
    assert policy(context, torch.ops.prime_rl_collectives.all_to_all_single_equal.default) is CheckpointPolicy.MUST_SAVE
    assert policy(context, torch.ops.prime_rl_collectives.mxfp8_all_to_all.default) is CheckpointPolicy.MUST_SAVE
    assert policy(context, torch.ops.aten.silu.default) is CheckpointPolicy.PREFER_RECOMPUTE

    custom_targets = frozenset({"aten::silu", "prime_rl_collectives"})
    assert policy(context, torch.ops.aten.silu.default, targets=custom_targets) is CheckpointPolicy.MUST_SAVE
    assert (
        policy(
            context,
            torch.ops.prime_rl_collectives.all_to_all_single_equal.default,
            targets=custom_targets,
        )
        is CheckpointPolicy.MUST_SAVE
    )
    assert policy(context, torch.ops.aten.mm.default, targets=custom_targets) is CheckpointPolicy.PREFER_RECOMPUTE
    assert policy(context, torch.ops.aten.topk.default, targets=custom_targets) is CheckpointPolicy.MUST_SAVE
    assert policy(context, torch.ops.prime_rl.fp8_indexer.default, targets=custom_targets) is CheckpointPolicy.MUST_SAVE


@pytest.mark.parametrize("token_chunk_size", [None, 4])
@pytest.mark.parametrize(
    ("targets", "saved_mm_modules"),
    [
        (["aten::mm"], ["first", "second.0"]),
        (["aten::mm@first"], ["first"]),
        (["aten::mm@second"], ["second.0"]),
        (["aten::mm@sec*.0"], ["second.0"]),
    ],
)
def test_module_qualified_targets_save_only_matching_call_sites(targets, saved_mm_modules, token_chunk_size):
    saved_nodes = []

    def recording_partition(joint_module, joint_inputs, *, num_fwd_outputs, **kwargs):
        forward, backward = min_cut_rematerialization_partition(
            joint_module, joint_inputs, num_fwd_outputs=num_fwd_outputs, **kwargs
        )
        saved_nodes.extend(forward.graph.find_nodes(op="output")[0].args[0][num_fwd_outputs:])
        return forward, backward

    config = ActivationCheckpointConfig(mode="selective", targets=targets, token_chunk_size=token_chunk_size)
    matched_module_targets = set()
    checkpointed = get_activation_checkpoint_wrapper(config, matched_module_targets)(TwoProjections())
    backend = aot_autograd(fw_compiler=nop, partition_fn=recording_partition)
    if token_chunk_size is None:
        compiled = torch.compile(checkpointed, backend=backend, fullgraph=True)
    else:
        checkpointed.compile_chunk(backend=backend, fullgraph=True)
        compiled = checkpointed
    compiled(torch.randn(1, 8, 8, requires_grad=True)).sum().backward()

    saved_mm_modules_seen = []
    for node in saved_nodes:
        if node.target is torch.ops.aten.mm.default:
            block_source, *_, module_source = [source for source, _ in node.meta["nn_module_stack"].values()]
            saved_mm_modules_seen.append(module_source.removeprefix(f"{block_source}."))
    assert saved_mm_modules_seen == saved_mm_modules
    assert matched_module_targets == {target for target in targets if "@" in target}


def test_module_qualified_targets_raise_without_compile():
    config = ActivationCheckpointConfig(mode="selective", targets=["aten::mm@first"])
    checkpointed = get_activation_checkpoint_wrapper(config)(TwoProjections())

    with pytest.raises(RuntimeError, match="torch.compile"):
        checkpointed(torch.randn(4, 8, requires_grad=True))


@pytest.mark.parametrize("mode", ["full", "attn", "selective"])
def test_checkpoint_records_moe_routing_once(mode):
    moe = MoE(
        router=TokenChoiceTopKRouter(
            dim=4,
            num_experts=2,
            top_k=1,
            score_func="softmax",
            route_norm=False,
            route_scale=1.0,
        ),
        experts=IdentityExperts(),
        shared_expert=None,
        score_before_experts=True,
        load_balance_coeff=0.1,
    )
    checkpointed = get_activation_checkpoint_wrapper(ActivationCheckpointConfig(mode=mode))(moe)
    hidden_states = torch.randn(1, 3, 4, requires_grad=True)

    output = checkpointed(hidden_states)
    tokens_after_forward = moe.tokens_per_expert.clone()
    confidence_after_forward = moe.routing_confidence_sum.clone()
    output.sum().backward()

    assert tokens_after_forward.sum() == 3
    torch.testing.assert_close(moe.tokens_per_expert, tokens_after_forward)
    torch.testing.assert_close(moe.routing_confidence_sum, confidence_after_forward)
    assert hidden_states.grad is not None


def test_mandatory_policy_only_retains_non_replayable_ops():
    context = SelectiveCheckpointContext(is_recompute=False)

    assert _mandatory_checkpoint_policy(context, torch.ops.aten.topk.default) is CheckpointPolicy.MUST_SAVE
    assert _mandatory_checkpoint_policy(context, torch.ops.prime_rl.fp8_indexer.default) is CheckpointPolicy.MUST_SAVE
    assert (
        _mandatory_checkpoint_policy(context, torch.ops.prime_rl.record_moe_routing_statistics.default)
        is CheckpointPolicy.MUST_SAVE
    )
    assert (
        _mandatory_checkpoint_policy(context, torch.ops.prime_rl_collectives.all_to_all_counts.default)
        is CheckpointPolicy.MUST_SAVE
    )
    assert (
        _mandatory_checkpoint_policy(context, torch.ops.prime_rl_collectives.all_to_all_single_equal.default)
        is CheckpointPolicy.PREFER_RECOMPUTE
    )
    assert (
        _mandatory_checkpoint_policy(context, torch.ops.prime_rl_collectives.mxfp8_all_to_all.default)
        is CheckpointPolicy.PREFER_RECOMPUTE
    )
    assert (
        _mandatory_checkpoint_policy(context, torch.ops.aten._scaled_dot_product_flash_attention.default)
        is CheckpointPolicy.PREFER_RECOMPUTE
    )


@pytest.mark.parametrize("seq_len", [3, 4, 5, 8, 9, 10, 13, 16, 17, 31])
def test_token_chunked_checkpoint_matches_whole_block(seq_len):
    torch.manual_seed(0)
    block = TokenLocalBlock().double()
    whole = get_activation_checkpoint_wrapper(ActivationCheckpointConfig())(block)
    chunked = get_activation_checkpoint_wrapper(ActivationCheckpointConfig(token_chunk_size=4))(block)
    assert isinstance(chunked, TokenChunkedCheckpointWrapper)
    assert not isinstance(whole, TokenChunkedCheckpointWrapper)

    hidden_states = torch.randn(2, seq_len, 8, dtype=torch.float64)
    scale = torch.randn(1, dtype=torch.float64)
    token_ids = torch.randint(0, 4, (2, seq_len))

    def run(wrapper):
        inputs = hidden_states.clone().requires_grad_()
        output = wrapper(inputs, scale, token_ids=token_ids)
        output.square().sum().backward()
        param_grads = [param.grad.clone() for param in block.parameters()]
        block.zero_grad()
        return output.detach(), inputs.grad, param_grads

    output, input_grad, param_grads = run(whole)
    chunked_output, chunked_input_grad, chunked_param_grads = run(chunked)

    torch.testing.assert_close(chunked_output, output)
    torch.testing.assert_close(chunked_input_grad, input_grad)
    for chunked_grad, grad in zip(chunked_param_grads, param_grads, strict=True):
        torch.testing.assert_close(chunked_grad, grad)


def test_attn_mode_rejects_custom_targets():
    with pytest.raises(ValidationError, match="targets"):
        ActivationCheckpointConfig(mode="attn", targets=["prime_rl_attn"])


def test_attn_policy_retains_only_attention_and_mandatory_ops():
    context = SelectiveCheckpointContext(is_recompute=False)
    policy = partial(_selective_checkpoint_policy, targets=ATTENTION_SELECTIVE_TARGETS, matched_module_targets=set())

    # Attention ops and mandatory ops are retained.
    assert policy(context, torch.ops.prime_rl_attn._test_varlen_attn.default) is CheckpointPolicy.MUST_SAVE
    assert policy(context, torch.ops.aten._scaled_dot_product_flash_attention.default) is CheckpointPolicy.MUST_SAVE
    assert policy(context, torch.ops.aten.topk.default) is CheckpointPolicy.MUST_SAVE
    assert policy(context, torch.ops.prime_rl.fp8_indexer.default) is CheckpointPolicy.MUST_SAVE
    assert policy(context, torch.ops.prime_rl_collectives.all_to_all_counts.default) is CheckpointPolicy.MUST_SAVE

    # Linear projections, MLP GEMMs, and collectives are recomputed.
    assert policy(context, torch.ops.aten.mm.default) is CheckpointPolicy.PREFER_RECOMPUTE
    assert policy(context, torch.ops.aten.addmm.default) is CheckpointPolicy.PREFER_RECOMPUTE
    assert policy(context, torch.ops.aten.bmm.default) is CheckpointPolicy.PREFER_RECOMPUTE
    assert policy(context, torch.ops.aten._grouped_mm.default) is CheckpointPolicy.PREFER_RECOMPUTE
    assert (
        policy(context, torch.ops.prime_rl_collectives.all_to_all_single_equal.default)
        is CheckpointPolicy.PREFER_RECOMPUTE
    )
    assert policy(context, torch.ops.prime_rl_collectives.mxfp8_all_to_all.default) is CheckpointPolicy.PREFER_RECOMPUTE


def test_attn_mode_skips_second_attention_forward_and_recomputes_qkv_and_mlp():
    """Verify both eager and torch.compile AOTAutograd behavior of mode='attn' vs 'full' and 'selective'."""
    global _TEST_ATTN_FWD_CALLS

    torch.manual_seed(0)
    base = MiniAttentionBlock(dim=16, mlp_dim=32).double()
    x_init = torch.randn(2, 12, 16, dtype=torch.float64)

    # 1. Eager: verify attention forward call count (full=2, attn=1, selective=1) and exact grad parity.
    eager_grads: dict[str, tuple[torch.Tensor, list[torch.Tensor]]] = {}
    eager_calls: dict[str, int] = {}
    for mode in ("full", "attn", "selective"):
        block = MiniAttentionBlock(dim=16, mlp_dim=32).double()
        block.load_state_dict(base.state_dict())
        wrapped = get_activation_checkpoint_wrapper(ActivationCheckpointConfig(mode=mode))(block)
        x = x_init.clone().requires_grad_()
        _TEST_ATTN_FWD_CALLS = 0
        wrapped(x).square().sum().backward()
        eager_calls[mode] = _TEST_ATTN_FWD_CALLS
        eager_grads[mode] = (x.grad.clone(), [p.grad.clone() for p in block.parameters()])

    assert eager_calls == {"full": 2, "attn": 1, "selective": 1}
    for mode in ("attn", "selective"):
        torch.testing.assert_close(eager_grads[mode][0], eager_grads["full"][0])
        for g, ref in zip(eager_grads[mode][1], eager_grads["full"][1], strict=True):
            torch.testing.assert_close(g, ref)

    # 2. torch.compile + AOTAutograd: inspect saved forward tensors and backward recomputed ops.
    compiled_stats: dict[str, dict[str, int]] = {}
    for mode in ("full", "attn", "selective"):
        saved_op_names: list[str] = []
        bwd_op_names: list[str] = []

        def recording_partition(joint_module, joint_inputs, *, num_fwd_outputs, **kwargs):
            forward, backward = min_cut_rematerialization_partition(
                joint_module, joint_inputs, num_fwd_outputs=num_fwd_outputs, **kwargs
            )
            saved = forward.graph.find_nodes(op="output")[0].args[0][num_fwd_outputs:]
            for node in saved:
                if node.op == "call_function":
                    saved_op_names.append(str(node.target))
                elif node.op == "call_method":
                    saved_op_names.append(str(node.target))
                elif node.op == "get_attr":
                    saved_op_names.append(str(node.target))
                else:
                    # For getitem on multi-output custom_op (out, lse), record the producer op.
                    saved_op_names.append(str(node.op))
            for node in backward.graph.nodes:
                if node.op == "call_function":
                    bwd_op_names.append(str(node.target))
            return forward, backward

        block = MiniAttentionBlock(dim=16, mlp_dim=32).double()
        block.load_state_dict(base.state_dict())
        wrapped = get_activation_checkpoint_wrapper(ActivationCheckpointConfig(mode=mode))(block)
        compiled = torch.compile(
            wrapped,
            backend=aot_autograd(fw_compiler=nop, partition_fn=recording_partition),
            fullgraph=True,
        )
        x = x_init.clone().requires_grad_()
        _TEST_ATTN_FWD_CALLS = 0
        compiled(x).square().sum().backward()
        assert _TEST_ATTN_FWD_CALLS == (2 if mode == "full" else 1)
        torch.testing.assert_close(x.grad, eager_grads["full"][0])

        compiled_stats[mode] = {
            "bwd_attn_fwd_calls": sum(1 for name in bwd_op_names if "_test_varlen_attn.default" in name),
            "saved_mm": sum(1 for name in saved_op_names if "aten.mm" in name or "aten.addmm" in name),
            "saved_getitem": sum(1 for name in saved_op_names if "getitem" in name),
        }

    # full recomputes attention forward in backward; attn & selective do not.
    assert compiled_stats["full"]["bwd_attn_fwd_calls"] == 1
    assert compiled_stats["attn"]["bwd_attn_fwd_calls"] == 0
    assert compiled_stats["selective"]["bwd_attn_fwd_calls"] == 0

    # attn saves (out, lse) from attention without saving any Q/K/V/O/MLP GEMMs, unlike selective.
    assert compiled_stats["full"]["saved_mm"] == 0
    assert compiled_stats["attn"]["saved_mm"] == 0
    assert compiled_stats["selective"]["saved_mm"] > 0
    assert compiled_stats["attn"]["saved_getitem"] == 2  # (out, lse)


DISPATCH_TRANSFER = {"dispatch", "dispatch_routes", "up"}
COMBINE_TRANSFER = {"down", "combine"}


@pytest.mark.parametrize(
    "targets,saved",
    [
        ({"prime_rl_moe::up"}, DISPATCH_TRANSFER),
        ({"prime_rl_moe::dispatch"}, DISPATCH_TRANSFER),
        ({"prime_rl_moe::combine"}, COMBINE_TRANSFER),
        ({"prime_rl_moe::down"}, COMBINE_TRANSFER),
        ({"prime_rl_moe"}, DISPATCH_TRANSFER | COMBINE_TRANSFER),
        ({"prime_rl::grouped_mm"}, set()),
    ],
)
def test_gathered_transfers_are_saved_with_their_takers(targets, saved):
    """A gathered dispatch transfer's start and the operations that take it are saved together, so a replayed start
    never leaves a transfer pending and a replayed taker never waits for a transfer the forward took."""
    ops = DISPATCH_TRANSFER | COMBINE_TRANSFER
    assert {op for op in ops if _matches_name(f"prime_rl_moe::{op}", frozenset(targets))} == saved
