"""Opt-in Inkling 2 Mini reference for comparing one document against strict TP1 vLLM.

The trainer builds its own temporary KV pages and runs Prime MXFP8 experts. Fused
forward operations use the derivatives of their continuous PyTorch equivalents.
Backward recomputation has its own rounding and is only intended for first-order gradients.
"""

from contextlib import ExitStack, contextmanager

import torch
from torch import Tensor
from vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router import fused_topk_bias

from prime_rl.inference.vllm.models.inkling2.ops import strict
from prime_rl.inference.vllm.models.inkling2.ops.attention import compute_log_scaling_tau, gated_rel_attention
from prime_rl.inference.vllm.models.inkling2.ops.attn_res import attn_res
from prime_rl.inference.vllm.models.inkling2.ops.loop import blend_rms_norm, pair_rms_norm
from prime_rl.inference.vllm.models.inkling2.ops.norm import rms_norm
from prime_rl.inference.vllm.models.inkling2.ops.sconv import attention_prologue, shift_rel_proj
from prime_rl.trainer.distributed.token_dispatcher import LocalTokenDispatcher, unpermute_from_grouped_gemm
from prime_rl.trainer.models.inkling2.modeling_inkling2 import Inkling2LoopForCausalLM, Inkling2LoopModel
from prime_rl.trainer.models.layers.activations import SoftcappedSwiglu
from prime_rl.trainer.models.layers.expert_compute import MXFP8ExpertCompute
from prime_rl.trainer.models.layers.fp32_linear import FP32OutputMatmulBF16Backward


class _Recompute(torch.autograd.Function):
    @staticmethod
    def forward(ctx, op, reference, *args):
        ctx.reference = reference
        ctx.save_for_backward(*args)
        return op(*args)

    @staticmethod
    def backward(ctx, dy):
        args = [x.detach().requires_grad_(x.requires_grad) if x is not None else None for x in ctx.saved_tensors]
        variables = [x for x in args if x is not None and x.requires_grad]
        with torch.enable_grad():
            y = ctx.reference(*args)
            grads = iter(torch.autograd.grad(y, variables, dy))
        return None, None, *(next(grads) if x is not None and x.requires_grad else None for x in args)


def _unit(x):
    return x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)


def _norm(x, weight):
    return (_unit(x) * weight.float()).to(x.dtype)


def _mix_reference(query, blocks, last, weight, add):
    tail = last.float() if add is None else last.float() + add.float()
    x = _unit(torch.cat([blocks.float(), tail[None]]))
    d = last.shape[-1]
    scores = (query.float().reshape(-1, 1, 1, d) * x[None]).sum(-1) * d**-0.5
    result = (scores.softmax(1)[..., None] * x[None]).sum(1)
    return result if weight is None else _norm(result, weight[:, None, :]).to(last.dtype)


def _mix(query, blocks, last, weight=None, add=None):
    def fused(q, stack, x, w, residual):
        d = x.shape[-1]
        return attn_res(stack, x, residual, q.view(-1, d).float() * d**-0.5, w, 1e-6, True)

    return _Recompute.apply(fused, _mix_reference, query, blocks, last, weight, add)


def _blend(dest, message, controllers, weight):
    def pair_reference(x, y):
        return torch.cat([_unit(x), _unit(y)], -1).bfloat16()

    def blend_reference(x, y, gates, w):
        gain, forget = gates.chunk(2, -1)
        return _norm((1 - forget.tanh()) * x + gain.tanh() * y, w[:, None, :]).bfloat16()

    pair = _Recompute.apply(pair_rms_norm, pair_reference, dest, message)
    down = torch.stack([ctrl.down_weight for ctrl in controllers])
    gain_forget = torch.stack([torch.cat([ctrl.gain_weight, ctrl.forget_weight]) for ctrl in controllers])
    hidden = strict.bmm(pair, down.transpose(1, 2))
    gates = strict.bmm(hidden.float(), gain_forget.float().transpose(1, 2))
    return _Recompute.apply(lambda *a: blend_rms_norm(*a, 1e-6), blend_reference, dest, message, gates, weight)


def _conv(module, x, positions):
    y = torch.zeros_like(x, dtype=torch.float32)
    weight = module.conv1d.weight[:, 0].float()
    for i in range(module.kernel_size):
        lag = module.kernel_size - 1 - i
        src = torch.roll(x, lag, 0).float() * (positions >= lag)[:, None]
        y = torch.addcmul(y, src, weight[:, i])
    return ((y + x.float()) * module.scale).to(x.dtype)


class _OrderedDispatcher(LocalTokenDispatcher):
    def combine(self, routed_output, state):
        output = unpermute_from_grouped_gemm(routed_output, state.permutation)
        order = state.route_indices_experts_sorted.argsort()
        scores = state.scores_after_experts[order].float().view(state.num_tokens, self.top_k)
        rows = output[order].view(state.num_tokens, self.top_k, -1)
        total = torch.zeros_like(rows[:, 0], dtype=torch.float32)
        for i in range(self.top_k):
            total = torch.addcmul(total, rows[:, i].float(), scores[:, i, None])
        return total.to(rows.dtype)


class _SiTU:
    @staticmethod
    def apply(gate, up):
        def fused(g, u):
            out = torch.empty_like(g)
            torch.ops._C.situ_and_mul(out, torch.cat([g, u], -1), 4.0, 25.0)
            return out

        return _Recompute.apply(fused, SoftcappedSwiglu.apply, gate, up)


def _router(router, x, routed_experts=None):
    def scores(logits, ids):
        p = logits.gather(1, ids).sigmoid()
        return p / p.sum(-1, keepdim=True) * router.route_scale

    logits = strict.rows(lambda z: FP32OutputMatmulBF16Backward.apply(z, router.gate.weight), x)
    with torch.no_grad():
        weights, ids = fused_topk_bias(
            x,
            logits,
            "sigmoid",
            router.selection_bias.float(),
            router.top_k,
            True,
            routed_scaling_factor=router.route_scale,
        )
        ids = ids.long()
    if routed_experts is not None and not torch.equal(ids, routed_experts):
        # Replayed off-policy routes need fresh weights under the current policy.
        ids = routed_experts.long()
        values = scores(logits, ids)
    else:
        values = _Recompute.apply(lambda *_: weights, scores, logits, ids)
    with torch.no_grad():
        counts = torch.bincount(ids.flatten(), minlength=router.num_experts)
        p = logits.sigmoid()
        confidence = (p.gather(1, ids) / p.sum(-1, keepdim=True)).sum()
    return values, ids, counts, confidence


def _attention(module, inputs, positions, mask):
    # The paged kernels only provide forward. Recompute with the trainer's FlexAttention backward.
    def paged(q, k, v, *_):
        return _paged(module, q, k, v, positions)

    def reference(q, k, v, *params):
        weights = dict(zip(names, params, strict=True))
        return torch.func.functional_call(module, weights, (q, k, v, positions, mask))

    names, params = zip(*module.named_parameters(), strict=True)
    return _Recompute.apply(paged, reference, *inputs, *params)[0]


def _paged(m, xq, xk, xv, pos):

    t = len(pos)
    layers = [m.q_proj, m.r_proj, m.g_proj, m.sink_proj, m.k_proj, m.v_proj]
    mats = [z.weight for z in layers]
    if xq is xk and xq is xv:
        q, r, g, s, k, v = strict.linear(xq[0], torch.cat(mats)).split([len(w) for w in mats], -1)
    else:
        q, r, g, s = strict.linear(xq[0], torch.cat(mats[:4])).split([len(w) for w in mats[:4]], -1)
        k = strict.linear(xk[0], mats[4])
        v = strict.linear(xv[0], mats[5])
    if m.is_sliding:
        wk = m.k_sconv.conv1d.weight[:, 0]
        wv = m.v_sconv.conv1d.weight[:, 0]
        dk = dv = tau = None
    else:
        wk, wv = m.k_sconv.static_weight, m.v_sconv.static_weight
        dk = strict.linear(xk[0], m.k_sconv.weight_proj.weight)
        dv = strict.linear(xv[0], m.v_sconv.weight_proj.weight)
        tau = compute_log_scaling_tau(pos, m.log_scaling_n_floor, m.log_scaling_alpha)
    blocks = (t + 15) // 16
    bt = torch.arange(max(blocks, 128), device=q.device, dtype=torch.int32)[None]
    seq = torch.zeros_like(pos, dtype=torch.int32)
    slots = torch.arange(t, device=q.device, dtype=torch.long)
    cache = q.new_empty((blocks, m.num_kv_heads, 16, 2 * m.head_dim))
    kc, vc = torch.empty_like(cache).transpose(1, 2).chunk(2, -1)
    q = q.view(t, m.num_heads, m.head_dim)
    r = r.view(t, m.num_heads, -1)
    qo = q.new_empty(q.shape)
    ro = q.new_empty((t + 128, m.num_heads, m.rel_extent + 256))
    cu = torch.arange(2, device=q.device, dtype=torch.int32) * t
    lens = cu[1:].clone()
    rel = shift_rel_proj(m.rel_logits_proj, m.is_sliding)
    attention_prologue(
        q,
        r,
        k,
        v,
        m.q_l2_clip.scale,
        m.rel_l2_clip.scale,
        tau,
        rel,
        wk,
        wv,
        dk,
        dv,
        cache,
        pos,
        bt,
        seq,
        slots,
        seq,
        kc,
        vc,
        slots,
        qo,
        ro,
        cu,
        lens,
        clip_threshold=m.q_l2_clip.threshold,
        rel_threshold=m.rel_l2_clip.threshold,
        norm_eps=m.v_norm.eps,
    )
    out = q.new_empty(g.shape)
    gated_rel_attention(
        qo,
        kc,
        vc,
        ro,
        g,
        s,
        out,
        block_table=bt,
        cache_seqlens=lens,
        cu_seqlens_q=cu,
        max_seqlen_q=t,
        num_actual_tokens=t,
        softmax_scale=m.scaling,
        window=m.sliding_window - 1 if m.is_sliding else -1,
    )
    return strict.linear(out, m.o_proj.weight)[None]


def _rms(x, w):
    return _Recompute.apply(lambda z, u: rms_norm(z, u, 1e-6), _norm, x, w)


def _layer(layer, hidden, blocks, attn_query, mlp_query, positions, masks, routes, bank, message_queries):
    x = hidden[0]
    stack = blocks[0].transpose(0, 1).contiguous()
    messages = None
    if bank is not None:
        buf = bank[0].transpose(0, 1).contiguous()
        messages = _mix(message_queries, buf[:-1], buf[-1])
    if layer.is_sliding:
        weights = layer.input_layernorm.weight[None]
    else:
        weights = torch.stack(
            [z.weight for z in (layer.q_input_layernorm, layer.k_input_layernorm, layer.v_input_layernorm)]
        )
    if attn_query is None:
        inputs = torch.stack([_rms(x, w) for w in weights])
    elif messages is None:
        inputs = _mix(attn_query, stack, x, weights)
    else:
        dest = _mix(attn_query, stack, x).expand(3, -1, -1)
        controllers = [layer.controllers[k] for k in ("attn", "k", "v")]
        inputs = _blend(dest, messages[:3], controllers, weights.expand(3, -1))

    streams = [z[None] for z in inputs]
    if len(streams) == 1:
        streams *= 3
    attn = _attention(layer.self_attn, streams, positions, masks["sliding" if layer.is_sliding else "full"])
    attn = _conv(layer.post_attention_convolution, attn, positions)
    if layer.is_block_boundary:
        blocks = torch.cat((blocks, hidden.unsqueeze(-2)), dim=2)
        stack = blocks[0].transpose(0, 1).contiguous()
        last, add = attn, None
    else:
        last, add = x, attn
    weight = layer.post_attention_layernorm.weight[None]
    mlp_input = _mix(mlp_query, stack, last, weight if messages is None else None, add)
    if messages is not None:
        mlp_input = _blend(mlp_input, messages[3:], [layer.controllers["mlp"]], weight)
    output = layer.mlp(mlp_input, routed_experts=routes)
    output = _conv(layer.post_mlp_convolution, output[0], positions)
    residual = attn.float() if layer.is_block_boundary else x.float() + attn.float()
    return (residual + output.float()).to(x.dtype)[None], blocks


def head(model: Inkling2LoopForCausalLM, hidden: Tensor) -> Tensor:
    """Return raw, softcapped FP32 logits for [tokens, hidden] trainer hidden states."""
    logits = strict.rows(lambda x: FP32OutputMatmulBF16Backward.apply(x, model.lm_head.weight), hidden)
    cap = model.config.final_logit_softcapping
    return torch.tanh(logits[:, : model.config.unpadded_vocab_size] / cap) * cap


@contextmanager
def exact(model: Inkling2LoopModel):
    """Use strict operations on this eager, single-rank model only. Keep the model private while active."""
    if not strict.ENABLED:
        raise ValueError("Set INKLING2_STRICT=1 before importing the trainer reference")
    if model.cp_context.cp_enabled or model.use_causal_tail or model.use_banded_window:
        raise ValueError("Exact comparison requires single-rank training with the default attention masks")
    if len(model.layers) != 24 or model.config.hidden_size != 2304 or model.config.num_experts_per_tok != 8:
        raise ValueError("Exact comparison only supports Inkling 2 Mini")
    if model.attn_res.output_query.dtype != torch.float32:
        raise ValueError("Load FP32 query parameters with conversion_chain(..., preserve_fp32_queries=True)")

    def check_document(module, args, kwargs):
        if kwargs["seq_lens"].numel() != 1:
            raise ValueError("Exact comparison requires a single document")

    def embed(module, x):
        if x.shape[0] != 1:
            raise ValueError("Exact comparison requires a single batch row")
        return _rms(x, module.weight)

    def final(module, query, blocks, hidden):
        stack = blocks[0].transpose(0, 1).contiguous()
        return _mix(query, stack, hidden[0], model.norm.weight[None])[:, :, None, :]

    with ExitStack() as changes:

        def replace(obj, attr, value):
            if attr in vars(obj):
                changes.callback(setattr, obj, attr, getattr(obj, attr))
            else:
                changes.callback(delattr, obj, attr)
            setattr(obj, attr, value)

        changes.callback(model.register_forward_pre_hook(check_document, with_kwargs=True).remove)
        replace(model.embed_norm, "forward", embed.__get__(model.embed_norm))
        replace(model.final_input, "forward", final.__get__(model.final_input))
        replace(model.norm, "forward", lambda x: x)
        for layer in model.layers:
            mlp = layer.mlp
            if not isinstance(mlp.token_dispatcher, LocalTokenDispatcher) or not isinstance(
                mlp.experts.compute, MXFP8ExpertCompute
            ):
                raise ValueError("Exact comparison requires local MXFP8 expert dispatch")
            dispatcher = _OrderedDispatcher(
                mlp.experts.num_experts, mlp.router.top_k, mlp.experts.token_group_alignment
            )
            replace(layer, "forward", _layer.__get__(layer))
            replace(mlp.router, "forward", _router.__get__(mlp.router))
            replace(mlp.experts, "activation", _SiTU)
            replace(mlp, "token_dispatcher", dispatcher)
        yield
