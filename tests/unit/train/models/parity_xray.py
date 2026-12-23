"""Three-stage Trainer <-> vLLM parity X-Ray diagnostic for `test_vllm_parity.py`.

Enable via `pytest tests/unit/train/models/test_vllm_parity.py -k <model> --xray -s`
(or `PRIME_RL_PARITY_XRAY=1`). Zero overhead when disabled.

Stage 1 — Post-Reload Weight Audit:
    Snapshots every vLLM parameter before and after `load_weights_checkpoint_layerwise`.
    Flags parameters that stayed identical to their pre-reload dummy init (silently dropped
    during layerwise reload, e.g. a `weight_loader` missing a `param` argument name) and diffs
    any parameters whose name/suffix matches the trainer `state_dict`.

Stage 2 — Layer-by-Layer Activation Diff:
    Hooks canonical stages (`embed`, `layer[i].attn`, `layer[i].mlp`, `layer[i]`, `final_norm`)
    on both trainer and vLLM for the same prompt tokens, automatically aligns vLLM's scheduled
    request order to the trainer's row order via `embed` input IDs, and prints `max |d|`,
    `mean |d|`, and cosine similarity per op to pinpoint the first diverging kernel or layer.

Stage 3 — Worst-Token Logprob Summary:
    Prints `max |d_lp|`, `mean |d_lp|`, `mismatch_kl`, and the top-5 worst token positions.
"""

from __future__ import annotations

import re
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Iterator

import torch
import torch.nn.functional as F

_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.(.+))?$")
_ATTN_NAMES = {"attn", "self_attn", "attention", "mixer"}
_MLP_NAMES = {"mlp", "moe", "feed_forward", "block_sparse_moe"}
_EMBED_NAMES = {"embed_tokens", "wte", "embed"}
_NORM_NAMES = {"norm", "final_norm", "ln_f"}


@dataclass
class WeightAuditResult:
    total_params: int = 0
    reloaded_params: int = 0
    stale_params: list[tuple[str, tuple[int, ...], float]] = field(default_factory=list)
    mismatched_params: list[tuple[str, str, tuple[int, ...], float]] = field(default_factory=list)
    scaled_params: list[tuple[str, str, float]] = field(default_factory=list)


@dataclass
class XRaySession:
    rows: list[list[int]]
    weight_audit: WeightAuditResult = field(default_factory=WeightAuditResult)
    vllm_acts: dict[str, torch.Tensor] = field(default_factory=dict)
    trainer_acts: dict[str, torch.Tensor] = field(default_factory=dict)
    vllm_input_ids: torch.Tensor | None = None
    trainer_input_ids: torch.Tensor | None = None

    @property
    def total_tokens(self) -> int:
        return sum(len(row) for row in self.rows)


def snapshot_params(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Copy every parameter on CPU float32 before reload to detect silent no-op reloads."""
    return {
        name: param.detach().float().cpu().clone()
        for name, param in model.named_parameters()
        if param.numel() > 0 and not param.is_meta
    }


def audit_reloaded_weights(
    model: torch.nn.Module,
    before: dict[str, torch.Tensor],
    state_dict: dict[str, torch.Tensor],
) -> WeightAuditResult:
    """Compare pre-reload vs post-reload vLLM parameters and direct-match trainer state_dict."""
    result = WeightAuditResult()
    sd_by_suffix: dict[str, list[tuple[str, torch.Tensor]]] = {}
    for k, v in state_dict.items():
        suffix = ".".join(k.split(".")[-3:])
        sd_by_suffix.setdefault(suffix, []).append((k, v))

    for name, param in model.named_parameters():
        if param.numel() == 0 or param.is_meta:
            continue
        result.total_params += 1
        after = param.detach().float().cpu()
        prev = before.get(name)
        changed = True
        if prev is not None and prev.shape == after.shape:
            if (after - prev).abs().max().item() == 0.0:
                changed = False
        if changed:
            result.reloaded_params += 1

        matched_key: str | None = None
        matched_tensor: torch.Tensor | None = None
        if name in state_dict and state_dict[name].shape == after.shape:
            matched_key, matched_tensor = name, state_dict[name]
        else:
            cands = [(k, v) for k, v in sd_by_suffix.get(".".join(name.split(".")[-3:]), []) if v.shape == after.shape]
            if len(cands) == 1:
                matched_key, matched_tensor = cands[0]

        if matched_tensor is not None and matched_key is not None:
            ref = matched_tensor.detach().float().cpu()
            diff = (after - ref).abs().max().item()
            if diff > 1e-2:
                # Distinguish intentional load-time pre-scaling (e.g. attn_res queries * d^-0.5)
                cos = F.cosine_similarity(after.reshape(-1), ref.reshape(-1), dim=0).item()
                if cos > 0.9999 and ref.norm().item() > 0:
                    ratio = after.norm().item() / ref.norm().item()
                    result.scaled_params.append((name, matched_key, ratio))
                else:
                    result.mismatched_params.append((name, matched_key, tuple(after.shape), diff))
            elif not changed:
                result.reloaded_params += 1
                changed = True

        if not changed:
            is_const_zero = after.abs().max().item() == 0.0
            is_const_one = (after - 1.0).abs().max().item() == 0.0
            if not (is_const_zero or is_const_one):
                result.stale_params.append((name, tuple(after.shape), after.abs().max().item()))

    return result


def _canonical_stage(module_name: str) -> str | None:
    """Map a trainer or vLLM submodule name to a shared stage label."""
    if not module_name:
        return None
    parts = module_name.split(".")
    tail = parts[-1]
    m = _LAYER_RE.search(module_name)
    if m is not None:
        layer_idx, sub = int(m.group(1)), m.group(2)
        if sub is None:
            return f"layer[{layer_idx}]"
        if sub in _ATTN_NAMES:
            return f"layer[{layer_idx}].attn"
        if sub in _MLP_NAMES:
            return f"layer[{layer_idx}].mlp"
        return None
    if tail in _EMBED_NAMES and len(parts) <= 3:
        return "embed"
    if tail in _NORM_NAMES and len(parts) <= 3:
        return "final_norm"
    return None


def _extract_hidden(output: object, total_tokens: int) -> torch.Tensor | None:
    """Pull the `[total_tokens, hidden]` activation tensor from a module forward output."""
    candidates: list[torch.Tensor] = []
    if isinstance(output, torch.Tensor):
        candidates.append(output)
    elif isinstance(output, (tuple, list)):
        for item in output:
            if isinstance(item, torch.Tensor):
                candidates.append(item)
    for t in candidates:
        if t.ndim == 2 and t.shape[0] == total_tokens and t.is_floating_point():
            return t.detach().float().cpu()
        if t.ndim == 3 and t.shape[0] * t.shape[1] == total_tokens and t.is_floating_point():
            return t.detach().reshape(total_tokens, -1).float().cpu()
    return None


@contextmanager
def capture_activations(
    model: torch.nn.Module,
    session: XRaySession,
    *,
    is_vllm: bool,
) -> Iterator[None]:
    """Attach forward hooks to canonical stages, recording activations matching `session.total_tokens`."""
    handles = []
    visit_counts: dict[str, int] = {}
    store = session.vllm_acts if is_vllm else session.trainer_acts
    total_tokens = session.total_tokens

    for name, module in model.named_modules():
        stage = _canonical_stage(name)
        if stage is None:
            continue

        def _make_hook(stage_label: str):
            def _hook(_mod, inp, out):
                h = _extract_hidden(out, total_tokens)
                if h is None:
                    return
                if stage_label == "embed" and inp and isinstance(inp[0], torch.Tensor):
                    ids = inp[0].detach().reshape(-1).cpu()
                    if ids.numel() == total_tokens:
                        if is_vllm:
                            session.vllm_input_ids = ids
                        else:
                            session.trainer_input_ids = ids
                v = visit_counts.get(stage_label, 0)
                visit_counts[stage_label] = v + 1
                key = stage_label if v == 0 else f"{stage_label}#p{v}"
                store[key] = h

            return _hook

        handles.append(module.register_forward_hook(_make_hook(stage)))

    try:
        yield
    finally:
        for h in handles:
            h.remove()


def _vllm_to_trainer_perm(session: XRaySession) -> torch.Tensor | None:
    """Compute token index permutation aligning vLLM's scheduled row order to trainer's `rows` order."""
    v_ids = session.vllm_input_ids
    if v_ids is None:
        return None
    t_ids = torch.tensor(sum(session.rows, []), dtype=v_ids.dtype)
    if torch.equal(v_ids, t_ids):
        return None
    # Match each row sequence as a contiguous slice inside v_ids
    v_list = v_ids.tolist()
    used = [False] * len(v_list)
    perm: list[int] = []
    for row in session.rows:
        rlen = len(row)
        found = -1
        for start in range(0, len(v_list) - rlen + 1):
            if not any(used[start : start + rlen]) and v_list[start : start + rlen] == row:
                found = start
                break
        if found < 0:
            return None
        for i in range(found, found + rlen):
            used[i] = True
            perm.append(i)
    return torch.tensor(perm, dtype=torch.long)


def _stage_sort_key(label: str) -> tuple[int, int, int, int]:
    base, _, pass_s = label.partition("#p")
    pass_idx = int(pass_s) if pass_s else 0
    if base == "embed":
        return (0, 0, 0, pass_idx)
    if base == "final_norm":
        return (2, 0, 0, pass_idx)
    m = re.match(r"layer\[(\d+)\](?:\.(attn|mlp))?$", base)
    if m:
        sub_ord = {"attn": 0, "mlp": 1, None: 2}[m.group(2)]
        return (1, int(m.group(1)), sub_ord, pass_idx)
    return (3, 0, 0, pass_idx)


def format_xray_report(
    case_name: str,
    session: XRaySession,
    trainer_lps: list[torch.Tensor],
    vllm_lps: list[torch.Tensor],
    rows: list[list[int]],
    div_threshold: float = 0.05,
) -> str:
    """Build a concise, human-readable 3-stage parity X-Ray report."""
    lines = [f"\n================ PARITY X-RAY: {case_name} ================"]

    wa = session.weight_audit
    lines.append(
        f"[Stage 1: Post-Reload Weight Audit] "
        f"reloaded={wa.reloaded_params}/{wa.total_params} | "
        f"stale={len(wa.stale_params)} | direct_mismatches={len(wa.mismatched_params)}"
        + (f" | pre_scaled={len(wa.scaled_params)}" if wa.scaled_params else "")
    )
    for name, shape, max_val in wa.stale_params[:12]:
        lines.append(
            f"  [STALE / NOT RELOADED] {name} shape={shape} (unchanged from dummy init, max|val|={max_val:.4e})"
        )
    if len(wa.stale_params) > 12:
        lines.append(f"  ... (+{len(wa.stale_params) - 12} more stale parameters)")
    for name, sd_key, shape, diff in wa.mismatched_params[:12]:
        lines.append(f"  [WEIGHT DIFF] {name} vs {sd_key} shape={shape} max|d|={diff:.4e}")

    perm = _vllm_to_trainer_perm(session)
    shared = sorted(set(session.trainer_acts) & set(session.vllm_acts), key=_stage_sort_key)
    align_note = ", row-order aligned" if perm is not None else ""
    lines.append(
        f"\n[Stage 2: Layer-by-Layer Activation Diff] "
        f"(matched stages={len(shared)}, tokens={session.total_tokens}{align_note})"
    )
    lines.append(f"  {'Stage':<20} | {'Shape':<14} | {'max |d|':>10} | {'mean |d|':>10} | {'cos_sim':>10} | Status")
    lines.append(f"  {'-' * 20}-+-{'-' * 14}-+-{'-' * 10}-+-{'-' * 10}-+-{'-' * 10}-+-{'-' * 18}")
    first_div_flagged = False
    for stage in shared:
        ta, va = session.trainer_acts[stage], session.vllm_acts[stage]
        if perm is not None and va.shape[0] == perm.numel():
            va = va[perm]
        if ta.shape != va.shape:
            lines.append(
                f"  {stage:<20} | {str(tuple(ta.shape)):<14} | {'shape!=vllm':>10} | {'':>10} | {'':>10} | SKIP ({tuple(va.shape)})"
            )
            continue
        diff = (ta - va).abs()
        max_d = diff.max().item()
        mean_d = diff.mean().item()
        cos = F.cosine_similarity(ta.reshape(-1), va.reshape(-1), dim=0).item()
        diverged = max_d > div_threshold or cos < 0.999
        if diverged and not first_div_flagged:
            status = "<-- FIRST DIVERGE"
            first_div_flagged = True
        elif diverged:
            status = "DIVERGED"
        else:
            status = "OK"
        lines.append(
            f"  {stage:<20} | {str(tuple(ta.shape)):<14} | {max_d:10.6f} | {mean_d:10.6f} | {cos:10.6f} | {status}"
        )

    t_cat = torch.cat(trainer_lps)
    v_cat = torch.cat(vllm_lps)
    deltas = (t_cat - v_cat).abs()
    kl = (torch.expm1(t_cat - v_cat) - (t_cat - v_cat)).mean().item()
    lines.append(
        f"\n[Stage 3: Logprob Summary] max|d_lp|={deltas.max().item():.4e} | "
        f"mean|d_lp|={deltas.mean().item():.4e} | mismatch_kl={kl:.4e}"
    )
    tok_meta: list[tuple[int, int, int]] = []
    for r_idx, row in enumerate(rows):
        for pos in range(1, len(row)):
            tok_meta.append((r_idx, pos, row[pos]))
    k = min(5, deltas.numel())
    top_vals, top_idxs = torch.topk(deltas, k)
    for val, idx_t in zip(top_vals.tolist(), top_idxs.tolist()):
        r_idx, pos, tok_id = tok_meta[idx_t]
        lines.append(
            f"  row={r_idx} pos={pos:>3} tok={tok_id:<6} | trainer_lp={t_cat[idx_t].item():8.4f} | "
            f"vllm_lp={v_cat[idx_t].item():8.4f} | |d|={val:.4e}"
        )
    lines.append("=" * 60)
    return "\n".join(lines)
