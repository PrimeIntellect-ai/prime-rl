"""Step-level MoE router load balancing for supervised training (SFT / pretrain).

Supports:
- Auxiliary-loss-free bias updates (`AuxLossFreeBalanceConfig`, Wang et al. 2024 / DeepSeek-V3)
- Soft-clamped Momentum Expert Bias Updates (`SMEBUBalanceConfig`, Arcee Trinity Large, arXiv 2602.17004)
- Quantile Balancing (`QuantileBalanceConfig`, Kimi K3 QB-H histogram and arXiv 2609.28053 QB-E exact)
- Optional sequence-wise auxiliary balance loss (`seq_aux_coeff`) and Load-Error Injection (`lei_coeff`)
"""

from collections import defaultdict
from typing import Any

import torch
import torch.distributed as dist
from torch import nn

from prime_rl.configs.components.trainer.moe import (
    AuxLossFreeBalanceConfig,
    MoEBalanceConfig,
    QuantileBalanceConfig,
    SMEBUBalanceConfig,
)
from prime_rl.trainer.activation_checkpointing import TokenChunkedCheckpointWrapper
from prime_rl.trainer.model import iter_moe_blocks
from prime_rl.trainer.models.layers.moe import MoE, TokenChoiceTopKRouter
from prime_rl.trainer.models.layers.moe_balancing import (
    aux_loss_free_bias_update,
    exact_quantile_biases,
    histogram_grid,
    histogram_quantile_biases,
    smebu_bias_update,
)
from prime_rl.trainer.vlm import get_language_model
from prime_rl.utils.logger import get_logger


class MoEBalancer:
    """Drives per-step MoE router selection-bias updates and optional auxiliary routing losses across a model's
    `TokenChoiceTopKRouter` layers that carry a persistent ``selection_bias`` buffer.

    Call ``__init__`` before ``torch.compile`` so router hooks and non-persistent statistics buffers are part of the
    compiled graph. Call ``update`` once per optimizer step, after ``ckpt_manager.wait_for_staging()`` so async
    checkpoints never race with updated biases.
    """

    def __init__(
        self,
        model: nn.Module,
        config: MoEBalanceConfig,
        seq_rows: int = 1,
        dp_cp_group: dist.ProcessGroup | None = None,
    ) -> None:
        self.config = config
        self.dp_cp_group = dp_cp_group

        all_moes = list(iter_moe_blocks(model))
        self.entries: list[tuple[int, MoE, TokenChoiceTopKRouter]] = [
            (layer_idx, moe, moe.router)
            for layer_idx, moe in enumerate(all_moes)
            if isinstance(moe.router, TokenChoiceTopKRouter) and moe.router.selection_bias is not None
        ]
        if all_moes and not self.entries:
            raise ValueError(
                "model.moe_balance requires MoE routers with a selection_bias buffer, but none of this model's "
                f"{len(all_moes)} MoE layers have one."
            )

        if config.seq_aux_coeff > 0 or config.lei_coeff > 0:
            balanced_moes = {moe for _, moe, _ in self.entries}
            if any(
                isinstance(layer, TokenChunkedCheckpointWrapper) and getattr(layer, "mlp", None) in balanced_moes
                for layer in get_language_model(model).layers
            ):
                raise ValueError(
                    "model.ac.token_chunk_size does not support model.moe_balance.seq_aux_coeff or lei_coeff: "
                    "those losses couple tokens across the micro-batch, while token chunking runs each MoE layer per "
                    "chunk."
                )

        self._smebu_momentum: list[torch.Tensor] = []
        self.loss_token_share = torch.ones((), device=next(model.parameters()).device)
        """The share of the current micro-batch's tokens that carry loss. Every router holds this tensor."""
        for _, _, router in self.entries:
            assert router.selection_bias is not None
            device = router.selection_bias.device
            router.register_buffer("loss_token_share", self.loss_token_share, persistent=False)
            router.balancing = True
            router.fast_kernels = config.fast_router_kernels
            router.seq_rows = seq_rows
            router.seq_aux_coeff = config.seq_aux_coeff
            router.lei_coeff = config.lei_coeff
            router.lei_bound = config.lei_bound

            if config.seq_aux_coeff > 0:
                router.register_buffer(
                    "seq_balance_stats",
                    torch.zeros(2, device=device),
                    persistent=False,
                )

            if isinstance(config, QuantileBalanceConfig):
                if router.top_k >= router.num_experts:
                    raise ValueError(
                        f"Quantile balancing requires top_k < num_experts, got top_k={router.top_k}, "
                        f"num_experts={router.num_experts}."
                    )
                if config.quantile_estimator == "histogram" and router.score_func not in ("sigmoid", "softmax"):
                    raise ValueError(
                        "Quantile histogram balancing requires router score_func in ('sigmoid', 'softmax') so scores "
                        f"lie in [0, 1], got {router.score_func!r}; set quantile_estimator = 'exact' instead."
                    )
                router.quantile_mode = config.quantile_estimator
                if config.quantile_estimator == "histogram":
                    router.register_buffer(
                        "quantile_hist",
                        torch.zeros(router.num_experts, config.quantile_bins, dtype=torch.int32, device=device),
                        persistent=False,
                    )
                else:
                    router.register_buffer(
                        "quantile_counts",
                        torch.zeros(router.num_experts, 1 << 16, dtype=torch.int32, device=device),
                        persistent=False,
                    )
            elif isinstance(config, SMEBUBalanceConfig):
                self._smebu_momentum.append(torch.zeros_like(router.selection_bias))

        skipped = len(all_moes) - len(self.entries)
        if self.entries:
            logger = get_logger()
            detail = f"type={config.type}"
            if isinstance(config, QuantileBalanceConfig):
                detail += f", quantile_estimator={config.quantile_estimator}"
            if config.seq_aux_coeff > 0:
                detail += f", seq_aux_coeff={config.seq_aux_coeff}"
            if config.lei_coeff > 0:
                detail += f", lei_coeff={config.lei_coeff}"
            skip_msg = f" (skipped {skipped} layer(s) without selection_bias)" if skipped else ""
            logger.info(f"Configured MoEBalancer ({detail}) on {len(self.entries)} MoE layer(s){skip_msg}")

    def set_loss_mask(self, loss_mask: torch.Tensor) -> None:
        """Scale the auxiliary losses of the next micro-batch to its loss tokens. ``loss_mask`` is on the CPU and
        covers the whole micro-batch, before context parallelism splits it."""
        self.loss_token_share.fill_(loss_mask.float().mean().item())

    def _all_reduce_sum(self, tensor: torch.Tensor) -> None:
        if self.dp_cp_group is not None:
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM, group=self.dp_cp_group)

    def _resolve_counts(self, expert_counts: torch.Tensor | None) -> list[torch.Tensor]:
        if expert_counts is not None:
            return [expert_counts[layer_idx] for layer_idx, _, _ in self.entries]
        counts = [moe.tokens_per_expert.to(torch.float64) for _, moe, _ in self.entries]
        for _, moe, _ in self.entries:
            moe.tokens_per_expert.zero_()
        if self.dp_cp_group is not None and counts:
            flat = torch.cat([c.reshape(-1) for c in counts])
            self._all_reduce_sum(flat)
            counts = [chunk.reshape(c.shape) for chunk, c in zip(flat.split([c.numel() for c in counts]), counts)]
        return counts

    def _update_aux_loss_free(self, expert_counts: torch.Tensor | None) -> dict[str, torch.Tensor]:
        assert isinstance(self.config, AuxLossFreeBalanceConfig)
        counts_per_layer = self._resolve_counts(expert_counts)
        for (_, _, router), counts in zip(self.entries, counts_per_layer):
            assert router.selection_bias is not None
            updated = aux_loss_free_bias_update(
                router.selection_bias,
                counts,
                update_rate=self.config.update_rate,
                center_bias=self.config.center_bias,
            )
            router.selection_bias.copy_(updated)
        return {}

    def _update_smebu(self, expert_counts: torch.Tensor | None) -> dict[str, torch.Tensor]:
        assert isinstance(self.config, SMEBUBalanceConfig)
        counts_per_layer = self._resolve_counts(expert_counts)
        for idx, ((_, _, router), counts) in enumerate(zip(self.entries, counts_per_layer)):
            assert router.selection_bias is not None
            updated, new_momentum = smebu_bias_update(
                router.selection_bias,
                self._smebu_momentum[idx],
                counts,
                update_rate=self.config.update_rate,
                momentum=self.config.momentum,
                scale=self.config.scale,
            )
            router.selection_bias.copy_(updated)
            self._smebu_momentum[idx].copy_(new_momentum)
        momentum_absmax = torch.stack([m.abs().max() for m in self._smebu_momentum]).max()
        return {"router/smebu/momentum_absmax": momentum_absmax}

    def _update_quantile_histogram(self) -> dict[str, torch.Tensor]:
        assert isinstance(self.config, QuantileBalanceConfig)
        groups: dict[tuple[int, int], list[TokenChoiceTopKRouter]] = defaultdict(list)
        for _, _, router in self.entries:
            groups[(router.num_experts, self.config.quantile_bins)].append(router)

        bin_widths: list[torch.Tensor] = []
        edge_shares: list[torch.Tensor] = []
        for routers in groups.values():
            stacked = torch.stack([router.quantile_hist for router in routers]).long()
            for router in routers:
                router.quantile_hist.zero_()
            self._all_reduce_sum(stacked)
            for router, hist in zip(routers, stacked):
                assert router.selection_bias is not None
                grid = histogram_grid(router.selection_bias)
                updated = histogram_quantile_biases(hist, grid, router.top_k)
                router.selection_bias.copy_(torch.where(hist.sum() > 0, updated, router.selection_bias))
                bin_widths.append((grid[1] - grid[0]) / hist.shape[1])
                edge_shares.append((hist[:, 0].sum() + hist[:, -1].sum()).float() / hist.sum().clamp(min=1).float())

        return {
            "router/qb/bin_width": torch.stack(bin_widths).mean(),
            "router/qb/edge_share": torch.stack(edge_shares).mean(),
        }

    def _update_quantile_exact(self) -> dict[str, torch.Tensor]:
        groups: dict[tuple[int, int], list[TokenChoiceTopKRouter]] = defaultdict(list)
        for _, _, router in self.entries:
            groups[(router.num_experts, router.top_k)].append(router)

        for (_, top_k), routers in groups.items():
            counts = [router.quantile_counts for router in routers]
            layer_totals: list[torch.Tensor] = []

            def _reduce(tensor: torch.Tensor) -> None:
                self._all_reduce_sum(tensor)
                if not layer_totals:
                    layer_totals.append(tensor.sum(dim=(-1, -2)))

            biases = exact_quantile_biases(counts, top_k, _reduce)
            for router, layer_bias, has_tokens in zip(routers, biases, layer_totals[0] > 0):
                assert router.selection_bias is not None
                router.quantile_counts.zero_()
                router.selection_bias.copy_(torch.where(has_tokens, layer_bias, router.selection_bias))
        return {}

    def _collect_seq_balance_metric(self) -> dict[str, torch.Tensor]:
        if self.config.seq_aux_coeff <= 0:
            return {}
        stats = torch.stack([router.seq_balance_stats for _, _, router in self.entries]).sum(dim=0)
        for _, _, router in self.entries:
            router.seq_balance_stats.zero_()
        self._all_reduce_sum(stats)
        return {"loss/seq_balance": stats[0] / stats[1].clamp(min=1e-12)}

    @torch.no_grad()
    def update(self, expert_counts: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        """Update every balanced router's ``selection_bias`` for the step that just finished and return device-resident
        scalar metrics for logging.

        Args:
            expert_counts: Optional ``(num_all_moes, num_experts)`` global-batch token counts already all-reduced
                across ``dp_cp_group`` (e.g. ``step_stats["expert_counts"]`` from ``run_micro_batches``). Used directly
                by ``aux_loss_free`` and ``smebu`` with zero extra collectives; when omitted, counts are read from
                ``moe.tokens_per_expert``, zeroed, and reduced across ``dp_cp_group``.
        """
        if not self.entries:
            return {}

        if isinstance(self.config, AuxLossFreeBalanceConfig):
            metrics = self._update_aux_loss_free(expert_counts)
        elif isinstance(self.config, SMEBUBalanceConfig):
            metrics = self._update_smebu(expert_counts)
        elif isinstance(self.config, QuantileBalanceConfig):
            if self.config.quantile_estimator == "histogram":
                metrics = self._update_quantile_histogram()
            else:
                metrics = self._update_quantile_exact()
        else:
            raise NotImplementedError(f"Unsupported MoE balance config: {self.config!r}")

        metrics.update(self._collect_seq_balance_metric())
        absmax = torch.stack([router.selection_bias.abs().max() for _, _, router in self.entries]).max()
        std = torch.stack([router.selection_bias.std() for _, _, router in self.entries]).mean()
        metrics["router/bias/absmax"] = absmax
        metrics["router/bias/std"] = std
        return metrics

    def state_dict(self) -> dict[str, Any]:
        """Return persistent step-level balancer state for checkpointing (currently SMEBU momentum)."""
        if isinstance(self.config, SMEBUBalanceConfig) and self._smebu_momentum:
            return {
                "smebu_momentum": {
                    str(layer_idx): momentum
                    for (layer_idx, _, _), momentum in zip(self.entries, self._smebu_momentum, strict=True)
                }
            }
        return {}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore checkpointed balancer state in-place."""
        saved = state_dict.get("smebu_momentum")
        if not isinstance(self.config, SMEBUBalanceConfig) or not isinstance(saved, dict):
            return
        for idx, (layer_idx, _, _) in enumerate(self.entries):
            if (loaded := saved.get(str(layer_idx))) is not None:
                target = self._smebu_momentum[idx]
                target.copy_(loaded.to(device=target.device, dtype=target.dtype))
