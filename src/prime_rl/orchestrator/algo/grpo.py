from __future__ import annotations

import asyncio
import math
from typing import TYPE_CHECKING

import numpy as np
import verifiers.v1 as vf
from verifiers.v1.trace import min_new_input_tokens

from prime_rl.configs.algorithm import (
    CosineLengthPenaltyScheduleConfig,
    GRPOAlgoConfig,
    LinearSubagentLengthPenaltyConfig,
)
from prime_rl.orchestrator.algo.base import Algorithm, iter_trainable_traces
from prime_rl.orchestrator.algo.routing import assign_advantages, trainable_nodes
from prime_rl.orchestrator.trajectories import iter_trainable_branches
from prime_rl.transports.batch.types import PAYLOAD_INFO_KEY
from prime_rl.utils.logger import get_logger

if TYPE_CHECKING:
    from renderers.base import Renderer

    from prime_rl.orchestrator.clients import InferenceClient


def _length_penalty_tokens(trace: vf.Trace, subagent_token_weight: float) -> tuple[float, float]:
    """Weighted output and new input tokens, counted once on trainable branches."""
    subagents: set[int] = set()
    successors: dict[int, list[int]] = {}
    for node_id, node in enumerate(trace.nodes):
        for link in node.semantic_parents:
            if link.type == "subagent_call":
                subagents.add(node_id)
            # Return, cancel, and message edges cross agent boundaries.
            if link.type in {"subagent_call", "continuation", "compaction_attempt", "compaction"}:
                successors.setdefault(link.node, []).append(node_id)
    pending = list(subagents)
    while pending:
        for child in successors.get(pending.pop(), []):
            if child not in subagents:
                subagents.add(child)
                pending.append(child)

    output_tokens = input_tokens = 0.0
    seen: set[int] = set()
    for branch in trace.branches:
        if not branch.trainable:
            continue
        # Compute increments before weighting: a discounted predecessor still
        # contributes its full history to the next call's prompt.
        for call, increment in min_new_input_tokens(branch.calls):
            if id(call) in seen:
                continue
            seen.add(id(call))
            weight = subagent_token_weight if call.node in subagents else 1.0
            output_tokens += weight * call.usage.completion_tokens
            input_tokens += weight * increment
    return output_tokens, input_tokens


def schedule_scale(schedule: CosineLengthPenaltyScheduleConfig | None, episodes: list[vf.Episode]) -> float:
    """The length penalty's multiplier for a group: 1 without a schedule, else the schedule at the step that
    dispatched the group's rollouts (the earliest, should they differ). A group with no dispatch step on record
    gets the full penalty."""
    if schedule is None:
        return 1.0
    steps = [work.step for episode in episodes if (work := getattr(episode.run, "work", None)) is not None]
    return schedule.scale(min(steps)) if steps else schedule.max_scale


class GRPOAlgorithm(Algorithm):
    """Group Relative Policy Optimization: sample a group of rollouts from the
    policy per example; credit = reward minus the group mean (optionally
    length-shaped); action tokens feed the ``rl`` loss."""

    def __init__(self, config: GRPOAlgoConfig, clients: InferenceClient):
        super().__init__(config, clients)
        self.length_penalty = config.length_penalty
        self.fallback_reward = config.fallback_reward
        self.conditional_prefix = config.conditional_prefix
        self.zero_on_timeout = config.zero_on_timeout
        self.length_weighted_baseline = config.length_weighted_baseline
        self.loss_aggregation = config.loss_aggregation
        self._binary_group_ema: float = 0.0
        self._binary_group_count: int = 0
        self._prefixed_pos_ema: float = 0.0
        self._prefixed_pos_groups: int = 0
        self.renderer: Renderer | None = None

    async def setup(self) -> None:
        if self.conditional_prefix is not None:
            self._ensure_renderer()

    def _ensure_renderer(self) -> Renderer:
        if self.renderer is None:
            from renderers.base import create_renderer, load_tokenizer

            self.renderer = create_renderer(
                load_tokenizer(self.clients.model_name), self.clients.train_client.renderer
            )
        return self.renderer

    def reconfigure(self, config: GRPOAlgoConfig) -> None:
        self.length_penalty = config.length_penalty
        self.fallback_reward = config.fallback_reward
        self.conditional_prefix = config.conditional_prefix

    async def score_group(self, episodes: list[vf.Episode]) -> None:
        import torch  # only the trainer-side extras ship torch; an eval process never scores a group

        traces = [trace for _, trace in iter_trainable_traces(episodes)]
        if self.zero_on_timeout:
            for trace in traces:
                if trace.is_timeout:
                    trace.rewards.clear()
                    trace.record_reward("reward", 0.0, weight=1.0)
        rewards = torch.tensor([trace.reward for trace in traces], dtype=torch.float32)
        fallback = self.fallback_reward
        use_fallback = False
        if fallback is not None and traces:
            use_fallback = not any(trace.reward >= fallback.threshold for trace in traces)
            is_binary_group = 0.0 if use_fallback else 1.0
            if self._binary_group_count == 0:
                self._binary_group_ema = is_binary_group
            else:
                decay = fallback.anneal_ema_decay
                self._binary_group_ema = decay * self._binary_group_ema + (1.0 - decay) * is_binary_group
            self._binary_group_count += 1
            effective_weight = fallback.weight * ((1.0 - self._binary_group_ema) ** fallback.anneal_power)

            raw_scores = [
                0.0
                if (self.zero_on_timeout and trace.is_timeout) or trace.metrics.get(fallback.metric) is None
                else float(trace.metrics[fallback.metric])
                for trace in traces
            ]
            snr_pass = (
                max(raw_scores) >= fallback.min_max_score
                and (max(raw_scores) - min(raw_scores)) >= fallback.min_spread
            )
            for trace, raw in zip(traces, raw_scores, strict=True):
                trace.record_metric("binary_reward", trace.reward)
                trace.record_metric("fallback_reward_active", 1.0 if use_fallback else 0.0)
                trace.record_metric("fallback_reward_weight", effective_weight)
                trace.record_metric("fallback_binary_group_ema", self._binary_group_ema)
                if use_fallback:
                    if snr_pass:
                        rescaled = max(0.0, (raw - fallback.floor) / (1.0 - fallback.floor))
                        score = rescaled ** fallback.exponent
                    else:
                        score = 0.0
                    trace.rewards.clear()
                    trace.record_reward("reward", score, weight=effective_weight)
            if use_fallback:
                rewards = torch.tensor([trace.reward for trace in traces], dtype=torch.float32)
        length_penalty = (
            None
            if (use_fallback and fallback is not None and fallback.disable_length_penalty)
            else self.length_penalty
        )
        if length_penalty is None:
            shaped_rewards = rewards
        else:
            subagent_weight = (
                length_penalty.subagent_token_weight
                if isinstance(length_penalty, LinearSubagentLengthPenaltyConfig)
                else 1.0
            )
            token_counts = [_length_penalty_tokens(trace, subagent_weight) for trace in traces]
            output = torch.tensor([output for output, _ in token_counts], dtype=rewards.dtype)
            input = torch.tensor([input for _, input in token_counts], dtype=rewards.dtype)
            turns = torch.tensor(
                [
                    len(
                        {
                            id(node)
                            for branch in trace.branches
                            if branch.trainable
                            for node in branch.nodes
                            if node.sampled
                        }
                    )
                    for trace in traces
                ],
                dtype=rewards.dtype,
            )
            penalty_frac = (
                length_penalty.num_output_tokens_weight * (output / output.max().clamp(min=1))
                + length_penalty.num_input_tokens_weight * (input / input.max().clamp(min=1))
                + length_penalty.num_turns_weight * (turns / turns.max().clamp(min=1))
            )
            scale = schedule_scale(length_penalty.schedule, episodes)
            penalty = scale * rewards.mean() * penalty_frac
            shaped_rewards = rewards - penalty
            for trace, pen in zip(traces, penalty.tolist(), strict=True):
                trace.info["length_penalty_scale"] = scale
                trace.record_metric("length_penalty_scale", scale)
                trace.record_metric("length_penalty", pen)
        baseline = shaped_rewards.mean()
        if self.length_weighted_baseline:
            lengths = torch.tensor(
                [sum(int(np.count_nonzero(node.mask)) for node in trainable_nodes(trace)) for trace in traces],
                dtype=rewards.dtype,
            )
            baseline = (lengths * shaped_rewards).sum() / lengths.sum()
        advantages = shaped_rewards - baseline
        advantage_list = advantages.tolist()
        promoted_zero_group: set[int] = set()
        cfg_cp = self.conditional_prefix
        if (
            cfg_cp is not None
            and cfg_cp.zero_group_advantage is not None
            and traces
            and all(abs(a) == 0.0 for a in advantage_list)
            and max(trace.reward for trace in traces) < cfg_cp.zero_group_reward_threshold
        ):
            under_cap = (
                cfg_cp.max_global_prefixed_positive_fraction is None
                or self._prefixed_pos_groups == 0
                or self._prefixed_pos_ema <= cfg_cp.max_global_prefixed_positive_fraction
            )
            if under_cap:
                zero_cands: list[tuple[float, int]] = []
                for idx_t, trace in enumerate(traces):
                    if trace.is_timeout:
                        continue
                    raw = trace.info.get(cfg_cp.info_key)
                    if not (isinstance(raw, str) and raw.strip()):
                        continue
                    score = 0.0
                    if cfg_cp.zero_group_rank_metric is not None:
                        val = trace.metrics.get(cfg_cp.zero_group_rank_metric)
                        score = float(val) if val is not None else float("-inf")
                    zero_cands.append((score, idx_t))
                zero_cands.sort(key=lambda item: (-item[0], item[1]))
                for _, idx_t in zero_cands[: cfg_cp.zero_group_max_traces]:
                    advantage_list[idx_t] = float(cfg_cp.zero_group_advantage)
                    promoted_zero_group.add(idx_t)

        for trace, advantage in zip(traces, advantage_list, strict=True):
            assign_advantages(trace, advantage)
        if cfg_cp is not None and traces:
            await self._apply_conditional_prefixes(traces, advantage_list, promoted_zero_group=promoted_zero_group)
        nodes = [node for trace in traces for node in trainable_nodes(trace)]
        if self.loss_aggregation == "prompt" and nodes:
            # rl weight 1/T_q per token: each group's weights sum to 1, and the trainer divides the
            # rl loss by the sum of rl weights, i.e. the number of groups.
            weight = 1.0 / sum(int(np.count_nonzero(node.mask)) for node in nodes)
            for node in nodes:
                rl = np.where(np.asarray(node.mask, dtype=bool), weight, 0.0).astype(np.float32)
                node.loss_weights = {**(node.loss_weights or {}), "rl": rl}

    @staticmethod
    def _plan_prefixed_branch(
        branch: vf.Branch,
        prefix_ids: list[int],
        reminder_interval_tokens: int | None,
    ) -> tuple[list[int], list[int]]:
        """Build the flat prefixed token sequence for ``branch`` and return the
        node indices (within ``branch.nodes``) where periodic reminders are appended."""
        flat: list[int] = [*prefix_ids]
        reminder_nodes: list[int] = []
        since_rem = len(prefix_ids)
        last_idx = len(branch.nodes) - 1
        for k, node in enumerate(branch.nodes):
            toks = np.asarray(node.token_ids, dtype=np.int32).tolist()
            flat.extend(toks)
            since_rem += len(toks)
            if (
                reminder_interval_tokens is not None
                and k > 0
                and k < last_idx
                and not node.sampled
                and not np.any(node.mask)
                and since_rem >= reminder_interval_tokens
            ):
                flat.extend(prefix_ids)
                reminder_nodes.append(k)
                since_rem = 0
        return flat, reminder_nodes

    @staticmethod
    def _append_prefixed_twin(
        trace: vf.Trace,
        branches: list[tuple[vf.Branch, np.ndarray]],
        prefix_ids: list[int],
        reminder_nodes_per_branch: list[list[int]],
        scored_logprobs: list[list[float]],
        twin_advantage: float,
    ) -> list[float]:
        """Append a disjoint prefixed twin branch chain to ``trace.nodes`` (preserving
        the original bare branch untouched) and return per-token logprob deltas."""
        prefix_arr = np.asarray(prefix_ids, dtype=np.int32)
        prefix_mask = np.zeros(len(prefix_ids), dtype=np.bool_)
        node_to_old_idx = {id(node): idx for idx, node in enumerate(trace.nodes)}
        calls_by_node: dict[int, list[vf.ModelCall]] = {}
        for call in trace.calls:
            if call.node is not None:
                calls_by_node.setdefault(call.node, []).append(call)

        deltas: list[float] = []
        for (branch, eff_mask), rem_nodes, full_lp in zip(
            branches, reminder_nodes_per_branch, scored_logprobs, strict=True
        ):
            rem_set = set(rem_nodes)
            vals = np.asarray(full_lp, dtype=np.float32)
            offset_scored = 0
            offset_eff = 0
            parent_idx: int | None = None
            for k, node in enumerate(branch.nodes):
                orig_toks = np.asarray(node.token_ids, dtype=np.int32)
                orig_len = len(orig_toks)
                orig_mask = np.asarray(eff_mask[offset_eff : offset_eff + orig_len], dtype=np.bool_)
                offset_eff += orig_len
                orig_is_content = np.asarray(node.is_content, dtype=np.bool_) if len(node.is_content) else np.zeros(0, dtype=np.bool_)

                toks = orig_toks
                mask = orig_mask
                is_content = orig_is_content
                loss_weights = (
                    {name: np.asarray(w, dtype=np.float32) for name, w in node.loss_weights.items()}
                    if node.loss_weights
                    else None
                )
                if k == 0:
                    toks = np.concatenate([prefix_arr, toks])
                    mask = np.concatenate([prefix_mask, mask])
                    if len(is_content):
                        is_content = np.concatenate([prefix_mask, is_content])
                    if loss_weights is not None:
                        loss_weights = {
                            name: np.concatenate([np.zeros(len(prefix_ids), dtype=np.float32), w])
                            for name, w in loss_weights.items()
                        }
                if k in rem_set:
                    toks = np.concatenate([toks, prefix_arr])
                    mask = np.concatenate([mask, prefix_mask])
                    if len(is_content):
                        is_content = np.concatenate([is_content, prefix_mask])
                    if loss_weights is not None:
                        loss_weights = {
                            name: np.concatenate([w, np.zeros(len(prefix_ids), dtype=np.float32)])
                            for name, w in loss_weights.items()
                        }

                end_scored = offset_scored + len(toks)
                node_lp: np.ndarray | None = None
                node_adv: np.ndarray | None = None
                if mask.any():
                    node_lp = vals[offset_scored:end_scored][mask]
                    node_adv = np.full(int(np.count_nonzero(mask)), twin_advantage, dtype=np.float32)
                    if node.logprobs is not None and len(node.logprobs) == len(node_lp):
                        deltas.extend((node_lp - np.asarray(node.logprobs, dtype=np.float32)).tolist())
                offset_scored = end_scored

                new_idx = len(trace.nodes)
                twin_node = node.model_copy(
                    update={
                        "parent": parent_idx,
                        "semantic_parents": [],
                        "token_ids": toks,
                        "renderer_token_ids": np.zeros(0, dtype=np.int32),
                        "mask": mask,
                        "is_content": is_content,
                        "logprobs": node_lp,
                        "advantages": node_adv,
                        "reference_logprobs": None,
                        "trainer_logprobs": None,
                        "entropies": None,
                        "loss_weights": loss_weights,
                        "routed_experts": None,
                        "sampler_support": None,
                    }
                )
                trace.nodes.append(twin_node)
                old_idx = node_to_old_idx.get(id(node))
                if old_idx is not None:
                    for call in calls_by_node.get(old_idx, ()):
                        trace.calls.append(call.model_copy(update={"node": new_idx}))
                parent_idx = new_idx
        return deltas

    async def _apply_conditional_prefixes(
        self,
        traces: list[vf.Trace],
        advantages: list[float],
        *,
        promoted_zero_group: set[int] | None = None,
    ) -> None:
        promoted_zero_group = promoted_zero_group or set()
        cfg = self.conditional_prefix
        assert cfg is not None
        renderer = self._ensure_renderer()

        has_prefix: set[int] = set()
        # Each candidate: (trace_idx, prefix_text, mode ["inplace"|"twin"], bare_adv_after, twin_adv)
        pos_candidates: list[tuple[int, str, str, float, float]] = []
        neg_twin_candidates: list[tuple[float, int, str, float, float]] = []
        positive_indices = [i for i, adv in enumerate(advantages) if adv > 0.0]

        for i, (trace, adv) in enumerate(zip(traces, advantages, strict=True)):
            raw = trace.info.get(cfg.info_key)
            if not (isinstance(raw, str) and raw.strip()):
                continue
            text = raw.strip()
            has_prefix.add(i)
            if i in promoted_zero_group:
                if cfg.zero_group_bare_advantage is not None:
                    pos_candidates.append((i, text, "twin", float(cfg.zero_group_bare_advantage), float(adv)))
                else:
                    pos_candidates.append((i, text, "inplace", float(adv), float(adv)))
            elif adv > 0.0 or not cfg.positive_only:
                if adv > 0.0 and cfg.positive_twin_bare_advantage is not None:
                    b_adv = -float(cfg.positive_twin_bare_advantage)
                    t_adv = float(adv + cfg.positive_twin_bare_advantage)
                    pos_candidates.append((i, text, "twin", b_adv, t_adv))
                else:
                    pos_candidates.append((i, text, "inplace", float(adv), float(adv)))
            elif adv < 0.0 and cfg.negative_twin_advantage_scale is not None and not trace.is_timeout:
                rank_val = float(adv)
                if cfg.negative_twin_rank_metric is not None:
                    mval = trace.metrics.get(cfg.negative_twin_rank_metric)
                    rank_val = float(mval) if mval is not None else float("-inf")
                twin_adv = float(cfg.negative_twin_advantage_scale) * abs(float(adv))
                neg_twin_candidates.append((rank_val, i, text, float(adv), twin_adv))

        if cfg.max_positive_fraction is not None and cfg.positive_only and positive_indices:
            cap = math.floor(len(positive_indices) * cfg.max_positive_fraction)
            pos_candidates.sort(key=lambda item: (-advantages[item[0]], item[0]))
            pos_candidates = pos_candidates[:cap]

        neg_twin_candidates.sort(key=lambda item: (-item[0], item[1]))
        neg_selected = [
            (i, text, "twin", bare_adv, twin_adv)
            for _, i, text, bare_adv, twin_adv in neg_twin_candidates[: cfg.negative_twin_max_traces]
        ]

        candidates = [*pos_candidates, *neg_selected]

        skipped_length: set[int] = set()
        skipped_error: set[int] = set()
        applied: set[int] = set()
        twin_applied: set[int] = set()
        applied_advs: dict[int, tuple[float, float]] = {}  # trace_idx -> (bare_adv, prefixed_adv)
        deltas_by_trace: dict[int, list[float]] = {}

        # Prepare per-trace (prefix_ids, branches, flat_plans, reminder_nodes) before concurrent prefill scoring.
        work: list[tuple[int, str, float, float, list[int], list[tuple[vf.Branch, np.ndarray]], list[list[int]], list[list[int]]]] = []
        for i, prefix_text, mode, bare_adv_after, twin_adv in candidates:
            trace = traces[i]
            branch_pairs = list(iter_trainable_branches(trace))
            if not branch_pairs or any(not b.nodes or b.nodes[0].sampled for b, _ in branch_pairs):
                continue
            prefix_ids = list(
                renderer.render_ids([{"role": "system", "content": prefix_text}], add_generation_prompt=False)
            )
            if not prefix_ids:
                continue
            flat_plans: list[list[int]] = []
            rem_plans: list[list[int]] = []
            for b, _ in branch_pairs:
                flat, rem_nodes = self._plan_prefixed_branch(b, prefix_ids, cfg.reminder_interval_tokens)
                flat_plans.append(flat)
                rem_plans.append(rem_nodes)
            if cfg.max_total_tokens is not None and any(len(flat) > cfg.max_total_tokens for flat in flat_plans):
                skipped_length.add(i)
                continue
            work.append((i, mode, bare_adv_after, twin_adv, prefix_ids, branch_pairs, flat_plans, rem_plans))

        async def _score_trace(flat_plans: list[list[int]]) -> list[list[float]]:
            return list(await asyncio.gather(*(self.clients.score(flat) for flat in flat_plans)))

        if work:
            results = await asyncio.gather(
                *(_score_trace(flat_plans) for _, _, _, _, _, _, flat_plans, _ in work),
                return_exceptions=True,
            )
            for (i, mode, bare_adv_after, twin_adv, prefix_ids, branch_pairs, flat_plans, rem_plans), res in zip(
                work, results, strict=True
            ):
                trace = traces[i]
                if isinstance(res, BaseException):
                    skipped_error.add(i)
                    get_logger().warning(
                        f"conditional_prefix: prefill score failed for trace {trace.id!r}; keeping un-prefixed: {res}"
                    )
                    continue
                if any(len(lp) != len(flat) for flat, lp in zip(flat_plans, res, strict=True)):
                    skipped_error.add(i)
                    get_logger().warning(
                        f"conditional_prefix: logprob length mismatch for trace {trace.id!r}; keeping un-prefixed"
                    )
                    continue

                if mode == "twin":
                    # Update bare branch advantage first (only touches original nodes before appending twin).
                    if bare_adv_after != advantages[i]:
                        assign_advantages(trace, bare_adv_after)
                    deltas_by_trace[i] = self._append_prefixed_twin(
                        trace, branch_pairs, prefix_ids, rem_plans, res, twin_adv
                    )
                    applied.add(i)
                    twin_applied.add(i)
                    applied_advs[i] = (bare_adv_after, twin_adv)
                    continue

                # In-place prefixing (with optional periodic reminders).
                prefix_arr = np.asarray(prefix_ids, dtype=np.int32)
                prefix_mask = np.zeros(len(prefix_ids), dtype=np.bool_)
                seen_roots: set[int] = set()
                seen_rems: set[int] = set()
                branches = [b for b, _ in branch_pairs]
                for branch, rem_nodes in zip(branches, rem_plans, strict=True):
                    root = branch.nodes[0]
                    if id(root) not in seen_roots:
                        seen_roots.add(id(root))
                        root.token_ids = np.concatenate([prefix_arr, np.asarray(root.token_ids, dtype=np.int32)])
                        root.mask = np.concatenate([prefix_mask, np.asarray(root.mask, dtype=np.bool_)])
                        if len(root.is_content):
                            root.is_content = np.concatenate([prefix_mask, np.asarray(root.is_content, dtype=np.bool_)])
                        if root.loss_weights:
                            root.loss_weights = {
                                name: np.concatenate(
                                    [np.zeros(len(prefix_ids), dtype=np.float32), np.asarray(w, dtype=np.float32)]
                                )
                                for name, w in root.loss_weights.items()
                            }
                    for k in rem_nodes:
                        rnode = branch.nodes[k]
                        if id(rnode) in seen_rems:
                            continue
                        seen_rems.add(id(rnode))
                        rnode.token_ids = np.concatenate([np.asarray(rnode.token_ids, dtype=np.int32), prefix_arr])
                        rnode.mask = np.concatenate([np.asarray(rnode.mask, dtype=np.bool_), prefix_mask])
                        if len(rnode.is_content):
                            rnode.is_content = np.concatenate(
                                [np.asarray(rnode.is_content, dtype=np.bool_), prefix_mask]
                            )
                        if rnode.loss_weights:
                            rnode.loss_weights = {
                                name: np.concatenate(
                                    [np.asarray(w, dtype=np.float32), np.zeros(len(prefix_ids), dtype=np.float32)]
                                )
                                for name, w in rnode.loss_weights.items()
                            }

                updated_nodes: set[int] = set()
                deltas: list[float] = []
                for branch, full_logprobs in zip(branches, res, strict=True):
                    vals = np.asarray(full_logprobs, dtype=np.float32)
                    offset = 0
                    for node in branch.nodes:
                        end = offset + len(node.token_ids)
                        mask = np.asarray(node.mask, dtype=bool)
                        if mask.any() and id(node) not in updated_nodes:
                            new_lp = vals[offset:end][mask]
                            if node.logprobs is not None and len(node.logprobs) == len(new_lp):
                                deltas.extend((new_lp - np.asarray(node.logprobs, dtype=np.float32)).tolist())
                            node.logprobs = new_lp
                            updated_nodes.add(id(node))
                        offset = end
                deltas_by_trace[i] = deltas

                if PAYLOAD_INFO_KEY in trace.info and isinstance(trace.info[PAYLOAD_INFO_KEY], dict):
                    payload_info = dict(trace.info[PAYLOAD_INFO_KEY])
                    if isinstance(payload_info.get("branches"), dict):
                        rem_branches = {
                            k: v
                            for k, v in payload_info["branches"].items()
                            if k not in {str(b.index) for b in branches}
                        }
                        payload_info["branches"] = rem_branches
                        trace.info[PAYLOAD_INFO_KEY] = payload_info

                applied.add(i)
                applied_advs[i] = (bare_adv_after, twin_adv)

        # If a zero-group-promoted trace failed prefixing (length/error), revert its advantage to 0.0
        # so an un-prefixed failing rollout is never reinforced on the bare prompt.
        for i in promoted_zero_group:
            if i not in applied:
                advantages[i] = 0.0
                assign_advantages(traces[i], 0.0)

        # Track global EMA of positive-advantage branches that are prefixed (bare vs prefixed positives).
        bare_pos_count = sum(1 for i, adv in enumerate(advantages) if adv > 0.0 and i not in applied)
        prefixed_pos_count = sum(
            1 for i in applied if (i in twin_applied or advantages[i] > 0.0)
        )
        total_pos = bare_pos_count + prefixed_pos_count
        if total_pos > 0:
            group_prefixed_pos_frac = prefixed_pos_count / float(total_pos)
            if self._prefixed_pos_groups == 0:
                self._prefixed_pos_ema = group_prefixed_pos_frac
            else:
                self._prefixed_pos_ema = (
                    cfg.ema_decay * self._prefixed_pos_ema + (1.0 - cfg.ema_decay) * group_prefixed_pos_frac
                )
            self._prefixed_pos_groups += 1

        for i, (trace, adv) in enumerate(zip(traces, advantages, strict=True)):
            was_applied = i in applied
            was_twin = i in twin_applied
            trace.record_metric("conditional_prefix/applied", 1.0 if was_applied else 0.0)
            trace.record_metric("conditional_prefix/twin_applied", 1.0 if was_twin else 0.0)
            trace.record_metric("conditional_prefix/has_prefix", 1.0 if i in has_prefix else 0.0)
            trace.record_metric("conditional_prefix/skipped_length", 1.0 if i in skipped_length else 0.0)
            trace.record_metric("conditional_prefix/skipped_error", 1.0 if i in skipped_error else 0.0)
            trace.record_metric(
                "conditional_prefix/zero_group_promoted",
                1.0 if (i in promoted_zero_group and was_applied) else 0.0,
            )
            trace.record_metric("conditional_prefix/prefixed_pos_ema", float(self._prefixed_pos_ema))
            if i in deltas_by_trace and deltas_by_trace[i]:
                d_arr = np.asarray(deltas_by_trace[i], dtype=np.float64)
                trace.record_metric("conditional_prefix/delta_logp_mean", float(d_arr.mean()))
                trace.record_metric("conditional_prefix/delta_logp_p95", float(np.percentile(d_arr, 95)))
            if was_twin:
                b_a, p_a = applied_advs[i]
                trace.record_metric("conditional_prefix/adv_bare", float(b_a))
                trace.record_metric("conditional_prefix/adv_prefixed", float(p_a))
            elif was_applied:
                trace.record_metric("conditional_prefix/adv_prefixed", float(applied_advs[i][1]))
            else:
                trace.record_metric("conditional_prefix/adv_bare", float(adv))
