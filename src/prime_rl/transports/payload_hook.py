"""The env worker's write side of `prime_rl.transports.payload`: builds, encodes and keeps the
samples of a finished train episode."""

from __future__ import annotations

import threading
from collections.abc import Iterable
from types import SimpleNamespace
from typing import Any

import msgspec
import numpy as np
import verifiers.v1 as vf

from prime_rl.configs.blocks.algorithm import ActionLossType
from prime_rl.orchestrator.algo.base import iter_trainable_traces
from prime_rl.orchestrator.algo.routing import stamp_loss_routing
from prime_rl.orchestrator.trajectories import BranchSample, trace_to_samples
from prime_rl.transports.batch.materialize import _pack_routed_experts, _pack_sampler_support
from prime_rl.transports.batch.types import PAYLOAD_INFO_KEY, RoutedExperts, SampleBody, SamplerSupport
from prime_rl.transports.payload import PayloadServer, StoreClient, StoreWriter, payload_host
from prime_rl.utils.logger import get_logger

_encoder = msgspec.msgpack.Encoder()


def _encode_routed_experts(arr: np.ndarray | None, num_tokens: int) -> RoutedExperts | None:
    """The branch's router-replay array (`[tokens, layers, top_k]`) -> the transport
    `RoutedExperts` the trainer replays. Defensively realigns the token axis to `num_tokens`
    (the trainer asserts `routed_experts.shape[0] == len(token_ids)`): truncate if longer,
    zero-pad the tail if shorter. `Branch.routed_experts` already guarantees alignment, so this
    is a backstop."""
    if arr is None:
        return None
    arr = np.ascontiguousarray(arr)
    if arr.shape[0] > num_tokens:
        arr = arr[:num_tokens]
    elif arr.shape[0] < num_tokens:
        pad = np.zeros((num_tokens - arr.shape[0], *arr.shape[1:]), dtype=arr.dtype)
        arr = np.concatenate([arr, pad], axis=0)
    return RoutedExperts(data=arr.tobytes(), shape=list(arr.shape), dtype=str(arr.dtype))


def _encode_sampler_support(support: vf.SamplerSupport | None, num_tokens: int) -> SamplerSupport | None:
    """Encode a branch's sampler support for a fixed token count: rows past ``num_tokens`` are cut
    with their entries, missing rows are empty."""
    if support is None:
        return None
    ids, counts, replayed, logprobs = support.ids, support.counts, support.replayed, support.logprobs
    if len(counts) > num_tokens:
        counts, replayed = counts[:num_tokens], replayed[:num_tokens]
        size = int(counts.sum())
        ids, logprobs = ids[:size], logprobs[:size] if logprobs is not None else None
    elif len(counts) < num_tokens:
        missing = num_tokens - len(counts)
        counts = np.concatenate([counts, np.zeros(missing, dtype=np.int32)])
        replayed = np.concatenate([replayed, np.zeros(missing, dtype=np.bool_)])
    if int(counts.sum()) != len(ids) or (logprobs is not None and len(logprobs) != len(ids)):
        raise ValueError("Sampler support is not aligned to branch tokens")
    return SamplerSupport(
        ids=np.ascontiguousarray(ids, dtype=np.int32).tobytes(),
        counts=np.ascontiguousarray(counts, dtype=np.int32).tobytes(),
        replayed=np.ascontiguousarray(replayed, dtype=np.bool_).tobytes(),
        logprobs=np.ascontiguousarray(logprobs, dtype=np.float32).tobytes() if logprobs is not None else None,
    )


def _arrays(values: np.ndarray | None, dtype: type[np.generic]) -> bytes | None:
    return None if values is None else np.ascontiguousarray(values, dtype=dtype).tobytes()


def _version_counts(versions: np.ndarray, selected: np.ndarray) -> dict[str, int]:
    """How many of the ``selected`` tokens each policy version (see ``SampleBody.versions``) sampled."""
    values, counts = np.unique(versions[selected], return_counts=True)
    return {str(int(value)): int(count) for value, count in zip(values, counts)}


def encode_sample(sample: BranchSample) -> tuple[SampleBody, dict[str, Any]]:
    """A branch sample as the body an env worker keeps, and the summary the orchestrator
    decides with: its token count, which arrays it holds, and per loss component how many of
    its tokens each policy version sampled."""
    branch, num_tokens = sample.branch, len(sample.token_ids)
    branches = sample.branches or [branch]
    arrays = []
    for member in branches:
        n = len(member.token_ids)
        support = None
        try:
            support = _encode_sampler_support(member.sampler_support, n)
        except ValueError as error:
            # Keep routing rows: a train run that needs sampler evidence stops at the sink.
            get_logger().warning(f"Not keeping the sampling mask and top-k head of branch {member.index}: {error}")
        arrays.append(
            SimpleNamespace(
                input_ids=member.token_ids,
                routed_experts=_encode_routed_experts(member.routed_experts, n),
                sampler_support=support,
            )
        )
    body = SampleBody(
        token_ids=_arrays(sample.token_ids, np.int32),
        mask=_arrays(sample.mask, np.bool_),
        sampled=_arrays(sample.sampled, np.bool_),
        logprobs=_arrays(sample.logprobs, np.float32),
        versions=_arrays(sample.versions, np.int32),
        rl_weights=_arrays(sample.rl_weights, np.float32),
        ce_weights=_arrays(sample.ce_weights, np.float32),
        ref_kl_weights=_arrays(sample.ref_kl_weights, np.float32),
        ref_logprobs=_arrays(sample.ref_logprobs, np.float32),
        mm_token_type_ids=_arrays(sample.mm_token_type_ids, np.int32),
        mm_refs=sample.mm_refs,
        routed_experts=_pack_routed_experts(arrays),
        sampler_support=_pack_sampler_support(arrays),
        mutation_program=sample.mutation_program,
        kv_unit_block_size=sample.kv_unit_block_size,
    )
    rl = sample.mask if sample.rl_weights is None else sample.mask & (sample.rl_weights != 0)
    loss = {"rl": _version_counts(sample.versions, rl)}
    for name, weights in (("ce", sample.ce_weights), ("ref_kl", sample.ref_kl_weights)):
        if weights is not None and weights.any():
            loss[name] = _version_counts(sample.versions, weights != 0)
    summary: dict[str, Any] = {
        "num_tokens": num_tokens,
        "fields": sorted(_fields(body)),
        "trainable": _version_counts(sample.versions, sample.mask),
        "loss": loss,
    }
    if sample.unsafe_kv_cuts:
        summary["unsafe_kv_cuts"] = sample.unsafe_kv_cuts
    if sample.kv_unit_block_size is not None:
        summary["kv_unit_block_size"] = sample.kv_unit_block_size
    counts, offset = [], 0
    for member in branches:
        for node in member.nodes:
            count = int(np.count_nonzero(sample.mask[offset : offset + len(node.mask)]))
            offset += len(node.mask)
            if count:
                counts.append(count)
    summary["token_layout"] = counts
    if body.routed_experts is not None:
        summary |= {"routed_shape": body.routed_experts.shape[1:], "routed_dtype": body.routed_experts.dtype}
    if sample.mm_refs is not None:
        summary["images"] = [[image.offset, image.length] for image in sample.mm_refs.images]
    return body, summary


def _fields(body: SampleBody) -> set[str]:
    """The optional training arrays a body holds."""
    fields = {name for name in ("routed_experts", "sampler_support") if getattr(body, name) is not None}
    if body.sampler_support is not None:
        if np.frombuffer(body.sampler_support.replayed, dtype=np.bool_).any():
            fields.add("sampler_support_replayed")
        if body.sampler_support.logprobs is not None:
            fields.add("sampler_support_logprobs")
    return fields


class PayloadHook:
    """`prime_rl.env.set_episode_hook` hook: keep a finished train episode's samples."""

    def __init__(self, bind_address: str | None = None, store: StoreWriter | StoreClient | None = None):
        self._hosts = payload_host(bind_address)
        self._server: PayloadServer | StoreWriter | StoreClient | None = store
        self._lock = threading.Lock()

    @property
    def server(self) -> PayloadServer | StoreWriter | StoreClient:
        """The replica's sample store, which its sample server serves; without one, a
        server of this process's own, started on first use."""
        with self._lock:
            if self._server is None:
                self._server = PayloadServer(*self._hosts)
            return self._server

    def keep(self, episode: vf.Episode, action_loss_type: ActionLossType) -> None:
        """Keep the samples of the episode's trainable traces, their action tokens routed into
        ``action_loss_type``, and leave references to them in each trace's info. Every node's
        training arrays and loss streams go, so the final flush streams none of them."""
        stored: list[str] = []
        try:
            for _, trace in iter_trainable_traces([episode]):
                references: dict[str, dict[str, Any]] = {}
                for sample in trace_to_samples(trace):
                    stamp_loss_routing(sample, action_loss_type)
                    body, summary = encode_sample(sample)
                    key = f"{trace.id}-{sample.branch.index}"
                    self.server.put(key, _encoder.encode(body))
                    stored.append(key)
                    references[str(sample.branch.index)] = {"id": key, **summary}
                # Every trainable trace names its samples, even none: the orchestrator tells a
                # trace without samples from one whose worker kept nothing.
                trace.info[PAYLOAD_INFO_KEY] = {"url": self.server.url, "branches": references}
            for trace in episode.traces:
                for node in trace.nodes:
                    node.routed_experts = node.sampler_support = None
                    node.reference_logprobs = node.loss_weights = None
        except BaseException:
            # `discard` finds only references already in `trace.info`; free the rest here.
            for key in stored:
                self.server.delete(key)
            raise

    def discard(self, episode: vf.Episode) -> None:
        self.discard_keys(
            [
                reference["id"]
                for trace in episode.traces
                for reference in (trace.info.get(PAYLOAD_INFO_KEY) or {}).get("branches", {}).values()
            ]
        )

    def discard_keys(self, keys: Iterable[str]) -> None:
        if self._server is None:
            return
        for key in keys:
            self.server.delete(key)
