"""AsyncLLM resumable multi-turn streaming session manager for HTTP KV-cache programming.

Exposes multi-turn stateful sessions over vLLM v1's native `StreamingInput` + `resumable=True`
pipeline so an external controller (e.g. `verifiers` v1 `KVSessionController`) can:
  1. Start or resume a session turn with exact token IDs (`/kv_lab/session/turn`).
  2. Park the request in `WAITING_FOR_STREAMING_REQ` while retaining live GPU KV blocks.
  3. Execute arbitrary atomic GPU probes & KV mutations via `/kv_lab_rpc` between turns.
  4. Close the session cleanly (`/kv_lab/session/close`), immediately freeing all KV blocks.
"""

from __future__ import annotations

import asyncio
import base64
import time
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, AsyncGenerator
from weakref import WeakValueDictionary

import numpy as np

if TYPE_CHECKING:
    from vllm import SamplingParams
    from vllm.engine.protocol import EngineClient, StreamingInput
    from vllm.outputs import RequestOutput


def _encode_routed_experts(arr: np.ndarray, start: int = 0) -> dict[str, Any]:
    arr = np.ascontiguousarray(arr)
    return {
        "data": base64.b64encode(arr).decode("ascii"),
        "shape": list(arr.shape),
        "dtype": arr.dtype.name,
        "start": int(start),
    }


def _encode_turn_routes(
    routes: np.ndarray,
    *,
    computed_end: int,
    turn_rows: int,
    per_turn: bool,
    binary: bool = False,
) -> dict[str, Any]:
    """Slice *before* serialization, even if vLLM concatenated prior turns.

    The parked cursor excludes the last, not-yet-computed sample. The previous
    logical length may differ from this physical cursor after a cache edit.
    """
    if per_turn and len(routes) > turn_rows:
        routes = routes[len(routes) - turn_rows :]
    start = max(computed_end - len(routes), 0)
    if binary:
        # The array stays alive until the endpoint encodes this result. Use
        # one MessagePack bin, with no intermediate bytes or ASCII expansion.
        return {
            "data": memoryview(np.ascontiguousarray(routes)),
            "encoding": "raw",
            "dtype": routes.dtype.name,
            "shape": list(routes.shape),
            "start": start,
        }
    return _encode_routed_experts(routes, start=start)


def _release_turn_routes(engine_client: Any, session_id: str, internal_id: str | None) -> None:
    """Drop only a completed, opted-in session's cumulative frontend history.

    AsyncLLM v0.35 retains every chunk even after delivery of a streaming
    completion. Run on its event loop under the session lock before any next
    input. Other engines can omit this optimization and still send the tail.
    """
    processor = getattr(engine_client, "output_processor", None)
    states = getattr(processor, "request_states", None)
    if not internal_id or not isinstance(states, dict):
        return
    state = states.get(internal_id)
    if getattr(state, "external_req_id", None) != session_id or not getattr(state, "streaming_input", False):
        return
    chunks = getattr(state, "routed_experts_chunks", None)
    if isinstance(chunks, list):
        chunks.clear()


def _extract_delta_logprobs(output: Any) -> list[float | None]:
    """One entry per emitted token. Never substitute another candidate's probability."""
    ids = output.token_ids
    result: list[float | None] = [None] * len(ids)
    raw = getattr(output, "logprobs", None)
    if not len(ids) or raw is None:
        return result
    if hasattr(raw, "start_indices") and hasattr(raw, "logprobs"):
        starts, ends, values = raw.start_indices, raw.end_indices, raw.logprobs
        candidates = getattr(raw, "token_ids", None)
        for i in range(min(len(ids), len(starts), len(ends))):
            lo, hi = int(starts[i]), int(ends[i])
            if not 0 <= lo < hi <= len(values):
                continue
            if candidates is None:
                # Older flat records put the sampled token first.
                result[i] = float(values[lo])
            else:
                for j in range(lo, min(hi, len(candidates))):
                    if candidates[j] == ids[i]:
                        result[i] = float(values[j])
                        break
        return result

    for i, (tid, row) in enumerate(zip(ids, raw)):
        entry = row.get(tid) if row is not None else None
        if entry is not None:
            result[i] = float(getattr(entry, "logprob", entry))
    return result


def _build_sampling_params(params: dict[str, Any] | None) -> SamplingParams:
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind

    cfg = dict(params or {})
    # StreamingInput requires DELTA (not FINAL_ONLY), n=1, and no string stop sequences
    # (stop_token_ids are supported natively!).
    cfg.pop("stop", None)
    cfg.pop("output_kind", None)
    cfg.pop("n", None)
    cfg.setdefault("logprobs", 1)
    cfg.setdefault("detokenize", False)
    cfg.setdefault("max_tokens", 512)
    cfg.setdefault("temperature", 1.0)
    # Remove non-SamplingParams keys that upstream clients sometimes include
    for extra_key in (
        "routed_experts_prompt_start",
        "chat_template_kwargs",
        "cache_salt",
        "return_routed_experts",
        "return_tokens_as_token_ids",
        "include_stop_str_in_output",
    ):
        cfg.pop(extra_key, None)
    return SamplingParams(
        n=1,
        output_kind=RequestOutputKind.DELTA,
        **cfg,
    )


def _slice_turn_weight_versions(
    raw_spans: Any,
    turn_start: int,
    num_turn_tokens: int,
) -> list[dict[str, Any]] | None:
    """Slice cumulative vLLM `weight_versions` spans to turn-relative `[0, num_turn_tokens)`."""
    if not raw_spans or num_turn_tokens <= 0:
        return None
    turn_end = turn_start + num_turn_tokens
    out: list[dict[str, Any]] = []
    for span in raw_spans:
        if isinstance(span, dict):
            version = str(span["version"])
            s, e = int(span["start"]), int(span["end"])
        else:
            version = str(span.version)
            s, e = int(span.start), int(span.end)
        cs = max(s, turn_start)
        ce = min(e, turn_end)
        if ce > cs:
            rel_s = cs - turn_start
            rel_e = ce - turn_start
            if out and out[-1]["version"] == version and out[-1]["end"] == rel_s:
                out[-1]["end"] = rel_e
            else:
                out.append({"version": version, "start": rel_s, "end": rel_e})
    return out or None


class ContextLengthExceededError(ValueError):
    """Raised when a streaming KV session turn would exceed vLLM's `max_model_len`."""


class SessionClosedError(RuntimeError):
    """Raised when resuming a turn (`expected_turn_idx > 0`) on a missing or closed KV session."""


@dataclass
class _ManagedKVSession:
    session_id: str
    input_queue: asyncio.Queue[StreamingInput | None]
    output_gen: AsyncGenerator[RequestOutput, None]
    turn_idx: int = 0
    total_output_tokens: int = 0
    created_at: float = field(default_factory=time.time)
    last_active_at: float = field(default_factory=time.time)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    closed: bool = False
    in_flight: bool = False
    internal_req_id: str | None = None


class KVStreamingSessionManager:
    """Manages active resumable `AsyncLLM` sessions for HTTP KV-cache programming."""

    def __init__(
        self,
        engine_client: EngineClient,
        *,
        idle_ttl_s: float | None = 900.0,
    ) -> None:
        self.engine_client = engine_client
        self.sessions: dict[str, _ManagedKVSession] = {}
        # The lock lifetime includes pending fork registration and final drain.
        # A closed session ID can be reclaimed after its last waiter leaves.
        self._locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()
        self.idle_ttl_s: float | None = (
            float(idle_ttl_s) if idle_ttl_s is not None and idle_ttl_s > 0 else None
        )
        self._sweeper_task: asyncio.Task[None] | None = None

    def start_sweeper(self, interval_s: float | None = None) -> None:
        """Start background idle-session sweeper so orphaned sessions cannot leak GPU blocks."""
        if self.idle_ttl_s is None:
            return
        if self._sweeper_task is not None and not self._sweeper_task.done():
            return
        poll_s = float(interval_s) if interval_s is not None else min(max(self.idle_ttl_s / 4.0, 5.0), 60.0)

        async def _sweep_loop() -> None:
            while True:
                await asyncio.sleep(poll_s)
                try:
                    await self.sweep_idle_sessions()
                except Exception:
                    pass

        self._sweeper_task = asyncio.create_task(_sweep_loop(), name="kv_session_idle_sweeper")

    async def stop_sweeper(self) -> None:
        task = self._sweeper_task
        self._sweeper_task = None
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

    async def sweep_idle_sessions(self, *, now: float | None = None) -> list[str]:
        """Close any unlocked session idle longer than `idle_ttl_s`."""
        if self.idle_ttl_s is None:
            return []
        ts = time.time() if now is None else float(now)
        closed_ids: list[str] = []
        for sid, sess in list(self.sessions.items()):
            # A prior close can yield long enough for another parked session
            # to resume or for its name to be reused.
            if self.sessions.get(sid) is not sess or sess.lock.locked():
                continue
            if sess.closed or ts - sess.last_active_at > self.idle_ttl_s:
                res = await self.close_session(sid, _expired=(sess, ts - self.idle_ttl_s))
                if res.get("closed"):
                    closed_ids.append(sid)
        return closed_ids

    async def close_all_sessions(self) -> int:
        """Close every active session (e.g. on server shutdown)."""
        await self.stop_sweeper()
        closed = 0
        for sid in list(self.sessions.keys() | self._locks.keys()):
            res = await self.close_session(sid)
            if res.get("closed"):
                closed += 1
        return closed

    def _get_max_model_len(self) -> int | None:
        mc = getattr(self.engine_client, "model_config", None)
        if mc is None:
            vcfg = getattr(self.engine_client, "vllm_config", None)
            mc = getattr(vcfg, "model_config", None) if vcfg is not None else None
        val = getattr(mc, "max_model_len", None) if mc is not None else None
        return int(val) if val is not None and int(val) > 0 else None

    def _session_lock(self, session_id: str) -> asyncio.Lock:
        sess = self.sessions.get(session_id)
        if sess is not None:
            self._locks[session_id] = sess.lock
            return sess.lock
        return self._locks.setdefault(session_id, asyncio.Lock())

    async def _abort(self, sess: _ManagedKVSession) -> None:
        sess.closed = True
        sess.input_queue.put_nowait(None)
        with suppress(Exception):
            async with asyncio.timeout(5):
                await sess.output_gen.aclose()
        # AsyncLLM.abort defaults to external IDs. This also works when the
        # stream failed before the first output assigned an internal ID.
        with suppress(Exception):
            async with asyncio.timeout(5):
                await self.engine_client.abort(sess.session_id)

    @asynccontextmanager
    async def _turn_guard(self, sid: str, expected: int | None, snapshot_id: str | None):
        lock = self._session_lock(sid)
        async with lock:
            sess = self.sessions.get(sid)
            new = sess is None or sess.closed
            turn = 0 if new else sess.turn_idx
            if expected is not None and int(expected) != turn:
                raise SessionClosedError(f"KV session {sid!r} expected turn {expected}, current turn is {turn}")
            if not new and snapshot_id is not None:
                raise SessionClosedError(f"KV session {sid!r} already exists and cannot be initialized again")
            try:
                yield lock
            except BaseException:
                # Cancellation after handing off input is delivery-ambiguous.
                # Never consume a stale completion as the next turn's output.
                failed = self.sessions.get(sid)
                if failed is not None and failed.in_flight:
                    self.sessions.pop(sid, None)
                    await self._abort(failed)
                if new and snapshot_id is not None:
                    with suppress(Exception):
                        async with asyncio.timeout(5):
                            await self.engine_client.engine_core.call_utility_async(
                                "kv_lab_rpc",
                                "cancel_pending_fork",
                                {"external_req_id": sid, "snapshot_id": str(snapshot_id)},
                            )
                raise

    @staticmethod
    def _limit_generation(sp: SamplingParams, maximum: int | None, live: int, added: int) -> None:
        if maximum is None:
            return
        remaining = max(1, maximum - 2) - live - added
        if remaining <= 0:
            raise ContextLengthExceededError(
                f"maximum context length ({maximum}) exceeded: "
                f"session has {live} live KV tokens + {added} new tokens = {live + added}"
            )
        if sp.max_tokens is None or sp.max_tokens > remaining:
            sp.max_tokens = remaining

    async def run_turn(
        self,
        session_id: str,
        token_ids: list[int],
        sampling_params: dict[str, Any] | None = None,
        *,
        return_routed_experts: bool = True,
        snapshot_routed_experts_start: int | None = None,
        routed_experts_per_turn: bool = False,
        binary_routed_experts: bool = False,
        init_snapshot_id: str | None = None,
        expected_turn_idx: int | None = None,
    ) -> dict[str, Any]:
        """Run Turn 0 (create parked session, optionally forked from `init_snapshot_id`) or Turn t>0."""
        from vllm.engine.protocol import StreamingInput
        from vllm.inputs import TokensPrompt

        t0 = time.perf_counter()
        self.start_sweeper()
        sp = _build_sampling_params(sampling_params)
        max_model_len = self._get_max_model_len()
        async with self._turn_guard(session_id, expected_turn_idx, init_snapshot_id) as lock:
            sess = self.sessions.get(session_id)
            if sess is None or sess.closed:
                inherited = 0
                if init_snapshot_id is not None:
                    binding = await self.engine_client.engine_core.call_utility_async(
                        "kv_lab_rpc",
                        "register_pending_fork",
                        {"external_req_id": session_id, "snapshot_id": str(init_snapshot_id)},
                    )
                    inherited = int(binding["num_computed_tokens"])
                self._limit_generation(sp, max_model_len, inherited, len(token_ids))
                input_queue: asyncio.Queue[StreamingInput | None] = asyncio.Queue()

                async def _input_stream() -> AsyncGenerator[StreamingInput, None]:
                    while True:
                        item = await input_queue.get()
                        if item is None:
                            break
                        yield item

                # Queue Turn 0 immediately before starting generate()
                input_queue.put_nowait(
                    StreamingInput(
                        prompt=TokensPrompt(prompt_token_ids=[int(t) for t in token_ids]),
                        sampling_params=sp,
                    )
                )
                gen = self.engine_client.generate(
                    _input_stream(),
                    sampling_params=sp,
                    request_id=session_id,
                )
                sess = _ManagedKVSession(
                    session_id=session_id,
                    input_queue=input_queue,
                    output_gen=gen,
                    turn_idx=0,
                    lock=lock,
                )
                self.sessions[session_id] = sess
            else:
                if max_model_len is not None:
                    pre_info = await self.engine_client.engine_core.call_utility_async(
                        "kv_lab_rpc",
                        "inspect_request",
                        {"req_id": session_id, "include_tokens": False, "include_blocks": False},
                    )
                    self._limit_generation(sp, max_model_len, int(pre_info["num_computed_tokens"]), len(token_ids))
                sess.input_queue.put_nowait(
                    StreamingInput(
                        prompt=TokensPrompt(prompt_token_ids=[int(t) for t in token_ids]),
                        sampling_params=sp,
                    )
                )

            sess.in_flight = True
            gen_tokens: list[int] = []
            gen_logprobs: list[float | None] = []
            prompt_token_logprobs: list[float | None] | None = None
            prompt_top1_tokens: list[int | None] | None = None
            prompt_top1_logprobs: list[float | None] | None = None
            want_prompt_lps = sp.prompt_logprobs is not None
            finish_reason: str | None = None
            stop_reason: Any = None
            routed_experts_arr: np.ndarray | None = None
            raw_weight_versions: Any = None
            prompt_len_reported: int | None = None

            while True:
                out: RequestOutput = await sess.output_gen.__anext__()
                if sess.internal_req_id is None and getattr(out, "request_id", None):
                    sess.internal_req_id = str(out.request_id)
                if out.prompt_token_ids is not None:
                    prompt_len_reported = len(out.prompt_token_ids)
                if want_prompt_lps and prompt_token_logprobs is None and getattr(out, "prompt_logprobs", None):
                    raw_plps = out.prompt_logprobs
                    # On resumed turns vLLM may return prompt_logprobs only for the newly appended chunk
                    # or for the whole prefix; align from the right against `token_ids`.
                    n_chunk = len(token_ids)
                    tail_plps = raw_plps[-n_chunk:] if len(raw_plps) >= n_chunk else raw_plps
                    tail_toks = [int(t) for t in token_ids[-len(tail_plps):]]
                    pt_lps: list[float | None] = []
                    t1_toks: list[int | None] = []
                    t1_lps: list[float | None] = []
                    for tid, lp_dict in zip(tail_toks, tail_plps):
                        if lp_dict is None:
                            pt_lps.append(None)
                            t1_toks.append(None)
                            t1_lps.append(None)
                            continue
                        if tid in lp_dict:
                            entry = lp_dict[tid]
                            pt_lps.append(float(getattr(entry, "logprob", entry)))
                        else:
                            pt_lps.append(None)
                        best_tid, best_lp = None, None
                        for k, v in lp_dict.items():
                            lv = float(getattr(v, "logprob", v))
                            if best_lp is None or lv > best_lp:
                                best_tid, best_lp = int(k), lv
                        t1_toks.append(best_tid)
                        t1_lps.append(best_lp)
                    prompt_token_logprobs = pt_lps
                    prompt_top1_tokens = t1_toks
                    prompt_top1_logprobs = t1_lps
                if out.outputs:
                    comp = out.outputs[0]
                    if len(comp.token_ids):
                        gen_tokens.extend(int(t) for t in comp.token_ids)
                        gen_logprobs.extend(_extract_delta_logprobs(comp))
                    if getattr(comp, "routed_experts", None) is not None:
                        routed_experts_arr = np.asarray(comp.routed_experts)
                    if getattr(comp, "weight_versions", None):
                        raw_weight_versions = comp.weight_versions
                    if comp.finish_reason is not None:
                        finish_reason = str(comp.finish_reason)
                        stop_reason = comp.stop_reason
                        break
                if out.finished:
                    sess.closed = True
                    break

            prev_out_tokens = sess.total_output_tokens
            turn_weight_versions = _slice_turn_weight_versions(
                raw_weight_versions, prev_out_tokens, len(gen_tokens)
            )
            if turn_weight_versions is None and gen_tokens:
                try:
                    get_wv = getattr(self.engine_client.engine_core, "get_weight_version_async", None)
                    if get_wv is not None:
                        wv = await get_wv()
                    else:
                        wv = await self.engine_client.engine_core.call_utility_async("get_weight_version")
                    if wv is not None:
                        turn_weight_versions = [
                            {"version": str(wv), "start": 0, "end": len(gen_tokens)}
                        ]
                except Exception:
                    turn_weight_versions = None

            cur_turn = sess.turn_idx
            sess.turn_idx += 1
            sess.total_output_tokens += len(gen_tokens)
            sess.last_active_at = time.time()

            # Inspect live EngineCore state (parked status + computed tokens + free blocks)
            # and snapshot routed_experts while parked if requested and not already emitted.
            inspect_info: dict[str, Any] = {}
            routed_experts_wire: dict[str, Any] | None = None
            if not sess.closed:
                try:
                    inspect_info = await self.engine_client.engine_core.call_utility_async(
                        "kv_lab_rpc",
                        "inspect_request",
                        {"req_id": session_id, "include_tokens": False, "include_blocks": False},
                    )
                except Exception:
                    inspect_info = {}

            if return_routed_experts:
                if routed_experts_arr is not None:
                    turn_rows = len(token_ids) + max(len(gen_tokens) - 1, 0)
                    default_end = (
                        int(snapshot_routed_experts_start) + turn_rows
                        if snapshot_routed_experts_start is not None
                        else (prompt_len_reported or len(token_ids)) + max(len(gen_tokens) - 1, 0)
                    )
                    routed_experts_wire = _encode_turn_routes(
                        routed_experts_arr,
                        computed_end=int(inspect_info.get("num_computed_tokens") or default_end),
                        turn_rows=turn_rows,
                        per_turn=routed_experts_per_turn,
                        binary=binary_routed_experts,
                    )
                    if routed_experts_per_turn:
                        _release_turn_routes(self.engine_client, session_id, inspect_info.get("internal_req_id"))
                elif not sess.closed:
                    start_pos = (
                        int(snapshot_routed_experts_start)
                        if snapshot_routed_experts_start is not None
                        else 0
                    )
                    try:
                        snap = await self.engine_client.engine_core.call_utility_async(
                            "kv_lab_rpc",
                            "snapshot_routed_experts",
                            {"req_id": session_id, "start_pos": start_pos},
                        )
                        if snap and snap.get("data_b64"):
                            routed_experts_wire = {
                                "data": snap["data_b64"],
                                "shape": snap["shape"],
                                "dtype": snap["dtype"],
                                "start": start_pos,
                            }
                    except Exception:
                        routed_experts_wire = None

            sess.in_flight = False
            if sess.closed:
                self.sessions.pop(session_id, None)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "session_id": session_id,
                "internal_req_id": inspect_info.get("internal_req_id") or sess.internal_req_id,
                "turn_idx": cur_turn,
                "completion_ids": gen_tokens,
                "completion_logprobs": gen_logprobs,
                "prompt_token_logprobs": prompt_token_logprobs,
                "prompt_top1_tokens": prompt_top1_tokens,
                "prompt_top1_logprobs": prompt_top1_logprobs,
                "finish_reason": finish_reason or "stop",
                "stop_reason": stop_reason,
                "num_computed_tokens": inspect_info.get("num_computed_tokens"),
                "num_tokens": inspect_info.get("num_tokens"),
                "free_blocks": inspect_info.get("free_blocks"),
                "routed_experts": routed_experts_wire,
                "weight_versions": turn_weight_versions,
                "elapsed_ms": round(elapsed_ms, 2),
            }

    async def close_session(
        self, session_id: str, *, _expired: tuple[_ManagedKVSession, float] | None = None
    ) -> dict[str, Any]:
        """Close a parked streaming session and free all of its GPU KV blocks."""
        async with self._session_lock(session_id):
            sess = self.sessions.get(session_id)
            if sess is None:
                return {"session_id": session_id, "closed": False, "reason": "not_found"}
            if _expired is not None:
                old, cutoff = _expired
                if old is not sess or (not sess.closed and sess.last_active_at >= cutoff):
                    return {"session_id": session_id, "closed": False, "reason": "active"}
            self.sessions.pop(session_id)
            if not sess.closed:
                sess.closed = True
                sess.input_queue.put_nowait(None)
                try:
                    async with asyncio.timeout(5.0):
                        async for _ in sess.output_gen:
                            pass
                except asyncio.CancelledError:
                    await self._abort(sess)
                    raise
                except Exception:
                    await self._abort(sess)

        try:
            pool = await self.engine_client.engine_core.call_utility_async(
                "kv_lab_rpc", "pool_stats", {}
            )
        except Exception:
            pool = {}

        return {
            "session_id": session_id,
            "closed": True,
            "turns_completed": sess.turn_idx,
            "pool_stats": pool,
        }

    async def list_sessions(self) -> dict[str, Any]:
        try:
            pool = await self.engine_client.engine_core.call_utility_async(
                "kv_lab_rpc", "pool_stats", {}
            )
        except Exception:
            pool = {}
        return {
            "active_sessions": sorted(self.sessions.keys()),
            "count": len(self.sessions),
            "pool_stats": pool,
        }
