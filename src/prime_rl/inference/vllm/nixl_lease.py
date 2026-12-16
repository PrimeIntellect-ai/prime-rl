# SPDX-License-Identifier: Apache-2.0
# Adapted from vllm-project/vllm#66011, Copyright contributors to the vLLM project.
"""Guard vLLM 0.34 pull reads against reuse of the producer's KV blocks."""

import logging
import time
from copy import copy
from dataclasses import replace

logger = logging.getLogger(__name__)


def _patch_scheduler(cls):
    finish = cls.request_finished
    track = cls.on_new_request
    stop = cls._stop_heartbeat
    build = cls.build_connector_meta

    def request_finished(self, request, block_ids):
        hold, params = finish(self, request, block_ids)
        if hold and params and params.get("do_remote_prefill"):
            # Export the actual send deadline, in the producer's clock domain.
            params["remote_blocks_expiry_time"] = self._reqs_need_send[request.request_id]
            params["remote_lease_extension"] = self._kv_lease_duration * 2 // 3
        return hold, params

    def on_new_request(self, request):
        track(self, request)
        key = self._heartbeat_req_engine.get(request.request_id)
        if key is None:
            return
        engine, remote_id = key
        self.__dict__.setdefault("_new_heartbeat_reqs", set()).add(key)
        info = self._heartbeat_by_engine[engine]
        params = request.kv_transfer_params
        expiry, extension = params.get("remote_blocks_expiry_time"), params.get("remote_lease_extension")
        if expiry is not None and extension:
            info.__dict__.setdefault("leases", {})[remote_id] = (expiry, extension)

    def stop_heartbeat(self, req_id):
        key = self._heartbeat_req_engine.get(req_id)
        if key is not None:
            engine, remote_id = key
            self._new_heartbeat_reqs.discard(key)
            getattr(self._heartbeat_by_engine[engine], "leases", {}).pop(remote_id, None)
        stop(self, req_id)

    def build_connector_meta(self, scheduler_output):
        meta = build(self, scheduler_output)
        # Snapshot mutable IDs and deadlines before the scheduler handles another
        # batch. Between periodic rounds send just the newly queued requests.
        pending = self.__dict__.setdefault("_new_heartbeat_reqs", set())
        groups = {}
        if meta.heartbeat_by_engine:
            groups = {engine: info.req_ids.copy() for engine, info in meta.heartbeat_by_engine.items()}
        else:
            for engine, remote_id in pending:
                groups.setdefault(engine, set()).add(remote_id)
        pending.clear()
        meta.heartbeat_by_engine = {}
        for engine, ids in groups.items():
            src = self._heartbeat_by_engine[engine]
            info = replace(src, req_ids=ids)
            leases = getattr(src, "leases", {})
            info.leases = {rid: leases[rid] for rid in ids if rid in leases}
            meta.heartbeat_by_engine[engine] = info
        return meta

    cls.request_finished = request_finished
    cls.on_new_request = on_new_request
    cls._stop_heartbeat = stop_heartbeat
    cls.build_connector_meta = build_connector_meta


def _send_heartbeats(worker, groups):
    now = time.perf_counter()
    for engine, info in groups.items():
        pending = worker._ensure_handshake(
            engine,
            info.host,
            info.port,
            info.tp_size,
            info.dcp_size,
            info.pp_size,
            worker._hb_handshake_notif_only and info.pp_size > 1,
        )
        if pending is not None:
            continue
        worker._engine_last_active[engine] = now
        payload = ("HB:" + ",".join(info.req_ids)).encode()
        agents = worker._remote_agents[engine]
        sent = bool(agents)
        for agent in agents.values():
            try:
                worker.nixl_wrapper.send_notif(agent, notif_msg=payload)
            except Exception:
                sent = False
                logger.debug("Failed to send NIXL heartbeat to %s", engine, exc_info=True)
        offset = worker._engine_clock_offset.get(engine)
        if not sent or offset is None:
            continue
        # Mirror only renewals sent to every rank before the previous deadline.
        # The producer parses comma-separated IDs and cannot renew a lapsed lease.
        for rid, (expiry, extension) in info.leases.items():
            if "," in rid:
                continue
            key = (engine, rid)
            deadline = worker._remote_leases.get(key, expiry - offset)
            if now + worker._lease_safety_margin <= deadline:
                worker._remote_leases[key] = max(deadline, now + extension)
    worker._remote_leases = {k: v for k, v in worker._remote_leases.items() if v > now}


def _expired(worker, meta):
    remote = meta.remote
    if remote is None or remote.blocks_expiry_time is None or not any(meta.local_physical_block_ids):
        return False
    offset = worker._engine_clock_offset.get(remote.engine_id)
    if offset is None:
        return False
    deadline = remote.blocks_expiry_time - offset
    renewed = worker._remote_leases.get((remote.engine_id, remote.request_id), deadline)
    return time.perf_counter() + worker._lease_safety_margin >= max(deadline, renewed)


def _patch_worker(cls):
    init = cls.__init__
    load = cls.start_load_kv
    read = cls._read_blocks_for_req
    poll = cls._pop_done_transfers

    def __init__(self, *args, **kwargs):
        init(self, *args, **kwargs)
        self._remote_leases = {}
        duration = self.kv_transfer_config.get_from_extra_config("kv_lease_duration", 30)
        self._lease_safety_margin = min(5.0, duration / 6)

    def start_load_kv(self, metadata):
        if metadata.heartbeat_by_engine:
            # Renew before this step's reads. Suppress 0.34's trailing send
            # without changing the scheduler's metadata for other workers.
            _send_heartbeats(self, metadata.heartbeat_by_engine)
            metadata = copy(metadata)
            metadata.heartbeat_by_engine = {}
        return load(self, metadata)

    def read_blocks(self, req_id, meta):
        remote = meta.remote
        engine = remote.engine_id
        if (
            engine in self._remote_agents
            and engine not in self._invalid_remote_engines
            and self._remote_registration_generations.get(engine, 0) >= remote.registration_generation
            and _expired(self, meta)
        ):
            self.xfer_stats.record_kv_expired_req()
            logger.warning("Declining expired NIXL read for %s from %s", req_id, engine)
            self._handle_failed_transfer(req_id, None, self._recv_failures, record_failed_transfer=False)
            return
        return read(self, req_id, meta)

    def pop_done_transfers(self, transfers):
        done, failed = poll(self, transfers)
        if transfers is self._recving_transfers:
            # get_transfer_results consumes failures before syncing KV or notifying
            # the producer. Do not expose a read that crossed the deadline in flight.
            for rid in done - failed - self._recv_failures:
                meta = self._recving_metadata.get(rid)
                if meta is not None and _expired(self, meta):
                    self.xfer_stats.record_kv_expired_req()
                    logger.warning("NIXL lease expired during read for %s", rid)
                    failed.add(rid)
        return done, failed

    cls.__init__ = __init__
    cls.start_load_kv = start_load_kv
    cls._is_turn2_read_expired = _expired
    cls._read_blocks_for_req = read_blocks
    cls._pop_done_transfers = pop_done_transfers


def monkey_patch_nixl_prefill_leases():
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl import metadata, pull_scheduler, pull_worker

    worker = pull_worker.NixlPullConnectorWorker
    if hasattr(worker, "_is_remote_read_expired") or metadata.NIXL_CONNECTOR_VERSION != 16:
        return
    _patch_scheduler(pull_scheduler.NixlPullConnectorScheduler)
    _patch_worker(worker)
    # Include the new prefill deadline semantics in the peer compatibility hash.
    metadata.NIXL_CONNECTOR_VERSION = 17
