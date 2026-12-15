"""vLLM 0.34 pull-worker reconnect handling (vllm-project/vllm#68047 and #68227)."""

import inspect
import logging
import sys
import time
from functools import wraps


def patch_nixl_reconnect():
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import NixlBaseConnectorWorker

    cls = NixlBaseConnectorWorker
    if "error" in inspect.signature(cls._handle_failed_transfer).parameters or getattr(cls, "_prime_reconnect", False):
        return

    from nixl._bindings import nixlRemoteDisconnectError

    _install(cls, nixlRemoteDisconnectError)
    logging.getLogger(__name__).info("Installed NIXL pull-worker reconnect patch")


def _install(cls, disconnect):
    failed = cls._handle_failed_transfer
    cleanup = cls._cleanup_remote_engines
    release = cls._cleanup_remote_engine

    @wraps(failed)
    def handle_failed(self, req_id, handle, failed_req_ids=None, record_failed_transfer=True):
        # Both setup and polling call this synchronously inside their exception handlers.
        if record_failed_transfer and self._TRANSFER_MODE == "pull" and isinstance(sys.exception(), disconnect):
            meta = self._recving_metadata.get(req_id)
            if meta is not None and meta.remote is not None:
                self.__dict__.setdefault("_prime_disconnected", set()).add(meta.remote.engine_id)
        return failed(self, req_id, handle, failed_req_ids, record_failed_transfer)

    @wraps(cleanup)
    def cleanup_peers(self):
        pending = getattr(self, "_prime_disconnected", None)
        if pending:
            # Local metadata can still look valid after a disconnect. Let vLLM
            # drain outstanding reads and apply its existing retry backoff.
            with self._handshake_lock:
                if self._handshake_futures:
                    return
                now = time.perf_counter()
                for peer in pending - self._invalid_remote_engines:
                    if peer in self._remote_agents:
                        self._mark_remote_engine_invalid(peer, now)
                pending.clear()
        return cleanup(self)

    @wraps(release)
    def release_peer(self, engine_id, *, log_eviction=True):
        if pending := getattr(self, "_prime_disconnected", None):
            pending.discard(engine_id)
        return release(self, engine_id, log_eviction=log_eviction)

    cls._handle_failed_transfer = handle_failed
    cls._cleanup_remote_engines = cleanup_peers
    cls._cleanup_remote_engine = release_peer
    cls._prime_reconnect = True
