"""Release decode blocks when the P/D router cannot consume a reverse-transfer handle."""

from functools import wraps


def patch_nixl_decode_retention() -> None:
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.pull_scheduler import NixlPullConnectorScheduler
    from vllm.v1.request import RequestStatus

    _patch_scheduler(NixlPullConnectorScheduler, RequestStatus)


def _patch_scheduler(cls, status):
    original = cls.request_finished
    if getattr(original, "_prime_rl_skip_reverse_kv", False):
        return

    @wraps(original)
    def request_finished(self, request, block_ids):
        params = request.kv_transfer_params
        # The forward P->D read has completed. Before allocation the scheduler
        # must still notify the prefill peer on abort. Leave that path alone.
        if (
            params
            and params.get("prime_rl_skip_reverse_kv") is True
            and not params.get("do_remote_decode")
            and not params.get("do_remote_prefill")
            and getattr(self, "is_bidirectional_kv_xfer_enabled", False)
            and request.status in (status.FINISHED_LENGTH_CAPPED, status.FINISHED_STOPPED)
        ):
            self._stop_heartbeat(request.request_id)
            # update_state_after_alloc registered the request for a possible
            # send. Clear that tracking on workers without offering a lease.
            self._reqs_not_processed.add(request.request_id)
            self._reqs_need_save.pop(request.request_id, None)
            return False, None
        return original(self, request, block_ids)

    request_finished._prime_rl_skip_reverse_kv = True
    cls.request_finished = request_finished
