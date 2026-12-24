from types import SimpleNamespace

import pytest

from prime_rl.inference.nixl_retention import _patch_scheduler


class Status:
    FINISHED_LENGTH_CAPPED = 1
    FINISHED_STOPPED = 2
    FINISHED_ABORTED = 3


@pytest.fixture
def scheduler():
    class Fake:
        is_bidirectional_kv_xfer_enabled = True

        def __init__(self):
            self._reqs_need_save = {"chat": 1, "other": 2}
            self._reqs_not_processed = set()
            self.stopped = []

        def _stop_heartbeat(self, rid):
            self.stopped.append(rid)

        def request_finished(self, request, block_ids):
            return True, block_ids

    _patch_scheduler(Fake, Status)
    patched = Fake.request_finished
    _patch_scheduler(Fake, Status)
    assert Fake.request_finished is patched
    return Fake()


@pytest.mark.parametrize("reason", [Status.FINISHED_LENGTH_CAPPED, Status.FINISHED_STOPPED])
def test_release_only_the_finished_decode(scheduler, reason):
    req = SimpleNamespace(
        request_id="chat",
        status=reason,
        kv_transfer_params={"prime_rl_skip_reverse_kv": True, "do_remote_prefill": False},
    )
    assert scheduler.request_finished(req, [[5]]) == (False, None)
    assert scheduler.stopped == ["chat"]
    assert scheduler._reqs_not_processed == {"chat"}
    assert scheduler._reqs_need_save == {"other": 2}


@pytest.mark.parametrize(
    "params, enabled, reason",
    [
        ({"prime_rl_skip_reverse_kv": True, "do_remote_decode": True}, True, 2),
        ({"prime_rl_skip_reverse_kv": True, "do_remote_prefill": True}, True, 2),
        ({"prime_rl_skip_reverse_kv": True}, True, 3),
        ({"prime_rl_skip_reverse_kv": True}, False, 2),
        ({"prime_rl_skip_reverse_kv": "true"}, True, 2),
        ({"prime_rl_skip_reverse_kv": False}, True, 2),
        ({"remote_request_id": "p"}, True, 2),
        (None, True, 2),
    ],
)
def test_preserve_normal_connector_paths(scheduler, params, enabled, reason):
    scheduler.is_bidirectional_kv_xfer_enabled = enabled
    req = SimpleNamespace(request_id="chat", status=reason, kv_transfer_params=params)
    assert scheduler.request_finished(req, [[5]]) == (True, [[5]])
    assert scheduler.stopped == []
    assert not scheduler._reqs_not_processed
    assert scheduler._reqs_need_save == {"chat": 1, "other": 2}
