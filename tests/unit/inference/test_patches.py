import importlib.util
import logging
import sys
from datetime import timedelta
from enum import Enum
from types import ModuleType, SimpleNamespace

import pytest
import torch

from prime_rl.inference.patches import monkey_patch_dp_resume_scheduler_idempotent

HAS_VLLM = importlib.util.find_spec("vllm") is not None


def _dp_engine_env(monkeypatch):
    """Return ``(DPEngineCoreProc, PauseState, dist_utils)`` from real vLLM, or minimal stubs on non-Linux hosts."""
    if HAS_VLLM:
        import vllm.distributed.utils as dist_utils
        from vllm.v1.core.sched.interface import PauseState
        from vllm.v1.engine.core import DPEngineCoreProc

        monkeypatch.setattr(DPEngineCoreProc, "resume_scheduler", DPEngineCoreProc.resume_scheduler)
        return DPEngineCoreProc, PauseState, dist_utils

    class PauseState(Enum):
        UNPAUSED = 0
        PAUSED_NEW = 1
        PAUSED_ALL = 2

    class EngineCore:
        def resume_scheduler(self) -> None:
            self.scheduler.set_pause_state(PauseState.UNPAUSED)

        def is_scheduler_paused(self) -> bool:
            return self.scheduler.pause_state != PauseState.UNPAUSED

    class EngineCoreProc(EngineCore):
        def resume_scheduler(self) -> None:
            super().resume_scheduler()
            self.reject_new_requests = False

    class DPEngineCoreProc(EngineCoreProc):
        def resume_scheduler(self) -> None:
            raise AssertionError("unpatched resume_scheduler should not be called")

    vllm_mod = ModuleType("vllm")
    vllm_dist = ModuleType("vllm.distributed")
    dist_utils = ModuleType("vllm.distributed.utils")
    dist_utils.cpu_all_reduce_ = lambda tensor, group, timeout=None: tensor
    vllm_logger = ModuleType("vllm.logger")
    vllm_logger.init_logger = logging.getLogger
    vllm_v1 = ModuleType("vllm.v1")
    vllm_v1_engine = ModuleType("vllm.v1.engine")
    vllm_v1_engine_core = ModuleType("vllm.v1.engine.core")
    vllm_v1_engine_core.DPEngineCoreProc = DPEngineCoreProc

    vllm_mod.distributed = vllm_dist
    vllm_dist.utils = dist_utils
    vllm_mod.logger = vllm_logger
    vllm_mod.v1 = vllm_v1
    vllm_v1.engine = vllm_v1_engine
    vllm_v1_engine.core = vllm_v1_engine_core

    for name, mod in [
        ("vllm", vllm_mod),
        ("vllm.distributed", vllm_dist),
        ("vllm.distributed.utils", dist_utils),
        ("vllm.logger", vllm_logger),
        ("vllm.v1", vllm_v1),
        ("vllm.v1.engine", vllm_v1_engine),
        ("vllm.v1.engine.core", vllm_v1_engine_core),
    ]:
        monkeypatch.setitem(sys.modules, name, mod)

    return DPEngineCoreProc, PauseState, dist_utils


def _make_dp_engine(
    dp_cls,
    pause_state_cls,
    *,
    paused: bool = True,
    has_unfinished: bool = False,
    engines_running: bool = False,
    pending_pause: bool = False,
    ignore_start_dp_wave: bool = True,
    timeout: timedelta | None = timedelta(seconds=45),
):
    scheduler = SimpleNamespace(
        pause_state=pause_state_cls.PAUSED_ALL if paused else pause_state_cls.UNPAUSED,
        has_unfinished_requests=lambda: has_unfinished,
    )
    scheduler.set_pause_state = lambda state: setattr(scheduler, "pause_state", state)

    engine = object.__new__(dp_cls)
    engine.scheduler = scheduler
    engine._checkpoint_state = SimpleNamespace(is_restored=True)
    engine._kv_cache_reclaimable = False
    engine.reject_new_requests = True
    engine.pending_pause = pending_pause
    engine.engines_running = engines_running
    engine.ignore_start_dp_wave = ignore_start_dp_wave
    engine.enable_fault_tolerance = False
    engine.ft_sentinel = SimpleNamespace(coordinator_disabled=False)
    engine.dp_group = object()
    engine.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(effective_cpu_distributed_timeout=timeout),
    )
    return engine


def test_dp_resume_scheduler_is_idempotent_when_idle(monkeypatch):
    dp_cls, pause_state_cls, dist_utils = _dp_engine_env(monkeypatch)
    all_reduce_calls: list[tuple[torch.Tensor, object, timedelta | None]] = []

    def fake_cpu_all_reduce(tensor, group, timeout=None):
        all_reduce_calls.append((tensor.clone(), group, timeout))
        return tensor

    monkeypatch.setattr(dist_utils, "cpu_all_reduce_", fake_cpu_all_reduce)

    monkey_patch_dp_resume_scheduler_idempotent()
    patched = dp_cls.resume_scheduler
    monkey_patch_dp_resume_scheduler_idempotent()
    assert dp_cls.resume_scheduler is patched

    timeout = timedelta(seconds=45)
    engine = _make_dp_engine(dp_cls, pause_state_cls, paused=True, has_unfinished=False, timeout=timeout)

    engine.resume_scheduler()
    assert not engine.is_scheduler_paused()
    assert engine.ignore_start_dp_wave is False
    assert engine.reject_new_requests is False
    assert engine.engines_running is False
    assert len(all_reduce_calls) == 1
    assert all_reduce_calls[0][0].tolist() == [0]
    assert all_reduce_calls[0][1] is engine.dp_group
    assert all_reduce_calls[0][2] == timeout

    # Simulates a retried POST /resume on a single idle rank: must not re-enter dp_group all_reduce.
    engine.resume_scheduler()
    # A local pause without DP pause consensus must also skip the collective.
    local_only = _make_dp_engine(dp_cls, pause_state_cls, paused=True, ignore_start_dp_wave=False)
    local_only.resume_scheduler()
    assert local_only.is_scheduler_paused()
    assert len(all_reduce_calls) == 1


def test_dp_resume_scheduler_wakes_engines_when_peer_has_unfinished_requests(monkeypatch):
    dp_cls, pause_state_cls, dist_utils = _dp_engine_env(monkeypatch)
    calls = 0

    def fake_cpu_all_reduce(tensor, group, timeout=None):
        nonlocal calls
        calls += 1
        tensor.add_(1)
        return tensor

    monkeypatch.setattr(dist_utils, "cpu_all_reduce_", fake_cpu_all_reduce)
    monkey_patch_dp_resume_scheduler_idempotent()

    engine = _make_dp_engine(dp_cls, pause_state_cls, paused=True, has_unfinished=False)
    engine.resume_scheduler()

    assert engine.engines_running is True
    assert not engine.is_scheduler_paused()
    assert calls == 1

    engine.resume_scheduler()
    assert calls == 1


@pytest.mark.parametrize(
    ("pending_pause", "engines_running", "ignore_start_dp_wave"),
    [
        (True, False, False),
        (False, True, True),
    ],
)
def test_dp_resume_scheduler_rejects_resume_while_pause_in_flight(
    monkeypatch, pending_pause: bool, engines_running: bool, ignore_start_dp_wave: bool
):
    dp_cls, pause_state_cls, _ = _dp_engine_env(monkeypatch)
    monkey_patch_dp_resume_scheduler_idempotent()

    engine = _make_dp_engine(
        dp_cls,
        pause_state_cls,
        paused=True,
        pending_pause=pending_pause,
        engines_running=engines_running,
        ignore_start_dp_wave=ignore_start_dp_wave,
    )
    with pytest.raises(RuntimeError, match="pause is still in flight"):
        engine.resume_scheduler()


@pytest.mark.skipif(not HAS_VLLM, reason="needs vLLM")
def test_nemotron4_experts_load_through_their_parameters_loaders(monkeypatch):
    """Weight updates wrap those loaders to see what an update writes."""
    from vllm.models.nemotron_shortcut.nvidia.moe import NemotronShortcutMoE

    from prime_rl.inference.vllm.models.nemotron4.weight_loading import patch_nemotron4_expert_loading

    monkeypatch.setattr(NemotronShortcutMoE, "load_weights", NemotronShortcutMoE.load_weights)
    patch_nemotron4_expert_loading()
    loaded = []
    experts = torch.nn.Module()
    for name in ("w13_weight", "w2_weight"):
        parameter = torch.nn.Parameter(torch.zeros(2, 4, 4))
        parameter.weight_loader = lambda param, weight, name, shard, expert, **kwargs: loaded.append((name, expert))
        setattr(experts, name, parameter)
    moe = NemotronShortcutMoE.__new__(NemotronShortcutMoE)
    torch.nn.Module.__init__(moe)
    moe.experts = torch.nn.Module()
    moe.experts.routed_experts = experts

    names = moe.load_weights([("experts.up_proj", torch.ones(2, 4, 4)), ("experts.down_proj", torch.ones(2, 4, 4))])
    assert loaded == [("w13_weight", 0), ("w13_weight", 1), ("w2_weight", 0), ("w2_weight", 1)]
    assert names == {"experts.routed_experts.w13_weight", "experts.routed_experts.w2_weight"}
    assert not hasattr(experts, "weight_loader")
