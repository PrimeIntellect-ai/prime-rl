import asyncio
import sys
import types

import pytest

from prime_rl.orchestrator import orchestrator as orchestrator_module


def test_a_crashing_orchestrator_finishes_its_wandb_run_and_exits_non_zero(monkeypatch):
    finished = []

    class Crashing:
        def __init__(self, config):
            pass

        async def start(self):
            raise RuntimeError("boom")

    monkeypatch.setattr(orchestrator_module, "Orchestrator", Crashing)
    monkeypatch.setattr(orchestrator_module, "wire_orchestrator", lambda config, wiring: config)
    monkeypatch.setitem(sys.modules, "wandb", types.SimpleNamespace(finish=lambda **kwargs: finished.append(kwargs)))
    with pytest.raises(SystemExit) as exc:
        asyncio.run(orchestrator_module.run_orchestrator(None))
    assert exc.value.code == 1
    assert finished == [{"exit_code": 1}]
