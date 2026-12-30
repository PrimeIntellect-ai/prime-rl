import types
from pathlib import Path

import pytest

from prime_rl.eval import online


async def _no_evals(config) -> None:
    return None


@pytest.fixture
def online_evals(monkeypatch):
    monkeypatch.setattr(online, "wire_online_eval", lambda config, wiring: config)
    monkeypatch.setattr(online, "resolve_online_eval_resume_step", lambda config: None)
    monkeypatch.setattr(online, "dump_resolved_config", lambda config: {"name": "online-eval"})
    monkeypatch.setattr(online, "setup_logger", lambda *args, **kwargs: None)
    monkeypatch.setattr(online, "run_online_eval", _no_evals)
    log = types.SimpleNamespace(level="info", json_logging=False)
    return types.SimpleNamespace(log=log, resume_step=None)


def test_the_online_evals_run_in_the_attempt_they_are_pinned_to(tmp_path: Path, monkeypatch, online_evals):
    config_dir = tmp_path / "configs" / "attempt_1" / "resolved"
    config_dir.mkdir(parents=True)
    monkeypatch.setenv("PRL_ATTEMPT_CONFIG_DIR", str(config_dir))
    monkeypatch.setenv("PRL_ATTEMPT_LOG_DIR", str(tmp_path / "logs" / "attempt_1"))
    online.run(online_evals)
    assert (config_dir / "online-eval.json").exists()
    assert sorted(path.name for path in (tmp_path / "configs").iterdir()) == ["attempt_1"]


def test_the_online_evals_run_without_an_attempt_and_write_no_config(tmp_path: Path, monkeypatch, online_evals):
    monkeypatch.delenv("PRL_ATTEMPT_CONFIG_DIR", raising=False)
    monkeypatch.delenv("PRL_ATTEMPT_LOG_DIR", raising=False)
    monkeypatch.chdir(tmp_path)
    online.run(online_evals)
    assert list(tmp_path.iterdir()) == []
