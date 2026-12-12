from unittest.mock import Mock

import pytest

from prime_rl.utils import progress


@pytest.mark.parametrize(("rank", "enabled"), [("0", True), ("1", True), ("0", False)])
def test_only_configured_rank_zero_reports(monkeypatch, rank, enabled):
    monkeypatch.setenv("RANK", rank)
    monkeypatch.setenv("PRIME_RUN_API_URL", "http://run" if enabled else "")
    monkeypatch.setenv("PRIME_RUN_COMPONENT", "trainer")
    monkeypatch.setenv("PRIME_RUN_PROGRESS_TOKEN", "key")
    reporter = Mock()
    monkeypatch.setattr(progress, "_Reporter", reporter)
    progress._reporter.cache_clear()
    try:
        progress.report_progress("model_loading")
        if rank == "0" and enabled:
            reporter.assert_called_once_with("http://run", "key", "trainer")
            reporter.return_value.send.assert_called_once()
        else:
            reporter.assert_not_called()
    finally:
        progress._reporter.cache_clear()
