"""Unit tests for orchestrator security telemetry, guardrails, and circuit breaker."""

from __future__ import annotations

import pytest
import verifiers.v1 as vf
from verifiers.v1.tasksets.harbor import HarborConfig
from verifiers.v1.trace import ModelCall, PolicyEvent

from prime_rl.configs.components.orchestrator import OrchestratorSection, OrchestratorSecurityConfig
from prime_rl.configs.components.orchestrator.sources import TrainConfig, TrainSourceConfig
from prime_rl.env.heads import EpisodeHead, TaskHead, TraceHead, trace_head
from prime_rl.orchestrator.metrics import (
    TrainEpisodes,
    check_security_events,
    extract_security_event_counts,
)


def _vf_trace(*, info: dict | None = None, calls: list[ModelCall] | None = None) -> vf.Trace:
    return vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(type="Task", data=vf.TaskData(idx=0, prompt="hi")),
        info=info or {},
        calls=calls or [],
    )


def _episode(trace_id: str, security_events: dict[str, int] | None = None) -> EpisodeHead:
    return EpisodeHead(
        id=f"ep-{trace_id}",
        task=TaskHead(type="Task", idx=0),
        group=vf.GroupInfo(id="g0", index=0, size=1),
        ok=True,
        traces=[
            TraceHead(
                id=trace_id,
                task=TaskHead(type="Task", idx=0),
                ok=True,
                is_completed=True,
                security_events=security_events or {},
            )
        ],
    )


def _source_with_runtime(runtime: vf.RuntimeConfig) -> TrainSourceConfig:
    return TrainSourceConfig(
        env=vf.SingleAgentEnvConfig(
            taskset=HarborConfig(id="harbor", dataset="demo"),
            agent=vf.AgentConfig(runtime=runtime),
        )
    )


def test_trace_head_extracts_security_event_counts_and_policy_fallback() -> None:
    clean = trace_head(_vf_trace(), training=False)
    assert clean.security_events == {}

    from_info = trace_head(
        _vf_trace(info={"security_event_counts": {"egress_blocked": 3, "aux_rate_limited": 1}}),
        training=False,
    )
    assert from_info.security_events == {"egress_blocked": 3, "aux_rate_limited": 1}

    from_policy_calls = trace_head(
        _vf_trace(
            calls=[
                ModelCall(policy=PolicyEvent(code="provider_capability", paths=["tools[0]"])),
                ModelCall(),
            ]
        ),
        training=False,
    )
    assert from_policy_calls.security_events == {"capability_mediated": 1}


def test_metrics_emit_security_counts_only_when_present() -> None:
    clean = TrainEpisodes([_episode("t1")])
    clean_metrics = clean.metrics.snapshot(prefix="train/agg", subset="all").to_dict()
    assert not any("/security/" in key for key in clean_metrics)

    flagged = TrainEpisodes(
        [
            _episode("t1", {"egress_blocked": 2, "models_rate_limited": 1}),
            _episode("t2", {}),
        ]
    )
    metrics = flagged.metrics.snapshot(prefix="train/agg", subset="all").to_dict()
    assert metrics["train/agg/all/agent/security/has_event/mean"] == pytest.approx(0.5)
    assert metrics["train/agg/all/agent/security/egress_blocked"] == 2.0
    assert metrics["train/agg/all/agent/security/models_rate_limited"] == 1.0


def test_check_security_events_aggregates_and_trips_circuit_breaker() -> None:
    rollout_metrics = {
        "train/agg/all/agent/security/has_event/mean": 0.5,
        "train/agg/all/agent/security/egress_blocked": 3.0,
        "train/agg/all/subagent/security/egress_blocked": 2.0,
        "train/agg/all/agent/security/aux_rate_limited": 1.0,
        # Agent literally named "security" must still parse cleanly via rsplit.
        "train/agg/all/security/security/models_rate_limited": 2.0,
        # Per-env duplicates must not be double-counted.
        "train/demo/all/agent/security/egress_blocked": 3.0,
    }
    assert extract_security_event_counts(rollout_metrics) == {
        "aux_rate_limited": 1,
        "egress_blocked": 5,
        "models_rate_limited": 2,
    }

    # Within limit: warns but does not raise.
    counts = check_security_events(
        rollout_metrics,
        OrchestratorSecurityConfig(max_security_events_per_step=8),
        step=7,
    )
    assert counts == {"aux_rate_limited": 1, "egress_blocked": 5, "models_rate_limited": 2}

    # Over limit: trips circuit breaker.
    with pytest.raises(RuntimeError, match="Security circuit breaker tripped at step 7"):
        check_security_events(
            rollout_metrics,
            OrchestratorSecurityConfig(max_security_events_per_step=7),
            step=7,
        )


def test_opt_in_network_security_guardrails() -> None:
    # Default config remains non-breaking for unrestricted runtimes.
    section = OrchestratorSection(train=TrainConfig(source=[_source_with_runtime(vf.DockerConfig())]))
    assert section.security.require_restricted_network is False
    assert section.security.require_offline is False

    # require_restricted_network rejects SubprocessConfig and unrestricted DockerConfig.
    with pytest.raises(ValueError, match="does not enforce network policies"):
        OrchestratorSection(
            train=TrainConfig(source=[_source_with_runtime(vf.SubprocessConfig())]),
            security=OrchestratorSecurityConfig(require_restricted_network=True),
        )
    with pytest.raises(ValueError, match="unrestricted egress"):
        OrchestratorSection(
            train=TrainConfig(source=[_source_with_runtime(vf.DockerConfig())]),
            security=OrchestratorSecurityConfig(require_restricted_network=True),
        )
    # Restricted allowlist passes require_restricted_network, fails require_offline.
    OrchestratorSection(
        train=TrainConfig(source=[_source_with_runtime(vf.DockerConfig(allow=["pypi.org"]))]),
        security=OrchestratorSecurityConfig(require_restricted_network=True),
    )
    with pytest.raises(ValueError, match="violating orchestrator.security.require_offline"):
        OrchestratorSection(
            train=TrainConfig(source=[_source_with_runtime(vf.DockerConfig(allow=["pypi.org"]))]),
            security=OrchestratorSecurityConfig(require_offline=True),
        )
    # Framework-only offline passes both.
    OrchestratorSection(
        train=TrainConfig(source=[_source_with_runtime(vf.DockerConfig(allow=[]))]),
        security=OrchestratorSecurityConfig(require_offline=True),
    )
