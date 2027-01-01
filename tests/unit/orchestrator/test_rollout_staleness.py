from types import SimpleNamespace

import numpy as np
import pytest
import verifiers.v1 as vf
from verifiers.v1.types import WeightVersionSpan

from prime_rl.env.heads import _versions
from prime_rl.orchestrator.trajectories import sampled_version_spans, token_versions
from prime_rl.orchestrator.utils import Staleness, rollout_staleness
from prime_rl.transports.batch.types import UNLABELED, UNVERSIONED


@pytest.mark.parametrize("label_prefix", [True, False])
def test_rollout_staleness_is_max_token_staleness(label_prefix):
    spans = [
        WeightVersionSpan(version="default", start=0, end=4),
        WeightVersionSpan(version="7", start=4, end=10),
        WeightVersionSpan(version="9", start=10, end=12),
    ]
    if not label_prefix:
        spans = spans[1:]
    nodes = [
        SimpleNamespace(mask=np.array([False, True]), weight_versions=None),
        SimpleNamespace(mask=np.array([False] + [True] * 12), weight_versions=spans),
    ]
    # The head of the trace counts its sampled tokens per policy version.
    trace = SimpleNamespace(versions=_versions(SimpleNamespace(nodes=nodes)))
    work = vf.TrainWorkInfo(step=7, policy=vf.PolicySpan(start=6, end=9))
    episode = SimpleNamespace(run=vf.TrainRunInfo(id="run", work=work), traces=[trace])

    # Batch 11 trains on v10. Unlabelled tokens take the dispatch version v6:
    # 5 tokens of staleness 4, 6 of staleness 3, and 2 of staleness 1. The
    # rollout completed at v9, so 1 of its 4 steps of staleness is in-queue.
    assert rollout_staleness(episode, 11) == Staleness(rollout=4, in_flight=3, in_queue=1, token_sum=40, token_count=13)


@pytest.mark.parametrize("label_order", ["forward", "reverse"])
def test_policy_version_counts_include_unlabeled_gaps(label_order):
    spans = [
        WeightVersionSpan(version="2", start=1, end=2),
        WeightVersionSpan(version="4", start=3, end=5),
    ]
    if label_order == "reverse":
        spans.reverse()
    node = vf.MessageNode(
        message=vf.AssistantMessage(content="answer"),
        token_ids=list(range(8)),
        mask=[False, False, True, True, True, True, True, True],
        sampled=True,
        weight_versions=spans,
    )
    nodes = [node]
    assert token_versions(SimpleNamespace(nodes=nodes)).tolist() == [
        UNVERSIONED,
        UNVERSIONED,
        UNLABELED,
        2,
        UNLABELED,
        4,
        4,
        UNLABELED,
    ]
    assert _versions(SimpleNamespace(nodes=nodes)) == {UNLABELED: 3, 2: 1, 4: 2}


@pytest.mark.parametrize(
    ("spans", "error"),
    [
        ([(0, 3)], "outside"),
        ([(0, 2), (1, 2)], "Overlapping"),
    ],
)
def test_malformed_policy_version_spans_are_rejected(spans, error):
    labels = [WeightVersionSpan(version="1", start=start, end=end) for start, end in spans]
    with pytest.raises(ValueError, match=error):
        list(sampled_version_spans(2, labels))
