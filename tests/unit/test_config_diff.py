from typing import Annotated

import pytest
from pydantic import BaseModel

from prime_rl.configs.blocks.ckpt import ResumeConfig
from prime_rl.configs.components.orchestrator import OrchestratorConfig
from prime_rl.utils.diff import Frozen, Live, diff_config, frozen_raw_changes, merge_resumed_config


class Leaf(BaseModel):
    a: int = 1
    b: int = 2


class OtherLeaf(BaseModel):
    a: int = 1


class Source(BaseModel):
    name: str
    weight: Annotated[float, Live()] = 1.0


class Algo(BaseModel):
    kind: str = "grpo"
    penalty: Annotated[Leaf | None, Live()] = None


class Root(BaseModel):
    live: Annotated[Leaf, Live()] = Leaf()
    frozen: Leaf = Leaf()
    swappable: Leaf | OtherLeaf = Leaf()
    optional: Leaf | None = None
    live_optional: Annotated[Leaf | None, Live()] = None
    source: list[Source] = [Source(name="math"), Source(name="code")]
    regimes: dict[str, Source] = {"low": Source(name="low"), "high": Source(name="high")}
    algo: Algo = Algo()
    default_algo: Annotated[Algo, Frozen()] = Algo()


@pytest.mark.parametrize(
    ("new", "changes", "frozen"),
    [
        (Root(live=Leaf(b=3)), ["live.b"], []),
        (Root(frozen=Leaf(b=3)), [], ["frozen.b"]),
        (Root(swappable=OtherLeaf()), [], ["swappable"]),
        (Root(optional=Leaf()), [], ["optional"]),
        (Root(live_optional=Leaf()), ["live_optional"], []),
        (Root(source=[Source(name="math", weight=2.0), Source(name="code")]), ["source[0].weight"], []),
        (Root(source=[Source(name="code"), Source(name="math")]), [], ["source[0].name", "source[1].name"]),
        (Root(source=[Source(name="math")]), [], ["source"]),
        (Root(source=[Source(name="math"), Source(name="code"), Source(name="chat")]), [], ["source"]),
        (
            Root(regimes={"low": Source(name="low", weight=2.0), "high": Source(name="high")}),
            ["regimes.low.weight"],
            [],
        ),
        (
            Root(regimes={"low": Source(name="renamed"), "high": Source(name="high")}),
            [],
            ["regimes.low.name"],
        ),
        (Root(regimes={"low": Source(name="low")}), [], ["regimes"]),
        (Root(algo=Algo(penalty=Leaf())), ["algo.penalty"], []),
        (Root(algo=Algo(kind="echo")), [], ["algo.kind"]),
        (Root(algo=Algo(kind="echo", penalty=Leaf())), ["algo.penalty"], ["algo.kind"]),
        (Root(default_algo=Algo(penalty=Leaf())), [], ["default_algo.penalty"]),
    ],
    ids=[
        "live_subtree",
        "unmarked_leaf",
        "class_swap",
        "none_to_config",
        "live_none_to_config",
        "source_reweighted",
        "source_reordered",
        "source_removed",
        "source_added",
        "regime_reweighted",
        "regime_frozen_field",
        "regime_removed",
        "live_field_in_unmarked_subconfig",
        "frozen_field_beside_live_field",
        "live_and_frozen_change_together",
        "live_field_below_frozen_field",
    ],
)
def test_diff_config(new, changes, frozen):
    diff = diff_config(Root(), new)

    assert [change.path for change in diff.changes] == changes
    assert diff.frozen == frozen


def test_live_subconfig_changes_in_place():
    diff = diff_config(Root(algo=Algo(penalty=Leaf())), Root(algo=Algo(penalty=Leaf(b=3))))

    assert [change.path for change in diff.changes] == ["algo.penalty.b"]
    assert diff.frozen == []


@pytest.mark.parametrize(
    ("field", "algo", "frozen"),
    [
        ("algo", {"kind": "grpo", "penalty": {"a": 1, "b": 3}}, []),
        ("algo", {"kind": "echo", "penalty": None}, ["algo.kind"]),
        ("default_algo", {"kind": "grpo", "penalty": {"a": 1, "b": 3}}, ["default_algo.penalty"]),
    ],
    ids=["live_field", "frozen_field", "live_field_below_frozen_field"],
)
def test_frozen_raw_changes_skips_live_fields(field, algo, frozen):
    root = Root()
    raw = root.model_dump() | {field: algo}

    assert frozen_raw_changes(root, root.model_dump(), raw) == frozen


def test_markers_are_value_objects():
    """Markers compare by value and a copy of a field's metadata still decides live/frozen."""
    from dataclasses import replace

    assert Live() == Live() and Frozen() == Frozen() and Live() != Frozen()
    assert replace(Live()).live is True
    assert replace(Frozen()).live is False


def test_frozen_fields_accept_assignment():
    """A launcher may fill in a field that cannot change live, e.g. hosted training
    sets ``resume`` on the parsed config."""
    config = OrchestratorConfig()
    config.resume = ResumeConfig()

    assert diff_config(OrchestratorConfig(), config).frozen == ["resume"]


A = {"batch_size": 64, "max_staleness": 8, "source": [{"ratio": 1.0}, {"ratio": 1.0}]}
A_LIVE = {"batch_size": 128, "max_staleness": 8, "source": [{"ratio": 2.0}, {"ratio": 1.0}]}


@pytest.mark.parametrize(
    ("launch", "expected"),
    [
        (A, A_LIVE),
        (A | {"batch_size": 32}, A_LIVE | {"batch_size": 32}),
        (A | {"max_staleness": 4}, A_LIVE | {"max_staleness": 4}),
        (A | {"source": [{"ratio": 1.0}, {"ratio": 3.0}]}, A_LIVE | {"source": [{"ratio": 2.0}, {"ratio": 3.0}]}),
        (A | {"source": [{"ratio": 1.0}]}, A_LIVE | {"source": [{"ratio": 1.0}]}),
    ],
    ids=["unchanged", "launch_wins", "both_kept", "source_per_index", "source_count_changed"],
)
def test_merge_resumed_config(launch, expected):
    assert merge_resumed_config(A, A_LIVE, launch) == expected


def source(name: str | None, ratio: float, taskset: str = "math") -> dict:
    return {"name": name, "env": {"id": "", "taskset": {"id": taskset}}, "ratio": ratio}


SOURCES = {"source": [source("math", 1.0), source(None, 1.0, taskset="code")]}
SOURCES_LIVE = {"source": [source("math", 2.0), source(None, 3.0, taskset="code")]}


@pytest.mark.parametrize(
    ("launch", "expected"),
    [
        (
            [source(None, 1.0, taskset="code"), source("math", 1.0)],
            [source(None, 3.0, taskset="code"), source("math", 2.0)],
        ),
        ([source("math", 1.0), source("logic", 1.0)], [source("math", 2.0), source("logic", 1.0)]),
        ([source(None, 1.0, taskset="code")], [source(None, 3.0, taskset="code")]),
        (
            [source("math", 1.0, taskset="math-v2"), source(None, 1.0, taskset="code"), source("new", 5.0)],
            [source("math", 2.0, taskset="math-v2"), source(None, 3.0, taskset="code"), source("new", 5.0)],
        ),
        (
            [source("math", 1.0), source("code", 1.0, taskset="code")],
            [source("math", 2.0), source("code", 3.0, taskset="code")],
        ),
    ],
    ids=["reordered", "replaced", "removed", "updated_and_added", "named_as_resolved"],
)
def test_merge_resumed_config_matches_sources_by_name(launch, expected):
    assert merge_resumed_config(SOURCES, SOURCES_LIVE, {"source": launch}) == {"source": expected}
