"""Which GPU test groups a change selects (`scripts/gpu_ci.py`)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))
import gpu_ci  # noqa: E402

FULL = gpu_ci.SUITES["full"]
H100_UNIT = {"compile", "invariance", "offload", "vllm-parity", "dsv4", "rest"}
E2E = {group.name for group in FULL.groups if group.name.startswith(("reverse_text", "alphabet_sort", "pretrain"))}


def selected(*changed: str) -> set[str]:
    return {group.name for group in gpu_ci.affected(FULL, list(changed))}


@pytest.mark.parametrize(
    ("changed", "runs", "skips"),
    [
        pytest.param("src/prime_rl/orchestrator/orchestrator.py", E2E, H100_UNIT, id="orchestrator"),
        pytest.param("src/prime_rl/env/worker.py", E2E, H100_UNIT, id="env"),
        pytest.param("src/prime_rl/trainer/models/glm5_next/modeling_glm5_next.py", {"vllm-parity"}, E2E, id="glm"),
        pytest.param(
            "src/prime_rl/trainer/models/qwen3/modeling_qwen3.py",
            E2E - {"reverse_text_moe"} | {"vllm-parity"},
            {"dsv4", "reverse_text_moe"},
            id="qwen3",
        ),
        pytest.param("src/prime_rl/trainer/sft/data.py", {"reverse_text_sft", "pretrain"}, {"vllm-parity"}, id="sft"),
        pytest.param(
            "src/prime_rl/trainer/models/kernels/deepseek_v4/dsv4_sparse_attn.py",
            {"dsv4", "b200-kernels", "vllm-parity"},
            E2E,
            id="dsv4-kernel",
        ),
        pytest.param(
            "src/prime_rl/inference/vllm/worker/filesystem.py", {"reverse_text"}, {"vllm-parity"}, id="vllm-worker"
        ),
        pytest.param("src/prime_rl/inference/patches.py", {"vllm-parity", "reverse_text"}, {"dsv4"}, id="plugins"),
        # The configs import verifiers' config classes
        pytest.param("deps/verifiers", E2E | H100_UNIT, {"b200-kernels"}, id="verifiers"),
        pytest.param("tests/integration/configs/reverse-text/start.toml", {"reverse_text"}, {"pretrain"}, id="config"),
    ],
)
def test_a_change_selects_the_groups_that_use_it(changed: str, runs: set[str], skips: set[str]):
    groups = selected(changed)
    assert runs <= groups
    assert not skips & groups


@pytest.mark.parametrize("changed", ["uv.lock", "scripts/modal_ci.py", ".github/workflows/gpu.yml"])
def test_the_environment_selects_every_group(changed: str):
    assert selected(changed) == {group.name for group in FULL.groups}


@pytest.mark.parametrize("changed", ["docs/training.md", "recipes/glm-5.3/rl.toml", "skills/configs/SKILL.md"])
def test_files_no_test_reads_select_nothing(changed: str):
    assert selected(changed) == set()


@pytest.mark.parametrize("suite", ["tiny", "full"])
def test_every_gpu_test_file_is_in_a_group(suite: str):
    suite = gpu_ci.SUITES[suite]
    marked = {
        path.relative_to(gpu_ci.REPO).as_posix()
        for root in ("tests/unit", "tests/integration")
        for path in (gpu_ci.REPO / root).rglob("test_*.py")
        if f"mark.{suite.marker}" in path.read_text()
    }
    grouped = {file for group in suite.groups for file in suite.test_files(group)}
    assert marked - set(suite.ignore) <= grouped
