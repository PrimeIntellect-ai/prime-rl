import threading
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
from torch.distributed.checkpoint import load as dcp_load
from torch.distributed.checkpoint import save as dcp_save
from torch.optim import Optimizer

from prime_rl.configs.components.trainer.ckpt import TrainerCheckpointConfig
from prime_rl.trainer.ckpt import AppState, CheckpointManager, ModelFiles, PinnedStager, Progress
from prime_rl.trainer.optim.muon import Muon
from prime_rl.trainer.optim.state_offload import CPUOffloadOptimizer
from prime_rl.trainer.utils import get_dcp_group

pytestmark = [pytest.mark.gpu]


class TrainedPair(NamedTuple):
    reference_model: torch.nn.Module
    reference_optimizer: Optimizer
    offloaded_model: torch.nn.Module
    offloaded_optimizer: CPUOffloadOptimizer


def make_model(seed: int) -> torch.nn.Sequential:
    torch.manual_seed(seed)
    model = torch.nn.Sequential(torch.nn.Linear(64, 128), torch.nn.GELU(), torch.nn.Linear(128, 32))
    return model.cuda()


def run_steps(model: torch.nn.Module, optimizer: Optimizer, num_steps: int, seed: int) -> None:
    torch.manual_seed(seed)
    for _ in range(num_steps):
        batch = torch.randn(16, 64, device="cuda")
        loss = model(batch).square().mean()
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()


def assert_params_equal(reference_model: torch.nn.Module, model: torch.nn.Module) -> None:
    for (name, reference_param), (_, param) in zip(reference_model.named_parameters(), model.named_parameters()):
        assert torch.equal(reference_param, param), f"param mismatch: {name}"


def assert_states_offloaded(optimizer: CPUOffloadOptimizer) -> None:
    for param in optimizer.state:
        for key, value in optimizer.state[param].items():
            assert value.device.type == "cpu", f"state '{key}' on {value.device}, expected cpu"
            assert key == "step" or value.is_pinned(), f"state '{key}' not pinned"


def assert_state_dicts_equal(saved: dict, restored: dict) -> None:
    assert saved["param_groups"] == restored["param_groups"]
    assert saved["state"].keys() == restored["state"].keys()
    for index in saved["state"]:
        assert saved["state"][index].keys() == restored["state"][index].keys()
        for key, saved_value in saved["state"][index].items():
            restored_value = restored["state"][index][key]
            if isinstance(saved_value, torch.Tensor):
                assert torch.equal(saved_value.cpu(), restored_value.cpu()), f"state[{index}]['{key}'] mismatch"
            else:
                assert saved_value == restored_value, f"state[{index}]['{key}'] mismatch"


def state_data_ptrs(optimizer: CPUOffloadOptimizer) -> dict[tuple[int, str], int]:
    return {
        (id(param), key): value.data_ptr() for param in optimizer.state for key, value in optimizer.state[param].items()
    }


@pytest.fixture
def trained_pair() -> TrainedPair:
    reference_model = make_model(0)
    reference_optimizer = torch.optim.AdamW(reference_model.parameters(), lr=1e-2)
    run_steps(reference_model, reference_optimizer, num_steps=3, seed=1)

    offloaded_model = make_model(0)
    offloaded_optimizer = CPUOffloadOptimizer(torch.optim.AdamW(offloaded_model.parameters(), lr=1e-2))
    run_steps(offloaded_model, offloaded_optimizer, num_steps=3, seed=1)

    return TrainedPair(reference_model, reference_optimizer, offloaded_model, offloaded_optimizer)


def test_offloaded_steps_match_plain_adamw(trained_pair: TrainedPair) -> None:
    assert_params_equal(trained_pair.reference_model, trained_pair.offloaded_model)


def test_states_are_on_cpu_and_pinned_between_steps(trained_pair: TrainedPair) -> None:
    assert_states_offloaded(trained_pair.offloaded_optimizer)


def test_state_dict_round_trip_is_exact_and_training_continues(trained_pair: TrainedPair) -> None:
    optimizer = trained_pair.offloaded_optimizer

    saved = optimizer.state_dict()
    optimizer.load_state_dict(saved)
    restored = optimizer.state_dict()

    assert_state_dicts_equal(saved, restored)
    assert_states_offloaded(optimizer)

    run_steps(trained_pair.reference_model, trained_pair.reference_optimizer, num_steps=1, seed=2)
    run_steps(trained_pair.offloaded_model, optimizer, num_steps=1, seed=2)
    assert_params_equal(trained_pair.reference_model, trained_pair.offloaded_model)


def test_offloaded_step_does_not_synchronize(trained_pair: TrainedPair) -> None:
    model, optimizer = trained_pair.offloaded_model, trained_pair.offloaded_optimizer
    model(torch.randn(16, 64, device="cuda")).square().mean().backward()
    torch.cuda.set_sync_debug_mode("error")
    try:
        optimizer.step()
    finally:
        torch.cuda.set_sync_debug_mode("default")


def test_offload_reuses_pinned_buffers_across_steps() -> None:
    model = make_model(0)
    optimizer = CPUOffloadOptimizer(torch.optim.AdamW(model.parameters(), lr=1e-2))
    run_steps(model, optimizer, num_steps=2, seed=1)

    pointers_before = state_data_ptrs(optimizer)

    run_steps(model, optimizer, num_steps=1, seed=2)

    pointers_after = state_data_ptrs(optimizer)
    assert pointers_before.keys() == pointers_after.keys()
    for key, pointer in pointers_before.items():
        assert pointers_after[key] == pointer, f"state buffer reallocated for {key}"


def test_checkpoint_resume_restores_param_groups(tmp_path) -> None:
    """Muon keeps its step count in the param groups, which an in-place offloaded load does not reach."""

    def setup():
        model = make_model(0)
        groups = [
            dict(params=[p for p in model.parameters() if p.ndim == 2], algorithm="muon"),
            dict(params=[p for p in model.parameters() if p.ndim == 1], algorithm="adamw"),
        ]
        optimizer = Muon(groups, lr=1e-2)
        return model, CPUOffloadOptimizer(optimizer)

    model, optimizer = setup()
    run_steps(model, optimizer, num_steps=3, seed=1)
    dcp_save({"app": AppState(model, [optimizer], progress=None)}, checkpoint_id=tmp_path)
    run_steps(model, optimizer, num_steps=2, seed=2)

    resumed_model, resumed_optimizer = setup()
    dcp_load({"app": AppState(resumed_model, [resumed_optimizer], progress=None)}, checkpoint_id=tmp_path)
    assert [group["step"] for group in resumed_optimizer.param_groups] == [3, 3]
    run_steps(resumed_model, resumed_optimizer, num_steps=2, seed=2)
    assert_params_equal(model, resumed_model)


def test_offloaded_async_save_writes_after_it_returned(tmp_path) -> None:
    """With an offload optimizer the async save finishes staging before it returns; a write that only starts
    afterwards must still get the staged state."""
    dist.init_process_group("gloo", init_method="tcp://127.0.0.1:29515", world_size=1, rank=0)
    try:
        model = make_model(0)
        optimizer = CPUOffloadOptimizer(torch.optim.AdamW(model.parameters(), lr=1e-2))
        run_steps(model, optimizer, num_steps=1, seed=1)
        manager = CheckpointManager(tmp_path, TrainerCheckpointConfig(async_save=True), Mock(spec=ModelFiles))
        manager.stager = PinnedStager()
        manager.write_group = dist.new_group(backend="gloo")
        manager.writer = ThreadPoolExecutor(max_workers=1)
        # Hold the writer thread until save() has returned
        release = threading.Event()
        manager.writer.submit(release.wait)

        manager.save(1, model, [optimizer], Progress(step=1))
        release.set()
        manager.wait()

        assert (manager.get_ckpt_path(1) / ".metadata").exists()
    finally:
        dist.destroy_process_group()
        get_dcp_group.cache_clear()


def test_offloaded_fp8_muon_matches_and_round_trips() -> None:
    """FP8 Muon momentum (E4M3 values and FP32 scales) moves between pinned CPU buffers and the GPU unchanged."""

    def muon(model: torch.nn.Module) -> Muon:
        matrices = [p for p in model.parameters() if p.ndim == 2]
        others = [p for p in model.parameters() if p.ndim < 2]
        groups = [dict(params=matrices, algorithm="muon"), dict(params=others, algorithm="adamw")]
        return Muon(groups, lr=1e-2, fp8_momentum=True)

    reference_model, offloaded_model = make_model(0), make_model(0)
    reference_optimizer, offloaded_optimizer = muon(reference_model), CPUOffloadOptimizer(muon(offloaded_model))
    run_steps(reference_model, reference_optimizer, num_steps=3, seed=1)
    run_steps(offloaded_model, offloaded_optimizer, num_steps=3, seed=1)
    assert_params_equal(reference_model, offloaded_model)
    assert_states_offloaded(offloaded_optimizer)
    momenta = [state for state in offloaded_optimizer.state.values() if "momentum_fp8" in state]
    assert len(momenta) == 2 and all(state["momentum_fp8"].dtype == torch.float8_e4m3fn for state in momenta)

    saved = offloaded_optimizer.state_dict()
    restored_model = make_model(0)
    with torch.no_grad():
        for param, value in zip(restored_model.parameters(), offloaded_model.parameters()):
            param.copy_(value)
    restored = CPUOffloadOptimizer(muon(restored_model))
    restored.load_state_dict(saved)
    assert_state_dicts_equal(saved, restored.state_dict())
    run_steps(offloaded_model, offloaded_optimizer, num_steps=2, seed=2)
    run_steps(restored_model, restored, num_steps=2, seed=2)
    assert_params_equal(offloaded_model, restored_model)
