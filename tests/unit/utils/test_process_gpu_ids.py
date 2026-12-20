import pytest

from prime_rl.utils.process import get_physical_gpu_ids, partition_gpus

GPU_A = "GPU-8932f937-d72c-4106-c12f-20bd9faed9f6"
GPU_B = "GPU-52f1b2a3-4c5d-6789-abcd-0123456789ab"


@pytest.mark.parametrize(
    "visible,expected",
    [
        (GPU_A, [GPU_A]),
        (f"{GPU_B},{GPU_A}", [GPU_B, GPU_A]),
        ("GPU-8932f937", ["GPU-8932f937"]),
        (f" 2, {GPU_A}, 0 ", [2, GPU_A, 0]),
        (" 2,0 ", [2, 0]),
        ("", []),
    ],
)
def test_visible_gpu_identifiers_keep_order_and_numeric_types(monkeypatch, visible, expected):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
    assert get_physical_gpu_ids() == expected
    assert [type(item) for item in get_physical_gpu_ids()] == [type(item) for item in expected]


def test_partitioned_uuid_masks_preserve_inference_then_trainer_selection(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", f"{GPU_B},2,{GPU_A}")
    inference, trainer = partition_gpus(1, 2)
    assert inference == [GPU_B]
    assert trainer == [2, GPU_A]
    assert ",".join(map(str, inference)) == GPU_B
    assert ",".join(map(str, trainer)) == f"2,{GPU_A}"


def test_uuid_visibility_still_enforces_requested_device_count(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", GPU_A)
    with pytest.raises(ValueError, match="only 1 physical GPU"):
        partition_gpus(1, 1)


def test_unrecognized_non_numeric_mask_remains_an_error(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "not-a-device")
    with pytest.raises(ValueError):
        get_physical_gpu_ids()
