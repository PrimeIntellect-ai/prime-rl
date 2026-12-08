import pytest

from prime_rl.trainer.models.layers.mega_moe import check_nccl_max_ctas


@pytest.fixture
def nccl_env(monkeypatch):
    for name in ("NCCL_MAX_CTAS", "NCCL_MIN_CTAS", "NCCL_MIN_NCHANNELS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("NCCL_MAX_CTAS", "8")
    return monkeypatch


def test_nccl_max_ctas_within_the_reserved_sms(nccl_env):
    check_nccl_max_ctas(num_reserved_sms=16, num_concurrent=2)


@pytest.mark.parametrize("name", ["NCCL_MIN_CTAS", "NCCL_MIN_NCHANNELS"])
def test_nccl_minimum_at_most_max_ctas(nccl_env, name):
    nccl_env.setenv(name, "8")
    check_nccl_max_ctas(num_reserved_sms=16, num_concurrent=2)


@pytest.mark.parametrize("name", ["NCCL_MIN_CTAS", "NCCL_MIN_NCHANNELS"])
@pytest.mark.parametrize("value", ["16", "x"])
def test_nccl_minimum_above_max_ctas_is_refused(nccl_env, name, value):
    nccl_env.setenv(name, value)
    with pytest.raises(ValueError, match=name):
        check_nccl_max_ctas(num_reserved_sms=16, num_concurrent=2)
