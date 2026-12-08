import pytest

from prime_rl.trainer.models.layers import mega_moe
from prime_rl.trainer.models.layers.mega_moe import check_nccl_max_ctas


@pytest.fixture
def nccl_env(monkeypatch, tmp_path):
    for name in ("NCCL_MAX_CTAS", "NCCL_MIN_CTAS", "NCCL_MIN_NCHANNELS", "NCCL_CONF_FILE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(mega_moe, "NCCL_SYSTEM_CONF_FILE", str(tmp_path / "etc-nccl.conf"))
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


@pytest.mark.parametrize("conf_file", ["NCCL_CONF_FILE", "home", "system"])
def test_nccl_minimum_from_a_conf_file_is_refused(nccl_env, tmp_path, conf_file):
    path = {
        "NCCL_CONF_FILE": tmp_path / "custom.conf",
        "home": tmp_path / ".nccl.conf",
        "system": tmp_path / "etc-nccl.conf",
    }[conf_file]
    path.write_text("# site defaults\nNCCL_DEBUG=WARN\nNCCL_MIN_NCHANNELS=16\n")
    if conf_file == "NCCL_CONF_FILE":
        nccl_env.setenv("NCCL_CONF_FILE", str(path))
    with pytest.raises(ValueError, match="NCCL_MIN_NCHANNELS=16"):
        check_nccl_max_ctas(num_reserved_sms=16, num_concurrent=2)


def test_the_environment_overrides_a_conf_file(nccl_env, tmp_path):
    (tmp_path / ".nccl.conf").write_text("NCCL_MIN_NCHANNELS=16\n")
    nccl_env.setenv("NCCL_MIN_NCHANNELS", "4")
    check_nccl_max_ctas(num_reserved_sms=16, num_concurrent=2)
