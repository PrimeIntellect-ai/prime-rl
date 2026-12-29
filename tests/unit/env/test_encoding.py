import numpy as np
import pytest

from prime_rl.env.encoding import pack, pack_buffer, unpack


@pytest.mark.parametrize("encode", [pack, pack_buffer])
def test_numpy_boolean_scalars_in_trace_info(encode):
    mask = np.array([True, False])
    info = unpack(encode({"any": mask.any(), "all": mask.all()}))

    assert isinstance(info, dict)
    assert info["any"] is True
    assert info["all"] is False
