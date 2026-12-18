"""DeepSeek V4's clamped SwiGLU (`ClampedSilu`: ``silu(min(gate, limit)) * clamp(up, -limit, limit)``) as a quack gated
activation, so that the gathered expert compute's GEMM epilogues apply it: quack resolves a gated activation by name in
its activation maps, and its epilogue cache keys on the function's code and closure, so every limit compiles its own
kernels. The backward zeroes the gradient where the clamp saturates (``gate > limit``, ``|up| > limit``), boundary
inclusive as ``torch.clamp``'s backward."""

import functools

import torch.nn.functional as F


@functools.cache
def clamped_swiglu(limit: float) -> str:
    """Registers the clamped SwiGLU for ``limit`` with quack and returns its activation name."""
    from cutlass.cutlass_dsl import dsl_user_op
    from quack import activation as qa
    from quack import gemm_interface

    name = f"swiglu_clamp{limit:g}"

    def clamp(x, y, loc, ip):
        x = qa._minnumf(x, limit, loc=loc, ip=ip)
        y = qa._maxnumf(qa._minnumf(y, limit, loc=loc, ip=ip), -limit, loc=loc, ip=ip)
        return x, y

    @dsl_user_op
    def swiglu_clamped(x, y, *, loc=None, ip=None):
        x, y = clamp(x, y, loc, ip)
        return qa.swiglu(x, y, loc=loc, ip=ip)

    @dsl_user_op
    def dswiglu_clamped(x, y, dout, *, loc=None, ip=None):
        x_clamped, y_clamped = clamp(x, y, loc, ip)
        dx, dy, out = qa.dswiglu(x_clamped, y_clamped, dout, loc=loc, ip=ip)
        dx = qa._where_le(dx, x, limit, loc=loc, ip=ip)
        dy = qa._where_abs_le(dy, y, limit, loc=loc, ip=ip)
        return dx, dy, out

    qa.gate_fn_map[name] = swiglu_clamped
    qa.dgate_fn_map[name] = dswiglu_clamped
    gemm_interface.gated_to_pytorch_fn_map[name] = lambda gate, up: (
        F.silu(gate.clamp(max=limit)) * up.clamp(-limit, limit)
    )
    return name
