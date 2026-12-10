"""Log the host-side arguments of one Python function on every call, without editing the project: put this directory
on PYTHONPATH.

Enabled only when ARG_LOG_OUT and ARG_LOG_TARGET ("package.module:function") are set and the process command line
contains ARG_LOG_MATCH (default "prime_rl.trainer"). When the target module finishes executing, its function is
replaced by a wrapper, so later `from module import function` statements bind the wrapper. Each call made outside
torch.compile tracing appends one JSON line to $ARG_LOG_OUT/args_rank<RANK>.jsonl: the call index, wall time in ns,
and every positional and keyword argument, with CPU tensors of at most ARG_LOG_MAX_NUMEL (default 65536) elements
and ints, floats, strings and lists of them written as values, and anything else as its type and shape. Device
tensors are never read, so the hook adds no host sync.

With ARG_LOG_TENSOR_LAYOUT=1, a device tensor also gets its layout, without reading it: `stride`, `offset` (storage
offset), `requires_grad`, `view` (whether it has a `_base`), `base_shape` and `base_stride` for a view, and `storage`, an
index shared by the arguments of one call that use the same storage, so aliasing between list entries shows (what
torch.compile guards and fakeifies). Lists and tuples holding tensors are then written entry by entry.

An `nn.Module` argument is written as its type plus, under `"module_classes"`, how many of its submodules (itself
included) are instances of each class, counted over every class in each submodule's MRO by qualified name, so a base
class's count includes its subclasses. With ARG_LOG_MODULE_CLASSES=0 it is written as its type only.

Example: how many modules of the trainer's model are `RMSNorm` or a subclass of it, from the model FSDP wraps:
  ARG_LOG_TARGET=prime_rl.trainer.model:setup_fsdp ...

When the target is a `torch.library.custom_op` (a CustomOpDef), its implementations are wrapped in place instead, so
the log has every eager call of the op, including the calls a compiled graph makes at run time.

Example: per-rank document lengths per micro-batch in prime-rl, from the host `seq_lens` its train loop passes:
  PYTHONPATH=<this dir> ARG_LOG_OUT=<dir> ARG_LOG_TARGET=prime_rl.utils.sequence:get_cu_seqlens_from_seq_lens ...
Example: when each rank first reaches the MoE dispatch inside the compiled layers (the arrival skew of a collective):
  ARG_LOG_TARGET=prime_rl.trainer.distributed.per_rank.overlapped:dispatch ...
Shadows the interpreter's own sitecustomize (Ubuntu's only installs apport).
"""

import os
import sys

if (
    os.environ.get("ARG_LOG_OUT")
    and os.environ.get("ARG_LOG_TARGET")
    and os.environ.get("ARG_LOG_MATCH", "prime_rl.trainer") in " ".join(getattr(sys, "orig_argv", sys.argv))
):
    import functools
    import importlib.abc
    import importlib.util
    import json
    import time

    _module_name, _function_name = os.environ["ARG_LOG_TARGET"].split(":")
    _max_numel = int(os.environ.get("ARG_LOG_MAX_NUMEL", "65536"))
    _module_classes = os.environ.get("ARG_LOG_MODULE_CLASSES", "1") != "0"
    _layout = os.environ.get("ARG_LOG_TENSOR_LAYOUT", "0") == "1"
    os.makedirs(os.environ["ARG_LOG_OUT"], exist_ok=True)
    _path = os.path.join(os.environ["ARG_LOG_OUT"], f"args_rank{os.environ.get('RANK', '0')}.jsonl")
    _calls = [0]

    def _value(v, storages=None):
        if isinstance(v, (bool, int, float, str)) or v is None:
            return v
        if isinstance(v, (list, tuple)) and all(isinstance(x, (bool, int, float, str)) for x in v):
            return list(v)
        torch = sys.modules.get("torch")
        if _layout and torch is not None and isinstance(v, (list, tuple)) and any(isinstance(x, torch.Tensor) for x in v):
            return [_value(x, storages) for x in v]
        if torch is not None and isinstance(v, torch.Tensor):
            if v.device.type == "cpu" and v.numel() <= _max_numel:
                return v.tolist()
            record = {"tensor": str(v.dtype), "device": str(v.device), "shape": list(v.shape)}
            if _layout:
                local = getattr(v, "_local_tensor", v)
                pointer = local.untyped_storage().data_ptr()
                storage = storages.setdefault(pointer, len(storages)) if storages is not None else None
                record.update(stride=list(local.stride()), offset=local.storage_offset(), requires_grad=v.requires_grad,
                              view=local._base is not None, storage=storage)
                if local._base is not None:
                    record.update(base_shape=list(local._base.shape), base_stride=list(local._base.stride()))
            return record
        if _module_classes and torch is not None and isinstance(v, torch.nn.Module):
            counts = {}
            for module in v.modules():
                for cls in type(module).__mro__:
                    name = f"{cls.__module__}.{cls.__qualname__}"
                    counts[name] = counts.get(name, 0) + 1
            return {"type": type(v).__name__, "module_classes": dict(sorted(counts.items()))}
        return {"type": type(v).__name__}

    def _wrap(function):
        @functools.wraps(function)
        def wrapper(*args, **kwargs):
            torch = sys.modules.get("torch")
            if torch is None or not torch.compiler.is_compiling():
                storages = {}
                record = {"call": _calls[0], "t_ns": time.time_ns(), "args": [_value(a, storages) for a in args],
                          "kwargs": {k: _value(v, storages) for k, v in kwargs.items()}}
                _calls[0] += 1
                with open(_path, "a") as out:
                    out.write(json.dumps(record) + "\n")
            return function(*args, **kwargs)

        return wrapper

    class _PatchLoader(importlib.abc.Loader):
        def __init__(self, loader):
            self._loader = loader

        def create_module(self, spec):
            return self._loader.create_module(spec)

        def exec_module(self, module):
            self._loader.exec_module(module)
            target = getattr(module, _function_name)
            backend_fns = getattr(target, "_backend_fns", None)
            if backend_fns is None:
                setattr(module, _function_name, _wrap(target))
            else:
                for device_type, function in list(backend_fns.items()):
                    backend_fns[device_type] = _wrap(function)

    class _PatchFinder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name != _module_name:
                return None
            sys.meta_path.remove(self)
            try:
                spec = importlib.util.find_spec(name)
            finally:
                sys.meta_path.insert(0, self)
            if spec is not None and spec.loader is not None:
                spec.loader = _PatchLoader(spec.loader)
            return spec

    sys.meta_path.insert(0, _PatchFinder())
