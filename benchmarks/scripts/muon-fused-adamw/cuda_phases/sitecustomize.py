"""Time named Python functions on the GPU, per call, in every rank, without editing the project: put this directory on
PYTHONPATH. Answers "how long does this call take on the GPU, step by step" (an optimizer step, a forward) for arms
that cannot carry the same in-code timer, e.g. a base commit against a branch.

CUDA_PHASES (comma-separated `module:Qualified.name`) are wrapped when their module is first imported (or at startup
if already imported); a missing target is reported once on stderr and skipped. Each call records a pair of CUDA events
on the current stream around the call, and its host wall time. A call's events are read at the target's next call or
at exit, so timing adds no host sync when the program syncs between calls (a training step does); otherwise the read
waits for the previous call's work.

The GPU span is everything the current stream runs between the two events, idle time included: a call whose launches
outpace the GPU reads as its kernels, one whose host launches are slower than the GPU reads as host time, and a call
that starts while the stream still runs earlier work reads from where the stream reaches it. Work on other streams
counts only if the current stream waits on it before the call returns.

Enabled only when CUDA_PHASES_OUT is set, the command line contains CUDA_PHASES_MATCH (default "prime_rl.trainer"), and
$RANK is in CUDA_PHASES_RANKS (default "all").

Output: $CUDA_PHASES_OUT/cuda_phases_rank<RANK>.jsonl, one line per call, `{"step": n, "<qualname>/gpu_s": seconds,
"<qualname>/host_s": seconds}`, where n counts that target's calls from 1. With one call per training step (an
optimizer step) n is the step number, so ../run_metrics.py and ../paired_rounds.py read the file as a run's metrics.

Example: the optimizer step of prime-rl's Muon, per step and rank:
  PYTHONPATH=<this dir> CUDA_PHASES_OUT=<dir> CUDA_PHASES=prime_rl.trainer.optim.muon:Muon.step uv run sft ...
Shadows the interpreter's own sitecustomize (Ubuntu's only installs apport).
"""

import os
import sys


def _start():
    import atexit
    import functools
    import importlib.abc
    import json
    import threading
    import time

    path = os.path.join(os.environ["CUDA_PHASES_OUT"], f"cuda_phases_rank{os.environ['RANK']}.jsonl")
    out = open(path, "a", buffering=1)
    lock = threading.Lock()
    targets = {}
    for spec in filter(None, (s.strip() for s in os.environ["CUDA_PHASES"].split(","))):
        module, qualname = spec.split(":")
        targets.setdefault(module, []).append(qualname)
    unread = {}

    def flush(name):
        if name not in unread:
            return
        n, start, end, host_s = unread.pop(name)
        end.synchronize()
        record = {"step": n, f"{name}/gpu_s": start.elapsed_time(end) / 1000, f"{name}/host_s": host_s}
        with lock:
            out.write(json.dumps(record) + "\n")

    def timed(fn, name):
        calls = 0

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            nonlocal calls
            import torch

            flush(name)
            calls += 1
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            t0 = time.perf_counter()
            start.record()
            try:
                return fn(*args, **kwargs)
            finally:
                end.record()
                unread[name] = (calls, start, end, time.perf_counter() - t0)

        return wrapper

    def patch(module_name, qualnames):
        module = sys.modules[module_name]
        for qualname in qualnames:
            *path, attr = qualname.split(".")
            owner = module
            try:
                for part in path:
                    owner = getattr(owner, part)
                original = owner.__dict__[attr] if attr in getattr(owner, "__dict__", {}) else getattr(owner, attr)
            except (AttributeError, KeyError):
                print(f"cuda_phases: no {module_name}:{qualname}", file=sys.stderr)
                continue
            if isinstance(original, staticmethod):
                wrapped = staticmethod(timed(original.__func__, qualname))
            elif isinstance(original, classmethod):
                wrapped = classmethod(timed(original.__func__, qualname))
            else:
                wrapped = timed(original, qualname)
            setattr(owner, attr, wrapped)

    class PatchOnImport(importlib.abc.MetaPathFinder):
        resolving = threading.local()

        def find_spec(self, fullname, path, target=None):
            if fullname not in targets or getattr(self.resolving, "name", None) == fullname:
                return None
            self.resolving.name = fullname
            try:
                for finder in sys.meta_path:
                    if finder is self:
                        continue
                    spec = finder.find_spec(fullname, path, target) if hasattr(finder, "find_spec") else None
                    if spec is not None and spec.loader is not None:
                        exec_module = spec.loader.exec_module

                        def exec_and_patch(module, exec_module=exec_module):
                            exec_module(module)
                            patch(fullname, targets.pop(fullname, []))

                        spec.loader.exec_module = exec_and_patch
                        return spec
                return None
            finally:
                self.resolving.name = None

    for module_name in [m for m in targets if m in sys.modules]:
        patch(module_name, targets.pop(module_name))
    sys.meta_path.insert(0, PatchOnImport())
    atexit.register(lambda: [flush(name) for name in list(unread)])


if (
    os.environ.get("CUDA_PHASES_OUT")
    and os.environ.get("CUDA_PHASES")
    and os.environ.get("CUDA_PHASES_MATCH", "prime_rl.trainer") in " ".join(getattr(sys, "orig_argv", sys.argv))
    and os.environ.get("RANK") is not None
    and (
        os.environ.get("CUDA_PHASES_RANKS", "all") == "all"
        or os.environ["RANK"] in os.environ["CUDA_PHASES_RANKS"].split(",")
    )
):
    os.makedirs(os.environ["CUDA_PHASES_OUT"], exist_ok=True)
    _start()
