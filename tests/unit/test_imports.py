import json
import subprocess
import sys

import pytest

GPU_STACK = ["torch", "transformers", "vllm", "prime_rl.trainer"]


@pytest.mark.parametrize(
    ("entry_points", "unused"),
    [
        (["prime_rl.components.env_worker_pool", "prime_rl.eval.online"], GPU_STACK),
        # The orchestrator writes its checkpoints and scores GRPO groups with torch.
        (["prime_rl.orchestrator.orchestrator"], [name for name in GPU_STACK if name != "torch"]),
        # A trainer imports only its own model family's kernels, once it builds the model.
        (["prime_rl.trainer.rl.train"], ["vllm", "fla", "mamba_ssm", "tilelang", "prime_rl.orchestrator"]),
    ],
    ids=["env-worker-and-eval", "orchestrator", "trainer"],
)
def test_entry_point_does_not_import_other_processes_stack(entry_points, unused):
    code = f"import json, sys, {', '.join(entry_points)}; print(json.dumps([m for m in {unused} if m in sys.modules]))"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout.splitlines()[-1]) == []
