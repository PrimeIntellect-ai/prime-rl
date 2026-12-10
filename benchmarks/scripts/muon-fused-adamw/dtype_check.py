"""Steps a Muon AdamW group whose gradients are bf16 while its params are fp32, on one GPU, and prints what happens.

uv run --no-sync python dtype_check.py
"""

import torch

from prime_rl.trainer.optim.muon import Muon

params = [torch.nn.Parameter(torch.randn(16, device="cuda")), torch.nn.Parameter(torch.randn(8, 4, device="cuda"))]
optimizer = Muon([dict(params=params, algorithm="adamw")], lr=0.02)
for param in params:
    param.grad_dtype = None
    param.grad = torch.randn_like(param, dtype=torch.bfloat16)
try:
    optimizer.step()
    torch.cuda.synchronize()
    print(f"stepped, momentum dtype {optimizer.state[params[0]]['momentum'].dtype}")
except RuntimeError as error:
    print(f"raised RuntimeError: {error}")
