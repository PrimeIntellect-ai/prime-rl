"""Load a truncated model through the trainer's setup path and write each rank's SHA-256 per local state-dict entry.

torchrun --nproc-per-node 8 benchmarks/scripts/dsv4-dequant-load-parity/load_and_digest.py MODEL_DIR 5 OUT
"""

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor

import prime_rl.trainer.model as trainer_model
from prime_rl.configs.components.trainer.model import TrainerModelConfig
from prime_rl.trainer.moe_runtime import setup_moe_comm_env
from prime_rl.trainer.parallel_dims import get_parallel_dims, resolve_ep
from prime_rl.trainer.utils import setup_torch_distributed


def digest(tensor: torch.Tensor) -> str:
    """SHA-256 of a tensor's local bytes."""
    if isinstance(tensor, DTensor):
        tensor = tensor.to_local()
    return hashlib.sha256(
        tensor.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy().tobytes()
    ).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model_dir")
    parser.add_argument("num_layers", type=int)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--freeze-engram-tables", action="store_true")
    parser.add_argument("--optimization-dtype", default="float32", choices=["float32", "bfloat16"])
    args = parser.parse_args()

    config = TrainerModelConfig(
        name=args.model_dir,
        ep=8,
        debug={"num_layers": args.num_layers},
        compile=None,
        ac=None,
        ac_offloading=None,
        offload="none",
        freeze_engram_tables=args.freeze_engram_tables,
        optimization_dtype=args.optimization_dtype,
    )
    setup_moe_comm_env(config)
    setup_torch_distributed()
    resolve_ep(config)
    parallel_dims = get_parallel_dims(config)
    rank = dist.get_rank()
    source = Path(trainer_model.__file__).resolve().parent
    record = {
        "rank": rank,
        "world_size": dist.get_world_size(),
        "commit": subprocess.run(
            ["git", "-C", str(source), "rev-parse", "HEAD"], capture_output=True, text=True
        ).stdout.strip(),
        "model_dir": args.model_dir,
        "num_layers": args.num_layers,
        "optimization_dtype": args.optimization_dtype,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_file = args.out_dir / f"rank{rank}.json"

    torch.cuda.reset_peak_memory_stats()
    dist.barrier()
    torch.cuda.synchronize()
    start = time.perf_counter()
    try:
        model = trainer_model.setup_model(config, parallel_dims, loading_from_checkpoint_later=False)
    except Exception as error:
        record["error_type"] = type(error).__name__
        record["error_message"] = str(error)
        out_file.write_text(json.dumps(record, indent=1))
        raise
    torch.cuda.synchronize()
    dist.barrier()
    record["load_seconds"] = time.perf_counter() - start
    record["peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
    record["peak_reserved_gib"] = torch.cuda.max_memory_reserved() / 2**30
    record["digests"] = {
        name: {"dtype": str(tensor.dtype), "shape": list(tensor.shape), "sha256": digest(tensor)}
        for name, tensor in model.state_dict().items()
    }
    out_file.write_text(json.dumps(record, indent=1))
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
