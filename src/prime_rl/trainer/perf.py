from collections.abc import Sequence

import torch
from torch import nn

from prime_rl.trainer.models.base import AttentionFlops, PreTrainedModelPrimeRL, count_active_params
from prime_rl.trainer.world import get_world
from prime_rl.utils.logger import get_logger


class FlopCounter:
    """Training FLOPs of packed documents.

    6 FLOPs per trainable and 4 per frozen active parameter per token (a frozen weight costs the forward and the
    gradient of its input, not its own), plus each sequence-mixing layer's FLOPs per document (a token attends only
    within its own document), plus the model's own count for a micro-batch's images (`multimodal_flops`), if it has
    one. The model is walked once, at construction.

    `flops_per_token_6dn` is the plain 6 * active params estimate (no attention, no frozen discount), for
    MFU comparable with the common 6ND convention.
    """

    def __init__(self, model: PreTrainedModelPrimeRL):
        active_params = model.num_active_params()
        self.flops_per_token_6dn = 6 * active_params
        # Parameters a model counts per image rather than per token (`multimodal_flops`) are left out here.
        per_image = {id(param) for param in getattr(model, "non_token_parameters", list)()}
        trainable_active_params = count_active_params(
            model, [param for param in model.parameters() if param.requires_grad and id(param) not in per_image]
        )
        self.matmul_flops_per_token = 4 * active_params + 2 * trainable_active_params
        self.attention_modules = [module for module in model.modules() if isinstance(module, AttentionFlops)]
        self.multimodal_flops = getattr(model, "multimodal_flops", None)

    def __call__(self, seq_lens: Sequence[int], mm_kwargs: dict | None = None) -> int:
        flops = sum(
            n * self.matmul_flops_per_token + sum(module.attention_flops(n) for module in self.attention_modules)
            for n in seq_lens
        )
        if mm_kwargs is not None and self.multimodal_flops is not None:
            flops += self.multimodal_flops(mm_kwargs)
        return flops


class PerfCounter:
    """
    Computes throughput (tokens/s) and MFU on a caller-provided duration:
    `get_step_tokens_per_second(tokens, fwd_bwd_time)` / `get_step_mfu(flops, fwd_bwd_time)`,
    with `flops` summed from `flop_counter(seq_lens)`.
    """

    def __init__(self, model: nn.Module):
        self._world = get_world()
        self._logger = get_logger()

        if torch.cuda.is_available():
            self.gpu_peak_flops = self._get_peak_flops(torch.cuda.get_device_name(torch.device("cuda")))
        else:
            self.gpu_peak_flops = 0
        self.flop_counter = FlopCounter(model)

    def get_step_tokens_per_second(self, tokens: int, fwd_bwd_time: float) -> float:
        """Single-step throughput from a caller-provided duration."""
        return tokens / fwd_bwd_time

    def get_step_mfu(self, flops: float, fwd_bwd_time: float) -> float:
        return 100 * flops / fwd_bwd_time / self.gpu_peak_flops / self._world.world_size

    def _get_peak_flops(self, device_name: str) -> float:
        """
        Peak BF16 FLOPs (without sparsity)

        From: https://github.com/pytorch/torchtitan/blob/05e47c38d99fdb1dd39aeba76f080e529a425c5c/torchtitan/tools/utils.py#L69
        """
        if "A100" in device_name:
            # https://www.nvidia.com/en-us/data-center/a100/
            return 312e12
        if "H100" in device_name or "H200" in device_name:
            # https://www.nvidia.com/en-us/data-center/h100/
            # https://resources.nvidia.com/en-us-data-center-overview-mc/en-us-data-center-overview/hpc-datasheet-sc23-h200
            if "NVL" in device_name:
                return 835e12
            elif "PCIe" in device_name:
                return 756e12
            else:  # For H100 SXM and other variants
                return 989e12
        if "GB200" in device_name or "GB300" in device_name:
            # Grace Blackwell Superchips, dense BF16 per GPU: 2,500 TFLOPS
            # https://www.nvidia.com/en-us/data-center/dgx-gb200/
            # https://www.nvidia.com/en-us/data-center/dgx-gb300/
            return 2.5e15
        if "B200" in device_name or "B300" in device_name:
            # https://nvdam.widen.net/s/wwnsxrhm2w/blackwell-datasheet-3384703
            # Checked after GB200/GB300 to avoid false match on "GB300"
            return 2.25e15  # This is half of the FLOPS reported in torchtitan
        # AMD Instinct GPUs
        if "MI300X" in device_name:
            # https://www.amd.com/en/products/accelerators/instinct/mi300/mi300x.html
            # Peak BF16: 1307.4 TFLOPS (matrix)
            return 1307.4e12
        if "MI325X" in device_name:
            # https://www.amd.com/en/products/accelerators/instinct/mi300/mi325x.html
            # Peak BF16: 1307.4 TFLOPS (matrix) - same compute dies as MI300X, more HBM3e
            return 1307.4e12
        else:
            self._logger.warning(f"Peak FLOPS undefined for `{device_name}`. Falling back to A100 (312 TFLOPS)")
            return 312e12


_PERF_COUNTER: PerfCounter | None = None


def get_perf_counter(model: nn.Module) -> PerfCounter:
    global _PERF_COUNTER
    if _PERF_COUNTER is None:
        _PERF_COUNTER = PerfCounter(model)

    return _PERF_COUNTER
