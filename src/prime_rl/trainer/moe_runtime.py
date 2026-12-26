import importlib.util

import torch
from torch import nn
from torch.distributed import ProcessGroup
from torch.distributed.tensor.parallel import parallelize_module

from prime_rl.configs.components.trainer.model import TrainerModelConfig
from prime_rl.configs.components.trainer.moe import (
    BF16MoEComputeConfig,
    DeepEPMoEDispatchConfig,
    DeepGemmFP8MoEComputeConfig,
    MegaMoeMoEDispatchConfig,
    MoERuntimeConfig,
    MXFP8MoEComputeConfig,
    NVFP4MoEComputeConfig,
    TorchMoEDispatchConfig,
)
from prime_rl.trainer.distributed.expert_parallel import ExpertWeightParallel
from prime_rl.trainer.distributed.per_rank.compute import GatheredCompute
from prime_rl.trainer.distributed.per_rank.copy_engine_transport import copy_engine_transport
from prime_rl.trainer.distributed.per_rank.dispatcher import FusedLocalTokenDispatcher, FusedPerRankTokenDispatcher
from prime_rl.trainer.distributed.per_rank.gathered import GatheredBf16Compute
from prime_rl.trainer.distributed.per_rank.gathered_dispatcher import GatheredTokenDispatcher
from prime_rl.trainer.distributed.per_rank.gathered_fp8 import GatheredFp8Compute
from prime_rl.trainer.distributed.per_rank.llep import LLEPBf16Compute, LLEPState, LLEPTokenDispatcher
from prime_rl.trainer.distributed.per_rank.transport import local_transport, nccl_transport
from prime_rl.trainer.distributed.token_dispatcher import (
    FusedTokenDispatcher,
    LocalTokenDispatcher,
    MXFP8TorchTokenDispatcher,
    TorchTokenDispatcher,
)
from prime_rl.trainer.models.kernels.fp8_utils import ue8m0_for_device
from prime_rl.trainer.models.layers.expert_compute import (
    BF16ExpertCompute,
    DeepGemmFP8ExpertCompute,
    ExpertCompute,
    FusedDispatchExpertCompute,
    MXFP8ExpertCompute,
)
from prime_rl.trainer.models.layers.mega_moe import (
    MegaMoEExpertCompute,
    default_nccl_max_ctas,
    num_concurrent_nccl_kernels,
    reserve_sms_for_comm,
)
from prime_rl.trainer.models.layers.moe import MoE
from prime_rl.trainer.models.layers.quantized_weights import all_gather_expert_weights
from prime_rl.trainer.parallel_dims import ParallelDims
from prime_rl.trainer.vlm import get_language_model
from prime_rl.utils.logger import get_logger


def setup_moe_comm_env(config: TrainerModelConfig) -> None:
    """Environment the MoE dispatch needs before torch distributed creates NCCL communicators."""
    dispatch = config.moe.dispatch
    if isinstance(dispatch, MegaMoeMoEDispatchConfig):
        assert isinstance(dispatch.num_reserved_sms, int)
        default_nccl_max_ctas(dispatch.num_reserved_sms, num_concurrent_nccl_kernels(config.dp_replicate))


def _resolve_expert_compute(config: TrainerModelConfig) -> ExpertCompute | GatheredCompute:
    compute = config.moe.compute
    if isinstance(compute, BF16MoEComputeConfig):
        if compute.backend == "sonicmoe":
            from prime_rl.trainer.models.layers.sonic_moe import SonicMoEExpertCompute

            return SonicMoEExpertCompute()
        if compute.backend == "gathered":
            capability = torch.cuda.get_device_capability()
            if capability[0] not in (9, 10):
                raise RuntimeError(
                    f'model.moe.compute.backend = "gathered" runs SM90 and SM100 GEMM configs, but this device is '
                    f"SM{capability[0]}{capability[1]}."
                )
            return GatheredBf16Compute()
        return BF16ExpertCompute()
    if isinstance(compute, DeepGemmFP8MoEComputeConfig):
        if importlib.util.find_spec("vllm.third_party.deep_gemm") is None:
            raise RuntimeError("DeepGEMM FP8 expert compute requires the DeepGEMM bundled with vLLM.")
        capability = torch.cuda.get_device_capability()
        if capability[0] not in (9, 10):
            raise RuntimeError(
                f"DeepGEMM FP8 expert compute requires SM90 or SM100, but this device is SM{capability[0]}{capability[1]}."
            )
        if compute.backend == "gathered":
            if ue8m0_for_device():
                raise ValueError(
                    'model.moe.compute.backend = "gathered" with deepgemm_fp8 interleaves the gate_up rows of its FP8 '
                    "all-gather, which needs fp32 block scales (SM90), but this device is "
                    f'SM{capability[0]}{capability[1]}; set backend = "grouped" for the grouped FP8 experts.'
                )
            return GatheredFp8Compute(fp8_dispatch=compute.fp8_dispatch)
        return DeepGemmFP8ExpertCompute()
    if isinstance(compute, MXFP8MoEComputeConfig):
        import prime_kernels

        kernel = prime_kernels.load("mxfp8_moe")
        return MXFP8ExpertCompute(
            kernel=kernel,
            high_precision_wgrad=compute.recipe == "mxfp8_rceil_wgrad_with_hp",
        )
    if isinstance(compute, NVFP4MoEComputeConfig):
        import prime_kernels

        from prime_rl.trainer.models.layers.nvfp4_experts import NVFP4ExpertCompute

        return NVFP4ExpertCompute(
            prime_kernels.load("mxfp8_moe"), four_over_six=compute.four_over_six, flashinfer_env=compute.flashinfer_env
        )
    raise TypeError(f"Unsupported MoE compute config: {type(compute).__name__}")


def _resolve_mega_moe_compute(
    moe: MoE, dispatch: MegaMoeMoEDispatchConfig, group: ProcessGroup, dp_replicate: int
) -> FusedDispatchExpertCompute:
    if dispatch.max_tokens_per_rank is None:
        raise ValueError(
            "Mega MoE dispatch needs `model.moe.dispatch.max_tokens_per_rank`; the trainer configs derive it from "
            "the micro batch and model.cp, set it explicitly when configuring the model on its own."
        )
    assert isinstance(dispatch.num_reserved_sms, int)
    kwargs = dict(
        num_experts=moe.experts.num_experts,
        top_k=moe.router.top_k,
        hidden=moe.experts.down_proj.shape[1],
        intermediate_hidden=moe.experts.hidden_dim,
        group=group,
        max_tokens_per_rank=dispatch.max_tokens_per_rank,
        num_sms=reserve_sms_for_comm(dispatch.num_reserved_sms, num_concurrent_nccl_kernels(dp_replicate)),
    )
    if dispatch.llep is not None:
        from prime_rl.trainer.models.layers.llep_mega_moe import LLEPMegaMoEExpertCompute

        return LLEPMegaMoEExpertCompute(
            **kwargs, options=dispatch.llep, precision=dispatch.precision, four_over_six=dispatch.four_over_six
        )
    return MegaMoEExpertCompute(**kwargs, precision=dispatch.precision, four_over_six=dispatch.four_over_six)


def _llep_compute(moe: MoE, dispatch: TorchMoEDispatchConfig, ep_mesh) -> LLEPBf16Compute:
    """The BF16 gathered compute over LLEP's virtual experts, with one planner state and one set of foreign expert
    slots for every MoE layer of the expert-parallel group."""
    if ep_mesh is None or ep_mesh.size() > torch.cuda.device_count():
        raise ValueError(
            f"model.moe.dispatch.llep needs expert parallelism inside one node (model.ep > 1, at most "
            f"{torch.cuda.device_count()} GPUs per node)."
        )
    assert dispatch.llep is not None
    num_experts, dim, hidden_dim = moe.experts.down_proj.shape
    return LLEPBf16Compute(LLEPState(ep_mesh.get_group(), num_experts, dim, hidden_dim, dispatch.llep))


def configure_moe_runtime(model: nn.Module, config: TrainerModelConfig, parallel_dims: ParallelDims) -> None:
    moe_layers = [module for module in model.modules() if isinstance(module, MoE)]
    if not moe_layers:
        if config.moe != MoERuntimeConfig():
            raise ValueError("A non-default model.moe runtime was configured, but the model has no custom MoE layers.")
        return

    selected_moes = set(moe_layers)
    if config.moe.compute.apply_to != "all":
        language_model = get_language_model(model)
        selected_layers = config.moe.compute.resolve_layers(len(language_model.layers))
        selected_moes = {
            module
            for index, layer in enumerate(language_model.layers.children())
            if index in selected_layers
            for module in layer.modules()
            if isinstance(module, MoE)
        }
        get_logger().debug(f"Selected model layers for MoE compute: {sorted(selected_layers)}")
    bf16_compute = BF16ExpertCompute()
    dispatch = config.moe.dispatch
    is_mega_moe = isinstance(dispatch, MegaMoeMoEDispatchConfig)
    ep_mesh = parallel_dims.get_mesh("ep") if parallel_dims.ep_enabled else None
    selected_compute: ExpertCompute | FusedDispatchExpertCompute | GatheredCompute
    mega_moe_compute: FusedDispatchExpertCompute | None = None
    if is_mega_moe:
        if ep_mesh is None:
            raise ValueError(
                "Mega MoE dispatch requires an expert-parallel group (model.ep > 1); it has no single-rank mode."
            )
        # Mega MoE fuses the expert compute into dispatch, so `model.moe.compute` does not apply to it.
        selected_moes = set(moe_layers)
        mega_moe_compute = _resolve_mega_moe_compute(moe_layers[0], dispatch, ep_mesh.get_group(), config.dp_replicate)
        selected_compute = mega_moe_compute
    else:
        selected_compute = _resolve_expert_compute(config) if selected_moes else bf16_compute
        if isinstance(dispatch, TorchMoEDispatchConfig) and dispatch.llep is not None:
            selected_compute = _llep_compute(moe_layers[0], dispatch, ep_mesh)

    for moe in moe_layers:
        if ep_mesh is not None and moe.experts.num_experts % parallel_dims.ep:
            raise ValueError(
                f"MoE expert count {moe.experts.num_experts} must be divisible by model.ep={parallel_dims.ep}."
            )
        if is_mega_moe and moe.score_before_experts:
            raise ValueError(
                "Mega MoE dispatch requires `score_before_experts=False` on the MoE layer "
                "(router weights are applied at combine time, after both expert GEMMs)."
            )
        if mega_moe_compute is not None:
            mega_moe_compute.validate_top_k(moe.router.top_k)
        compute = selected_compute if moe in selected_moes else bf16_compute
        moe.experts.set_compute(compute)
        if isinstance(compute, GatheredCompute):
            if moe.score_before_experts:
                raise ValueError(
                    "The gathered expert compute applies the routing weights after the experts: it needs "
                    "score_before_experts=False."
                )
            group = None if ep_mesh is None else ep_mesh.get_group()
            if group is None:
                transport = local_transport()
            elif isinstance(dispatch, TorchMoEDispatchConfig) and dispatch.copy_engine:
                if parallel_dims.ep > torch.cuda.device_count():
                    raise ValueError(
                        f"model.moe.dispatch.copy_engine needs the expert-parallel group inside one node (model.ep = "
                        f"{parallel_dims.ep}, {torch.cuda.device_count()} GPUs per node)."
                    )
                # Inductor's peak-memory reordering moves the shared expert's backward ahead of the start of the
                # combine gradient's transfer, which then runs beside nothing.
                torch._inductor.config.reorder_for_peak_memory = False
                transport = copy_engine_transport(group)
            else:
                transport = nccl_transport(group)
            if isinstance(compute, LLEPBf16Compute):
                token_dispatcher = LLEPTokenDispatcher(
                    num_experts=moe.experts.num_experts,
                    top_k=moe.router.top_k,
                    group=group,
                    transport=transport,
                    compute=compute,
                )
            else:
                token_dispatcher = GatheredTokenDispatcher(
                    num_experts=moe.experts.num_experts,
                    top_k=moe.router.top_k,
                    group=group,
                    transport=transport,
                    compute=compute,
                )
        elif ep_mesh is None:
            per_rank = isinstance(dispatch, TorchMoEDispatchConfig) and dispatch.token_copies == "per_rank"
            token_dispatcher = (FusedLocalTokenDispatcher if per_rank else LocalTokenDispatcher)(
                num_experts=moe.experts.num_experts,
                top_k=moe.router.top_k,
                token_group_alignment=compute.token_group_alignment,
            )
        elif isinstance(dispatch, TorchMoEDispatchConfig):
            if dispatch.transport == "mxfp8" and isinstance(compute, MXFP8ExpertCompute):
                token_dispatcher = MXFP8TorchTokenDispatcher(
                    num_experts=moe.experts.num_experts,
                    top_k=moe.router.top_k,
                    token_group_alignment=compute.token_group_alignment,
                    group=ep_mesh.get_group(),
                )
            else:
                per_rank = dispatch.token_copies == "per_rank"
                token_dispatcher = (FusedPerRankTokenDispatcher if per_rank else TorchTokenDispatcher)(
                    num_experts=moe.experts.num_experts,
                    top_k=moe.router.top_k,
                    token_group_alignment=compute.token_group_alignment,
                    group=ep_mesh.get_group(),
                )
        elif isinstance(dispatch, DeepEPMoEDispatchConfig):
            from prime_rl.trainer.distributed.deepep import DeepEPTokenDispatcher

            token_dispatcher = DeepEPTokenDispatcher(
                num_experts=moe.experts.num_experts,
                token_group_alignment=compute.token_group_alignment,
                group=ep_mesh.get_group(),
                num_sms=dispatch.num_sms,
                hidden_size=moe.experts.down_proj.shape[1],
            )
        elif isinstance(dispatch, MegaMoeMoEDispatchConfig):
            token_dispatcher = FusedTokenDispatcher()
        else:
            raise TypeError(f"Unsupported MoE dispatch config: {type(dispatch).__name__}")
        moe.set_token_dispatcher(token_dispatcher)

        if ep_mesh is not None:
            parallelize_module(moe.experts, device_mesh=ep_mesh, parallelize_plan=ExpertWeightParallel())
        # Each quantized expert compute names the master its weights are all-gathered as
        master_cls = getattr(compute, "quantized_master_cls", None)
        flags = dispatch if is_mega_moe else config.moe.compute
        if master_cls is not None and getattr(flags, "quantized_all_gather", False):
            all_gather_expert_weights(moe.experts, master_cls, parallel_dims.expert_fsdp_shards())

    get_logger().info(
        f"Configured {len(selected_moes)}/{len(moe_layers)} MoE layers with compute={type(selected_compute).__name__}, "
        f"apply_to={config.moe.compute.apply_to}, fallback=bf16, dispatch={config.moe.dispatch.type}, ep={parallel_dims.ep}"
    )
