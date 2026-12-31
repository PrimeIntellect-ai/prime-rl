import prime_rl._compat  # noqa: F401

from collections.abc import Callable
from contextlib import nullcontext
from functools import partial
import time
import asyncio
from datetime import timedelta
from typing import NamedTuple

# Import environment before any other imports
# ruff: noqa: I001

from prime_rl.transports.weights.base import latest_finished_broadcast, prune_broadcasts_beyond
from prime_rl.transports.weights.sender import setup_weight_sender
from prime_rl.utils.act_offloading import maybe_activation_offloading
import numpy as np
import torch
import torch.distributed as dist
from torch.distributed.fsdp import MixedPrecisionPolicy
from torch.profiler import profile, ProfilerActivity, record_function
from prime_rl.trainer.ckpt import (
    Progress,
    prepare_init_checkpoint,
    prepare_resumed_model_files,
    setup_ckpt_manager,
    setup_model_files,
)
from prime_rl.trainer.optim import setup_optimizer
from prime_rl.trainer.scheduler import setup_scheduler
from prime_rl.configs.components.trainer import TrainerConfig
from prime_rl.configs.components.trainer.model import rl_micro_batch_multiple
from prime_rl.trainer.rl.data import (
    DataLoader,
    FakeDataLoader,
    TensorMicroBatch,
    drop_micro_batches,
    prepare_micro_batch,
    raise_score_centering_data_errors,
    score_centering_data_errors,
    validate_score_centering_data,
)
from prime_rl.utils.cp import (
    gather_for_cp,
    gather_ragged_for_cp,
    gather_for_cp_wo_grad,
    setup_context_parallel,
    setup_cp_params,
    shard_for_cp,
    validate_cp_seq_lens,
)
from prime_rl.utils.logger import format_time, setup_logger
from prime_rl.trainer.rl.loss import (
    compute_entropy,
    compute_loss,
    _mismatch_kl_from_log_ratio,
    selective_log_softmax,
    selective_log_softmax_with_support,
    setup_rl_loss_fn,
    shift_tensor_left,
    shift_tensor_right,
)
from prime_rl.trainer.models.layers.lm_head import TokenSupport, support_replay_mask
from prime_rl.trainer.rl.annotations import AnnotationWriter
from prime_rl.trainer.rl.warmup import warmup
from prime_rl.trainer.draft.runtime import DraftTraining
from prime_rl.trainer.model import (
    DTYPE_MAP,
    forward,
    get_full_offload_dtype_policy,
    get_expert_load_stats,
    get_global_moe_stats,
    is_tt_moe_model,
    setup_model,
    check_ckpt_dir,
    setup_tokenizer,
    take_moe_routing_stats,
)
from prime_rl.trainer.moe_runtime import setup_moe_comm_env
from prime_rl.trainer.parallel_dims import get_parallel_dims, resolve_ep
from prime_rl.trainer.vlm import materialize_images, setup_processor
from prime_rl.trainer.perf import get_perf_counter
from prime_rl.trainer.utils import (
    GarbageCollection,
    MemoryProfiler,
    STALENESS_BIN_EDGES,
    STALENESS_BINS,
    TensorStats,
    begin_backward,
    broadcast_step_action,
    clip_grad_norm_,
    filter_rl_trainer_tensor_stats_for_wandb,
    finish_backward,
    get_ckpt_disk_metrics,
    get_peak_memory_across_ranks,
    prepare_gradient_offload,
    scale_gradients_,
    setup_cpu_offload,
    setup_torch_distributed,
)
from prime_rl.trainer.world import get_world
from prime_rl.trainer.lora import get_lora_state, setup_checkpoint_adapter
from prime_rl.utils.heartbeat import Heartbeat
from prime_rl import monitors
from prime_rl.utils.config import cli
from prime_rl.control.controller import Controller
from prime_rl.control.server import ControlServer
from prime_rl.utils.process import set_proc_title
from prime_rl.utils.worker_pool import WorkerPool
from prime_rl.configs.blocks.ckpt import ckpt_output_dir
from prime_rl.utils.pathing import (
    get_ckpt_dir,
    resolve_latest_ckpt_step,
    resolve_latest_trainer_ckpt_step,
    write_resolved_config,
)
from prime_rl.utils.utils import clean_exit


def sparse_head_backward(micro_batch: TensorMicroBatch, cp_rank: int = 0, cp_size: int = 1) -> bool:
    """Whether the LM head may skip its dense softmax backward: only rl tokens carry gradient (no ce / ref_kl
    stream), and each is replayed against a support holding its label. Under CP a rank's LM head only sees the
    labels of its own shard, so it checks only those tokens."""
    if (
        micro_batch["support_offsets"] is None
        or micro_batch["ce_weights"] is not None
        or micro_batch["ref_kl_weights"] is not None
    ):
        return False
    support = TokenSupport(
        ids=micro_batch["support_ids"], offsets=micro_batch["support_offsets"], replayed=micro_batch["support_replayed"]
    )
    rl_tokens = micro_batch["loss_mask"][0]
    if micro_batch["rl_weights"] is not None:
        rl_tokens = rl_tokens & (micro_batch["rl_weights"][0] != 0)
    tokens = micro_batch["input_ids"][0]
    # The labels of shard r are the tokens one past its positions.
    shard_len = tokens.numel() // cp_size
    start, end = cp_rank * shard_len + 1, min((cp_rank + 1) * shard_len + 1, tokens.numel())
    support = support.rows(start, end)
    replay = support_replay_mask(support, tokens[start:end], support.row_index())
    return bool(replay[rl_tokens[start:end]].all())


class ForwardBackwardResult(NamedTuple):
    tensor_stats: TensorStats
    routing_stats: list[torch.Tensor]
    num_tokens: int
    flops: float
    grad_scale: float


@clean_exit
def train(config: TrainerConfig):
    # Setup world and logger
    world = get_world()
    if world.is_master:
        write_resolved_config(config.output_dir, config, "trainer")
    logger = setup_logger(
        config.log.level,
        json_logging=config.log.json_logging,
    )
    logger.info(f"Starting RL trainer in {world} (output_dir={config.output_dir})")

    # Setup the monitors
    asyncio.run(
        monitors.setup(
            producer="trainer",
            wandb=config.monitors.wandb,
            prime=config.monitors.prime,
            file=config.monitors.file,
            output_dir=config.output_dir,
            run_config=config,
        )
    )

    # Setup heartbeat (only on rank 0)
    heart = None
    if config.heartbeat is not None and world.is_master:
        logger.info("Initializing heartbeat")
        heart = Heartbeat(config.heartbeat)

    # Check for checkpoint to resume from
    ckpt_dir = get_ckpt_dir(ckpt_output_dir(config.output_dir, config.ckpt))
    checkpoint_step = None
    require_orchestrator = not config.rollout_transport.retain and not config.data.fake
    if config.resume is not None:
        if config.resume.dir is not None:
            checkpoint_step = config.resume.dir_step
        else:
            checkpoint_step = config.resume.step
            if checkpoint_step is None and config.rollout_transport.retain:
                # A trainer restarted on its own: the orchestrator may be steps ahead.
                checkpoint_step = resolve_latest_trainer_ckpt_step(ckpt_dir)
            elif checkpoint_step is None:
                # Fake data runs without an orchestrator, so there is no second half to wait for.
                orchestrator_ckpt_dir = None if config.data.fake else ckpt_dir
                checkpoint_step = resolve_latest_ckpt_step(ckpt_dir, orchestrator_ckpt_dir)

    # Set precision
    setup_moe_comm_env(config.model)
    setup_torch_distributed(
        timeout=timedelta(seconds=config.dist_timeout_seconds),
        enable_gloo=config.model.offload == "full",
    )
    setup_cpu_offload(config.model)
    # Retain the configured model identifier before resume/init redirects config.model.name to local model files.
    source_model_name = config.model.name
    checkpoint_step, _, remote_steps = prepare_resumed_model_files(
        config.model,
        config.tokenizer,
        ckpt_dir,
        config.resume,
        config.ckpt,
        checkpoint_step,
        require_orchestrator=require_orchestrator,
    )
    init_ckpt = prepare_init_checkpoint(config.model, config.tokenizer, resuming=checkpoint_step is not None)
    # Configurable to support ROCm/AMD GPUs where reduced precision
    # matmul corrupts softmax over large vocabularies. Override via config
    # (e.g. matmul_precision = "highest") on ROCm.
    torch.set_float32_matmul_precision(config.matmul_precision)

    # Resolve ep="auto" to a concrete integer before creating parallel dims
    resolve_ep(config.model)

    # Initialize parallel dimensions
    parallel_dims = get_parallel_dims(config.model)

    logger.info(f"Initializing checkpoint manager ({config.ckpt})")
    check_ckpt_dir(config.model)
    tokenizer = setup_tokenizer(config.tokenizer, config.model.name)
    processor = setup_processor(config.model)
    if config.model.vlm is not None and processor is None:
        raise ValueError("Multimodal training requires a model image processor")
    model_files = setup_model_files(config.model, tokenizer, processor)
    adapter = setup_checkpoint_adapter(config.model.lora, config.ckpt, source_model_name)
    ckpt_manager = setup_ckpt_manager(
        config.output_dir, config.ckpt, model_files, resume=config.resume, remote_steps=remote_steps, adapter=adapter
    )
    ckpt_manager.finish_on_sigterm()

    # Start the control API before prefetch so /v1/checkpoints reports remote download progress on resume.
    controller = Controller(
        requires_step=False, progress=ckpt_manager.live_progress, released_uploads=ckpt_manager.released_uploads
    )
    control_server = ControlServer(
        controller,
        config.control if world.is_master else None,
        ckpt_manager.ckpt_dir,
        remote=ckpt_manager.remote,
        remote_dir=config.ckpt.remote.dir if config.ckpt and config.ckpt.remote else None,
    )
    control_server.start()

    # Register a remote-only checkpoint for streaming directly from object storage during load.
    external_local_path = (
        config.resume.local_dir / "trainer"
        if config.resume is not None and config.resume.local_dir is not None
        else None
    )
    if config.resume is not None and (resume_url := config.resume.remote_url) is not None:
        ckpt_manager.prefetch_remote_dir(resume_url)
    elif config.resume is not None and config.resume.dir is None and checkpoint_step is not None:
        ckpt_manager.prefetch(checkpoint_step)

    # Initialize the model
    controller.progress.report("loading_model")
    logger.info(f"Initializing model ({config.model})")
    t0 = time.perf_counter()
    from_checkpoint = init_ckpt is not None
    # A LoRA run on an HF model loads its base before a resume too, so it can resume from adapter-only checkpoints
    base_from_model_name = adapter is not None and adapter.base_from_model_name
    loading_from_ckpt_later = (checkpoint_step is not None and not base_from_model_name) or from_checkpoint
    model = setup_model(config.model, parallel_dims, loading_from_ckpt_later)
    logger.debug(f"Initialized model in {format_time(time.perf_counter() - t0)}")

    materialize = None
    if config.model.vlm is not None:
        if not getattr(model, "supports_packed_multimodal_training", False):
            raise ValueError("Packed multimodal training requires model support")
        materialize = partial(materialize_images, process_images=partial(model.process_images, processor=processor))
    # A custom loss may put gradient on any token, so only the built-in losses take the sparse head backward
    sparse_backward_allowed = config.loss.type != "custom"

    prep_cp_rank = parallel_dims.world_mesh["cp"].get_local_rank() if parallel_dims.cp_enabled else 0

    def prepare(micro_batch: TensorMicroBatch) -> TensorMicroBatch:
        micro_batch = prepare_micro_batch(micro_batch, materialize)
        micro_batch["sparse_head_backward"] = sparse_backward_allowed and sparse_head_backward(
            micro_batch, prep_cp_rank, parallel_dims.cp
        )
        # Pinned here, on the worker thread, so the training loop copies the support to the GPU without blocking.
        for key in ("support_ids", "support_logprobs", "support_replayed"):
            if micro_batch[key] is not None:
                micro_batch[key] = micro_batch[key].pin_memory()
        return micro_batch

    micro_batch_workers = WorkerPool(config.data.num_workers)

    # Set up the loss function for the RL loss type (ce / ref_kl are fixed)
    logger.info(f"Initializing loss function ({config.loss})")
    rl_loss_fn = setup_rl_loss_fn(config.loss)

    # Set up the optimizer
    controller.progress.report("initializing_optimizer")
    logger.info(f"Initializing optimizer ({config.optim})")
    t0 = time.perf_counter()
    optimizer, gradient_manager = setup_optimizer(
        config.optim,
        list(model.named_parameters()),
        parallel_dims,
        offload=config.model.offload,
        model=model,
        full_offload_dtype_policy=(get_full_offload_dtype_policy(model) if config.model.offload == "full" else None),
    )
    logger.debug(f"Initialized optimizer in {format_time(time.perf_counter() - t0)}")

    logger.info(f"Initializing scheduler ({config.scheduler})")
    scheduler = setup_scheduler(optimizer, config.scheduler, config.max_steps, config.optim.lr, checkpoint_step)

    if parallel_dims.cp_enabled:
        setup_context_parallel(model, config.model, parallel_dims)

    draft = None
    if config.draft is not None:
        logger.info(f"Initializing draft ({config.draft})")
        draft = DraftTraining(
            config.draft,
            model,
            config.optim,
            mesh=parallel_dims.get_mesh("hsdp"),
            loss_group=parallel_dims.get_mesh("dp_cp").get_group(),
            mp_policy=MixedPrecisionPolicy(
                param_dtype=torch.bfloat16, reduce_dtype=DTYPE_MAP[config.model.reduce_dtype]
            ),
            device=torch.device("cuda", torch.cuda.current_device()),
            make_scheduler=partial(
                setup_scheduler,
                scheduler_config=config.scheduler,
                max_steps=config.max_steps,
                lr=config.optim.lr,
                checkpoint_step=checkpoint_step,
            ),
        )
        ckpt_manager.extra_state["draft"] = draft.checkpoint_state(optimizer_state=not ckpt_manager.skip_optimizer)

    is_moe_model = is_tt_moe_model(model)
    staleness_bin_edges = torch.tensor(STALENESS_BIN_EDGES, dtype=torch.int16, device="cuda")
    ep_group = parallel_dims.get_mesh("ep").get_group() if parallel_dims.ep_enabled else None

    # Fresh adapter init after FSDP materialization (the pretrained checkpoint
    # carries no adapter weights); a checkpoint resume below overwrites it.
    if config.model.lora is not None:
        get_lora_state().reset_adapter_parameters()

    # Optionally, resume training from a checkpoint
    progress = Progress()
    if checkpoint_step is not None:
        controller.progress.report("restoring_checkpoint", step=checkpoint_step)
        ckpt_manager.load(
            checkpoint_step,
            model,
            [optimizer],
            progress,
            path=external_local_path,
        )
        # The checkpoint finished step ``checkpoint_step``; resume training at the next step.
        progress.step += 1
        logger.info(
            f"Resuming from step {checkpoint_step} "
            f"(total_tokens={progress.total_tokens}, total_samples={progress.total_samples})"
        )
    elif config.model.lora is not None and config.model.lora.init_from is not None:
        ckpt_manager.init_adapter(config.model.lora.init_from, model, [optimizer])
    elif from_checkpoint:
        ckpt_manager.load_weights(init_ckpt, model, [optimizer])
    else:
        logger.info("Starting from scratch")

    # Set up weight broadcast after the checkpoint load. Skip with fake data (no inference).
    if config.data.fake:
        weight_sender = None
        logger.info("Skipping weight broadcast setup (fake data mode)")
    else:
        logger.info(f"Initializing weight broadcast ({config.weight_broadcast})")
        t0 = time.perf_counter()
        weight_sender = setup_weight_sender(
            config.output_dir,
            config.weight_broadcast,
            config.model.lora,
            model_name=source_model_name,
        )
        logger.debug(f"Initialized weight broadcast in {format_time(time.perf_counter() - t0)}")

    # Set up the data loader (Optionally, use a fake data loader for debugging)
    logger.info(f"Initializing data loader ({config.data})")
    t0 = time.perf_counter()
    if config.data.fake:
        vocab_size = getattr(model.config, "vocab_size", None) or model.config.text_config.vocab_size
        score_centering_topk = (
            config.loss.score_centering_topk if config.loss.type == "icepop" and config.loss.score_centering else None
        )
        dataloader = FakeDataLoader(
            config.data.fake,
            config.model.seq_len,
            parallel_dims.get_mesh("dp").size(),
            score_centering_topk=score_centering_topk,
            vocab_size=vocab_size,
        )
    else:
        dataloader = DataLoader(
            config.output_dir,
            progress.step,
            parallel_dims.get_mesh("dp").size(),
            config.rollout_transport,
            seq_len=config.model.seq_len,
            # Rows hold at most `seq_len` tokens, so padding to a multiple of it pads every row to exactly `seq_len`
            pad_to_multiple_of=config.model.seq_len
            if config.data.pad_to_seq_len
            else rl_micro_batch_multiple(config.model),
            bin_cost=get_perf_counter(model).flop_counter,
        )
    logger.debug(f"Initialized data loader in {format_time(time.perf_counter() - t0)}")

    # Only the file monitor stores annotations, so without it there is nothing to write.
    annotation_writer = (
        AnnotationWriter(parallel_dims, world, config.monitors.file.float_decimals)
        if config.annotations and config.monitors.file
        else None
    )

    gc_handler = GarbageCollection(config.gc.interval) if config.gc else None

    logger.info(f"Starting training loop (max_steps={config.max_steps or 'infinite'})")
    maybe_record_function = nullcontext
    if config.trace_path:
        logger.info(f"Tracing to {config.trace_path}")
        prof = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True).__enter__()
        maybe_record_function = record_function
    start_step = progress.step
    # One rank per data rank releases its micro batches' arrays.
    is_data_master = world.rank % (world.world_size // parallel_dims.get_mesh("dp").size()) == 0
    # A trainer restarted on its own trains the retained steps again, and inference already
    # serves the policies they produced: publish only what it has not finished publishing.
    published = -1
    if config.rollout_transport.retain and weight_sender is not None:
        published = latest_finished_broadcast(config.output_dir)
        logger.info(f"Policies up to v{published} are published; not broadcasting them again")
    max_peak_memory = 0.0
    dp_cp_group = parallel_dims.get_mesh("dp_cp").get_group()

    def forward_backward(
        micro_batches: list[TensorMicroBatch],
        prepare: Callable[[TensorMicroBatch], TensorMicroBatch] = prepare,
        overlap_optimizer: bool = True,
        annotate: bool = True,
    ) -> ForwardBackwardResult:
        """Run forward and backward on one step's micro batches. Returns their stats and the factor that scales
        the accumulated gradients to the per-token mean over the global batch."""
        perf_counter = get_perf_counter(model)
        # Each loss component c (rl, ce, ref_kl) is normalized by its global count N_c. A per-rank
        # count would upweight ranks with fewer tokens after FSDP averaging. rl counts the sum of
        # its weights (tokens for 0/1 weights, groups under prompt-mean aggregation). ce and
        # ref_kl count member tokens, so a fractional ce weight scales the loss. One batched
        # collective keeps every rank issuing the same op. To keep activation gradients
        # independent of batch size, we defer the division until after backward, once per step:
        #   max_scale = max_c N_c
        #   backward on sum_c L_c * max_scale / N_c, with L_c the component's loss sum
        #   grads *= grad_scale = fsdp_gradient_divide_factor / max_scale (also undoes FSDP's divide)
        local_rl_scale = 0.0
        local_ce_scale = 0
        local_ref_kl_scale = 0
        for micro_batch in micro_batches:
            mask = micro_batch["loss_mask"]
            rl_w = micro_batch["rl_weights"]
            local_rl_scale += float(rl_w[mask].sum(dtype=torch.float64)) if rl_w is not None else int(mask.sum())
            if micro_batch["ce_weights"] is not None:
                local_ce_scale += int((micro_batch["ce_weights"] != 0).sum())
            if micro_batch["ref_kl_weights"] is not None:
                local_ref_kl_scale += int((micro_batch["ref_kl_weights"] != 0).sum())
        global_scales = torch.tensor(
            [local_rl_scale, local_ce_scale, local_ref_kl_scale], dtype=torch.float64, device="cuda"
        )
        dist.all_reduce(global_scales, op=dist.ReduceOp.SUM, group=dp_cp_group)
        rl_scale, ce_scale, ref_kl_scale = (scale if scale > 0 else 1 for scale in global_scales.tolist())
        max_scale = max(rl_scale, ce_scale, ref_kl_scale)
        grad_scale = parallel_dims.fsdp_gradient_divide_factor / max_scale
        # Backward divides each component by its count relative to the largest count.
        rl_scale, ce_scale, ref_kl_scale = (scale / max_scale for scale in (rl_scale, ce_scale, ref_kl_scale))
        prepare_gradient_offload(gradient_manager, grad_scale, overlap_optimizer=overlap_optimizer)
        draft_step = draft.begin_step(micro_batches, progress.step) if draft is not None else None

        logger.debug(f"Starting forward and backward pass (batch_size={len(micro_batches)})")
        tensor_stats = TensorStats()  # Accumulates metrics across micro-batches and ranks for logging
        cp_enabled = parallel_dims.cp_enabled
        cp_rank = parallel_dims.world_mesh["cp"].get_local_rank() if cp_enabled else 0
        cp_group = parallel_dims.world_mesh["cp"].get_group() if cp_enabled else None
        cp_size = parallel_dims.cp

        routing_stats = []
        micro_batches_without_routing = 0
        step_local_num_tokens = 0
        step_local_flops = 0
        score_centering = config.loss.type == "icepop" and config.loss.score_centering
        score_centering_errors = []
        for micro_step, micro_batch in enumerate(micro_batch_workers(prepare, micro_batches)):
            step_local_num_tokens += micro_batch["input_ids"].shape[1]
            step_local_flops += perf_counter.flop_counter(micro_batch["seq_lens"].tolist())
            input_ids = micro_batch["input_ids"].to("cuda")
            position_ids = micro_batch["position_ids"].to("cuda")
            advantages = micro_batch["advantages"].to("cuda")
            loss_mask = micro_batch["loss_mask"].to("cuda")
            # Each token's env: the sequences' env names spread over their lengths
            env_names = sorted(set(micro_batch["env_names"]))
            env_ids = torch.from_numpy(
                np.repeat(
                    np.array([env_names.index(name) for name in micro_batch["env_names"]], dtype=np.int64),
                    micro_batch["sequence_lengths"],
                )
            ).to("cuda")
            inference_logprobs = micro_batch["inference_logprobs"].to("cuda")
            ref_logprobs = micro_batch["ref_logprobs"].to("cuda") if micro_batch["ref_logprobs"] is not None else None
            rl_weights = micro_batch["rl_weights"].to("cuda") if micro_batch["rl_weights"] is not None else None
            ce_weights = micro_batch["ce_weights"].to("cuda") if micro_batch["ce_weights"] is not None else None
            ref_kl_weights = (
                micro_batch["ref_kl_weights"].to("cuda") if micro_batch["ref_kl_weights"] is not None else None
            )
            # Stays on the host in its wire dtype (uint8/uint16) until after the CP shard below
            routed_experts = micro_batch["routed_experts"]

            if routed_experts is None and config.enable_router_replay:
                # Samples without routing (rollouts generated before replay was on, e.g. restored from a
                # checkpoint of a run without it) route with the trainer's own gate, as without replay.
                micro_batches_without_routing += 1

            if routed_experts is not None and not config.enable_router_replay:
                # we could've gotten routed experts from the inference server, but we didn't enable router replay
                routed_experts = None

            support = label_support = None
            if micro_batch["support_offsets"] is not None and (
                score_centering or bool(micro_batch["support_replayed"].any())
            ):
                support = TokenSupport(
                    ids=micro_batch["support_ids"],
                    offsets=micro_batch["support_offsets"],
                    replayed=micro_batch["support_replayed"],
                    logprobs=micro_batch["support_logprobs"],
                    sparse_backward=micro_batch["sparse_head_backward"],
                ).to("cuda", non_blocking=True)
                label_support = support.shift_left()
            if score_centering:
                vocab_size = getattr(model.config, "vocab_size", None) or model.config.text_config.vocab_size
                if support is None or support.logprobs is None:
                    # Raises unless the micro batch has no RL tokens
                    validate_score_centering_data(micro_batch, vocab_size=vocab_size)
                else:
                    rl_mask = loss_mask[0] if rl_weights is None else loss_mask[0] & (rl_weights[0] != 0)
                    # Validated on the GPU and checked once after the last micro batch, so the
                    # host never waits on it
                    score_centering_errors.append(
                        score_centering_data_errors(
                            input_ids[0],
                            rl_mask,
                            support.ids,
                            support.logprobs,
                            support.row_index(),
                            support.replayed,
                            vocab_size=vocab_size,
                        )
                    )

            mm_kwargs = micro_batch.pop("mm_kwargs")
            if mm_kwargs is not None:
                mm_kwargs = {key: value.to("cuda") for key, value in mm_kwargs.items()}
            mm_token_type_ids = (
                micro_batch["mm_token_type_ids"].to("cuda")
                if micro_batch.get("mm_token_type_ids") is not None
                else None
            )

            seq_lens = micro_batch["seq_lens"].to("cuda")

            labels = shift_tensor_left(input_ids)

            seq_lens_are_pre_shard = False

            if cp_enabled:
                validate_cp_seq_lens(micro_batch["seq_lens"], input_ids.shape[-1])
                # The VLM shards image inputs itself, after building their positions.
                defer_vlm_cp_to_model = mm_kwargs is not None
                if not defer_vlm_cp_to_model:
                    input_ids, position_ids = setup_cp_params(input_ids, position_ids, cp_rank, cp_size)
                seq_lens_are_pre_shard = True
                labels = shard_for_cp(labels, cp_rank=cp_rank, cp_world_size=cp_size)
                if routed_experts is not None and not defer_vlm_cp_to_model:
                    routed_experts = shard_for_cp(routed_experts, cp_rank=cp_rank, cp_world_size=cp_size)
                if label_support is not None:
                    # The LM head consumes the support after any deferred VLM sharding, so
                    # it must follow the label shard rather than the input shard.
                    shard_len = label_support.num_rows // cp_size
                    cp_shard_entries = label_support.offsets[::shard_len].diff().tolist()
                    label_support = label_support.rows(cp_rank * shard_len, (cp_rank + 1) * shard_len)

            if routed_experts is not None:
                routed_experts = routed_experts.to("cuda").int()

            temperatures = micro_batch["temperatures"].to("cuda")

            # Shard temperatures for context parallelism if enabled
            if cp_enabled:
                temperatures = shard_for_cp(temperatures, cp_rank=cp_rank, cp_world_size=cp_size)

            if label_support is not None:
                assert label_support.num_rows == labels.numel(), (
                    f"support rows {label_support.num_rows} are not aligned with labels shape {tuple(labels.shape)}"
                )

            if draft is not None:
                draft.capture.arm()
            # Forward pass with per-token temperatures
            with maybe_record_function("forward"), maybe_activation_offloading(config.model.ac_offloading, model):
                out = forward(
                    model,
                    input_ids,
                    position_ids,
                    labels=labels,
                    temperature=temperatures,
                    mm_kwargs=mm_kwargs,
                    mm_token_type_ids=mm_token_type_ids,
                    seq_lens=seq_lens,
                    seq_lens_are_pre_shard=seq_lens_are_pre_shard,
                    routed_experts=routed_experts,
                    support=label_support,
                )

            if out.get("logprobs") is None:
                # VanillaOutputLinear was used - need to compute logprobs externally with per-token temps
                assert out.get("logits") is not None, "Logits must be provided to compute logprobs"
                logits = out["logits"]
                # Per-token temperature scaling: temperatures is [batch, seq], logits is [batch, seq, vocab]
                scaled_logits = logits / temperatures.unsqueeze(-1)
                if label_support is not None:
                    out["logprobs"], out["support_logprobs"] = selective_log_softmax_with_support(
                        scaled_logits, labels, label_support
                    )
                else:
                    out["logprobs"] = selective_log_softmax(scaled_logits, labels)
                out["entropy"] = compute_entropy(scaled_logits)
            # else: FusedOutputLinear was used - logprobs already computed with per-token temperatures

            if cp_enabled:
                out["logprobs"] = gather_for_cp(out["logprobs"], cp_group)
                out["entropy"] = gather_for_cp_wo_grad(out["entropy"], cp_size, cp_group)
                if score_centering and label_support is not None:
                    out["support_logprobs"] = gather_ragged_for_cp(out["support_logprobs"], cp_shard_entries, cp_group)

            vocab_size = getattr(model.config, "vocab_size", None) or model.config.text_config.vocab_size
            # This is not really necessary as the first token should be masked out, but we do it anyway to be sure
            out["logprobs"] = shift_tensor_right(
                out["logprobs"], pad_value=torch.log(torch.tensor(1.0 / vocab_size)).item()
            )
            out["entropy"] = shift_tensor_right(
                out["entropy"], pad_value=torch.log(torch.tensor(float(vocab_size))).item()
            )

            trainer_support = None
            if score_centering and support is not None and support.logprobs is not None:
                first_row = int(support.offsets[1])
                trainer_support = torch.cat([out["support_logprobs"].new_zeros(first_row), out["support_logprobs"]])

            # Compute loss
            sequence_lengths = micro_batch["sequence_lengths"]
            loss, loss_tensors = compute_loss(
                trainer_logprobs=out["logprobs"].squeeze().split(sequence_lengths),
                inference_logprobs=inference_logprobs.squeeze().split(sequence_lengths),
                ref_logprobs=ref_logprobs.squeeze().split(sequence_lengths) if ref_logprobs is not None else None,
                advantages=advantages.squeeze().split(sequence_lengths),
                loss_mask=loss_mask.squeeze().split(sequence_lengths),
                rl_weights=rl_weights.squeeze().split(sequence_lengths) if rl_weights is not None else None,
                ce_weights=ce_weights.squeeze().split(sequence_lengths) if ce_weights is not None else None,
                ref_kl_weights=ref_kl_weights.squeeze().split(sequence_lengths) if ref_kl_weights is not None else None,
                rl_loss_fn=rl_loss_fn,
                rl_scale=rl_scale,
                ce_scale=ce_scale,
                ref_kl_scale=ref_kl_scale,
                support=support,
                trainer_support_logprobs=trainer_support,
            )
            # The drafter's loss shares no graph with the policy's, so the sum leaves the policy's gradients as they are
            backward_loss = loss
            if draft_step is not None:
                backward_loss = loss + draft_step.loss(micro_step, input_ids, position_ids, seq_lens)

            # Backward pass
            if parallel_dims.dp_replicate_enabled and gradient_manager is None:
                # HSDP keeps the reduce-scattered gradients across micro batches and all-reduces them over the
                # replicas once, after the last backward
                model.set_requires_all_reduce(micro_step == len(micro_batches) - 1)
            with maybe_record_function("backward"):
                begin_backward(gradient_manager, final_backward=micro_step == len(micro_batches) - 1)
                backward_loss.backward()
                finish_backward(gradient_manager)

            mm_kwargs = None

            # Every CP rank computes the whole sequence's loss, and the global normalizers count each
            # sequence once per CP rank (gradients still sum correctly), so undo that for the logged value.
            # The backward loss is max_scale times the normalized loss.
            tensor_stats.add("loss", loss / max_scale * cp_size)

            tensor_stats.add("entropy", out["entropy"], loss_mask, env_ids, env_names)

            # Mismatch KL is only meaningful where sampling logprobs exist —
            # keep rl/ref_kl member tokens (policy-sampled), exclude tokens
            # whose action component is ce (frozen-model tokens).
            mismatch_mask = loss_mask
            if rl_weights is not None or ref_kl_weights is not None:
                sampled_mask = (rl_weights != 0) if rl_weights is not None else loss_mask
                if ref_kl_weights is not None:
                    sampled_mask = sampled_mask | (ref_kl_weights != 0)
                mismatch_mask = loss_mask & sampled_mask
            with torch.no_grad():
                mismatch_kl = _mismatch_kl_from_log_ratio(out["logprobs"] - inference_logprobs)
            tensor_stats.add("mismatch_kl", mismatch_kl, mismatch_mask, env_ids, env_names)
            if micro_batch["staleness"] is not None:
                staleness = micro_batch["staleness"].to("cuda")
                tensor_stats.add(
                    "mismatch_kl_by_staleness",
                    mismatch_kl,
                    mismatch_mask & (staleness >= 0),
                    torch.bucketize(staleness, staleness_bin_edges, right=True),
                    STALENESS_BINS,
                    fold_all=False,
                )

            if annotate and annotation_writer is not None:
                annotation_writer.export(micro_batch, out)

            if is_moe_model:
                routing_stats.append(take_moe_routing_stats(model))

            for key, loss_tensor in loss_tensors.items():
                tensor_stats.add(key, loss_tensor)

            # Debug log with *local, micro step* stats, evaluated only when debug logging is on
            logger.opt(lazy=True).debug(
                "Micro Step {} | Loss {:.4f} | Entropy {:.4f} | Mismatch KL {:.4f}",
                lambda: f"{micro_step + 1}/{len(micro_batches)}",
                lambda: loss.item() / max_scale * cp_size,
                lambda: out["entropy"][loss_mask].mean().item(),
                lambda: mismatch_kl[mismatch_mask].mean().item(),
            )

        if annotate and annotation_writer is not None:
            annotation_writer.flush()
        # Invalid sampler evidence fails the step before the optimizer applies its gradients
        raise_score_centering_data_errors(score_centering_errors)
        if micro_batches_without_routing:
            logger.warning(
                f"Router replay: {micro_batches_without_routing}/{len(micro_batches)} micro batches on this rank had no "
                "routed experts and used the trainer's own routing. Expected for rollouts generated before replay was "
                "on; otherwise check `inference.vllm.enable_return_routed_experts`."
            )

        return ForwardBackwardResult(tensor_stats, routing_stats, step_local_num_tokens, step_local_flops, grad_scale)

    # A resume can start past the end: from the final step's checkpoint, or with a lowered ``max_steps``
    past_end = config.max_steps is not None and progress.step > config.max_steps
    while True:
        # Reset peak memory stats
        torch.cuda.reset_peak_memory_stats()
        if gc_handler is not None:
            gc_handler.run(progress.step)
        is_last_step = config.max_steps is not None and progress.step >= config.max_steps
        takes_action = config.control is not None and not past_end
        step_action = broadcast_step_action(controller, progress.step) if takes_action else None
        paused = step_action == "pause"
        is_last_step = is_last_step or paused

        logger.debug(f"Starting training step {progress.step}")
        step_start_time = time.perf_counter()

        # Broadcast the incoming policy (v{progress.step-1}) before waiting for its
        # rollouts so the trainer and inference pool join the same update lifecycle,
        # and so a broken broadcast path fails at startup instead of after the first
        # optimizer step.
        if progress.step == start_step and weight_sender is not None and progress.step - 1 > published:
            startup_version = progress.step - 1
            if world.is_master:
                prune_broadcasts_beyond(config.output_dir, startup_version)
            controller.progress.report("broadcasting_weights", step=progress.step)
            logger.info(f"Broadcasting startup policy weights (v{startup_version}) to inference engines")
            t0 = time.perf_counter()
            weight_sender.broadcast(model, startup_version)
            logger.debug(
                f"Broadcast startup policy weights (v{startup_version}) in {format_time(time.perf_counter() - t0)}"
            )

        # The orchestrator ships no batch past the end; it only waits for the startup broadcast
        if past_end:
            logger.warning(
                f"Nothing left to train: resumed after step {start_step - 1} with max_steps={config.max_steps}"
            )
            break

        # Warm up while the first batch is still being generated
        if progress.step == start_step and config.warmup:
            controller.progress.report("warming_up", step=progress.step)
            with maybe_record_function("warmup"):
                warmup_time = warmup(model, optimizer, config, forward_backward)
            asyncio.run(monitors.log({"time/warmup": warmup_time, "step": progress.step}, step=progress.step))

        # Wait for the batch to be available
        controller.progress.report("waiting_for_batch", step=progress.step)
        logger.debug("Waiting for training batch to arrive")
        wait_for_batch_start_time = time.perf_counter()
        dataloader.wait_for_batch()
        wait_for_batch_time = time.perf_counter() - wait_for_batch_start_time
        logger.debug(f"Waited for batch for {format_time(wait_for_batch_time)}")

        # Load the training batch
        controller.progress.report("training", step=progress.step)
        logger.debug("Loading batch")
        load_data_start_time = time.perf_counter()
        micro_batches = dataloader.get_batch()
        dropped_micro_batches = 0
        if not config.data.fake:
            # Every rank plans the step from the same samples, so all plan the same; ranks that
            # did not would run collectives of different sizes and hang, so they stop here.
            digests = torch.tensor([dataloader.plan_digest, -dataloader.plan_digest], device="cuda")
            dist.all_reduce(digests, op=dist.ReduceOp.MAX)
            if digests.tolist() != [dataloader.plan_digest, -dataloader.plan_digest]:
                raise RuntimeError(f"Trainer ranks planned step {progress.step} differently")
            # Ranks that share a data rank train the same micro batches, so they must drop
            # the same ones even when only one of them failed to fetch.
            # 1: keep the micro batch out of the loss; 2: no rank can train this step.
            failed = torch.zeros(dataloader.dp_world_size, len(micro_batches), device="cuda")
            failed[dataloader.dp_rank, dataloader.failed_micro_batches] = 1
            failed[dataloader.dp_rank, dataloader.unbuildable_micro_batches] = 2
            dist.all_reduce(failed, op=dist.ReduceOp.MAX)
            # An NCCL all-reduce returns once it is enqueued, not once every rank joined it.
            # Reading the result on the host waits for every rank's contribution, which each
            # rank makes only after its fetch: without this, a data master that finished
            # fetching first deleted the arrays while its CP peers were still fetching them.
            failed = failed.cpu()
            # Every rank has fetched its samples now, so one rank per data rank frees them
            # (dummy micro batches may reuse another data rank's, hence after the world
            # all-reduce).
            if is_data_master:
                dataloader.release_payloads()
            # A step where no micro batch's samples could be fetched anywhere is not a
            # transient failure (unreachable or mismatched env worker pools): stop instead of
            # training on nothing.
            # Every rank raises together, after the all-reduce, so none waits on the others.
            if bool((failed == 2).any()):
                raise RuntimeError(
                    "Could not fetch a multimodal sample, and no other multimodal sample of its rank's step could "
                    "stand in for it to run the vision encoder; check that trainer ranks reach the env worker pools"
                )
            if failed.numel() and bool(failed.all()):
                raise RuntimeError(
                    "Could not fetch the training samples of any micro batch this step; check that "
                    "trainer ranks reach the env worker pools' payload URLs (see the trainer and env-worker-pool logs)"
                )
            dropped = failed[dataloader.dp_rank].nonzero().flatten().tolist()
            drop_micro_batches(micro_batches, dropped)
            dropped_micro_batches = int(failed.sum().item())
            if dropped:
                logger.warning(f"Dropped {len(dropped)} micro batches whose samples could not be fetched")
        load_data_time = time.perf_counter() - load_data_start_time
        logger.debug(f"Loaded batch in {format_time(load_data_time)}")

        batch_size = len(micro_batches)
        memory_profiler = None
        if config.memory_profiler_path is not None:
            memory_profiler = MemoryProfiler(progress.step, config.memory_profiler_path)

        forward_backward_start_time = time.perf_counter()
        perf_counter = get_perf_counter(model)

        tensor_stats, routing_stats, step_local_num_tokens, step_local_flops, grad_scale = forward_backward(
            micro_batches
        )
        # Free this batch before the next one is received and converted
        del micro_batches

        # Divide by max_scale and undo FSDP's per-rank averaging across dp_cp so the final
        # gradient is the true per-token mean over the global batch.
        if gradient_manager is None:
            scale_gradients_(None, model, grad_scale)

        # Optionally, clip the gradients
        grad_norm: torch.Tensor | None = None
        group_grad_norms: dict[str, torch.Tensor] = {}
        if config.optim.max_norm is not None:
            grad_norm, group_grad_norms = clip_grad_norm_(gradient_manager, model, config.optim.max_norm)
        if draft is not None:
            draft_grad_norm = draft.clip_grad_norm_(config.optim.max_norm)

        # An async checkpoint must finish copying the state before the optimizer step mutates it
        ckpt_manager.wait_for_staging()

        # Update the model parameters
        optimizer.step()
        optimizer.zero_grad()
        if draft is not None:
            draft.step()
            draft.maybe_publish(progress.step, config.output_dir)

        # Update learning rate scheduler
        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        forward_backward_time = time.perf_counter() - forward_backward_start_time

        # Broadcast the model just produced (policy v{progress.step}). The final
        # broadcast keeps inference synchronized with the completed trainer.
        if weight_sender is None or progress.step <= published:
            broadcast_weights_time = 0
        else:
            broadcast_weights_start_time = time.perf_counter()
            # Drain all pending work first (e.g. the optimizer step's tail), so
            # no running kernel holds a block that empty_cache frees under it.
            torch.cuda.synchronize()
            # The filesystem broadcast gathers and converts each layer
            # (fp8 included), peaking ~50 GiB above the resident weights:
            # release cached blocks (incl. offload-stream pools) to give it
            # the full headroom. ModelExpress publishes rank-local shards with
            # no gather, so it keeps the cache. With expandable segments the
            # release hands every segment back to the driver and the next step
            # maps them back in, which costs seconds each way.
            if config.weight_broadcast.type != "modelexpress":
                torch.cuda.empty_cache()
            weight_sender.broadcast(model, step=progress.step)
            broadcast_weights_time = time.perf_counter() - broadcast_weights_start_time

        # Count the step before checkpointing it, so a resume continues the counters from here.
        # The dp mesh excludes cp, whose ranks hold the same rows.
        global_counts = torch.tensor([step_local_num_tokens, step_local_flops], dtype=torch.float64, device="cuda")
        dist.all_reduce(global_counts, op=dist.ReduceOp.SUM, group=parallel_dims.get_mesh("dp").get_group())
        num_tokens, num_flops = int(global_counts[0].item()), global_counts[1].item()
        progress.total_tokens += num_tokens
        progress.total_samples += batch_size

        # Checkpoint the step we just finished (model = policy v{progress.step}).
        is_ckpt_step = bool(config.ckpt and config.ckpt.interval) and progress.step % config.ckpt.interval == 0
        # The last step is written once after the loop (final ckpt), so skip it here.
        if (is_ckpt_step or step_action == "checkpoint") and not is_last_step:
            controller.progress.report("saving_checkpoint", step=progress.step)
            logger.info(f"Saving checkpoint at step {progress.step}")
            save_ckpt_start_time = time.perf_counter()
            ckpt_manager.save(progress.step, model, [optimizer], progress)
            if step_action == "checkpoint":
                # The action commits once the checkpoint is on storage, including the remote.
                ckpt_manager.flush()
            elif config.rollout_transport.retain:
                # Releasing retained rollouts needs the checkpoint on storage.
                ckpt_manager.wait()
            dataloader.commit(progress.step, release=is_data_master)
            if step_action == "checkpoint":
                controller.mark_saved(progress.step)
            save_ckpt_time = time.perf_counter() - save_ckpt_start_time

            ckpt_manager.maybe_clean()
        else:
            save_ckpt_time = 0

        # Optionally, dump memory snapshot
        if memory_profiler is not None:
            memory_profiler.step()

        if is_moe_model:
            moe_stats, step_tokens_per_expert = get_global_moe_stats(model, routing_stats, ep_group, dp_cp_group)
            for name, values in moe_stats.items():
                tensor_stats.add(name, values)

        # Synchronize the tensor metrics across all steps and ranks
        tensor_metrics = tensor_stats.compute_stats()
        if is_moe_model:
            tensor_metrics.update(get_expert_load_stats(step_tokens_per_expert, dp_cp_group))

        throughput = perf_counter.get_step_tokens_per_second(num_tokens, forward_backward_time)
        mfu = perf_counter.get_step_mfu(num_flops, forward_backward_time)
        mfu_6dn = perf_counter.get_step_mfu(
            perf_counter.flop_counter.flops_per_token_6dn * num_tokens, forward_backward_time
        )
        peak_memory, non_torch_memory, peak_allocated_memory = get_peak_memory_across_ranks()
        max_peak_memory = max(max_peak_memory, peak_memory)

        # Log step metrics
        step_time = time.perf_counter() - step_start_time
        active_step_time = step_time - wait_for_batch_time
        if progress.step > start_step and wait_for_batch_time >= active_step_time:
            logger.warning(
                f"Trainer waited {format_time(wait_for_batch_time)} for a batch, at least as long as its "
                f"{format_time(active_step_time)} active step time. Train-inference compute is imbalanced; "
                "add more inference nodes."
            )
        step_message = f"Step {progress.step} | {format_time(step_time):>7} | Loss {tensor_metrics['loss/mean']:.4f} | Entropy {tensor_metrics.get('entropy/all/mean', float('nan')):.4f}"
        if "mismatch_kl/all/mean" in tensor_metrics:
            step_message += f" | Mismatch KL {tensor_metrics['mismatch_kl/all/mean']:.4f}"
        if grad_norm is not None:
            step_message += f" | Grad. Norm {grad_norm:.4f}"
        step_message += f" | LR {current_lr:.2e} | Throughput {throughput:.0f} tokens/s | MFU {mfu:.1f}% | MFU 6DN {mfu_6dn:.1f}% | Peak Mem. {peak_memory:.1f} GiB (allocated {peak_allocated_memory:.1f})"
        if "max_vio/mean" in tensor_metrics:
            step_message += f" | Max Vio {tensor_metrics['max_vio/mean']:.4f}"
        if "ep_imbalance/rank/mean" in tensor_metrics:
            step_message += f" | EP Imbalance {tensor_metrics['ep_imbalance/rank/mean']:.4f}"
        if "routing_confidence/mean" in tensor_metrics:
            step_message += f" | Routing Conf. {tensor_metrics['routing_confidence/mean']:.4f}"
        logger.success(step_message)

        # Log performance metrics
        perf_metrics = {
            "perf/throughput": throughput,
            "perf/throughput_per_gpu": throughput / world.world_size,
            "perf/mfu": mfu,
            "perf/mfu_6dn": mfu_6dn,
            "perf/peak_memory": peak_memory,
            "perf/non_torch_memory": non_torch_memory,
            "perf/peak_allocated_memory": peak_allocated_memory,
            "step": progress.step,
        }
        asyncio.run(monitors.log(perf_metrics, step=progress.step))

        # Log optimizer metrics
        optim_metrics = {
            "optim/lr": current_lr,
            "step": progress.step,
        }
        if grad_norm is not None:
            optim_metrics["optim/grad_norm"] = grad_norm.item()
        if group_grad_norms:
            values = torch.stack(list(group_grad_norms.values())).tolist()
            optim_metrics.update({f"optim/grad_norm/{group}": value for group, value in zip(group_grad_norms, values)})
        asyncio.run(monitors.log(optim_metrics, step=progress.step))
        if draft is not None:
            draft_metrics = draft.current_step.metrics(draft_grad_norm)
            asyncio.run(monitors.log({**draft_metrics, "step": progress.step}, step=progress.step))

        # Compute derived metrics
        entropy_mean = tensor_metrics.get("entropy/all/mean", 0.0)
        mismatch_kl_mean = tensor_metrics.get("mismatch_kl/all/mean")
        if mismatch_kl_mean is not None and entropy_mean > 0:
            tensor_metrics["kl_ent_ratio/mean"] = mismatch_kl_mean / entropy_mean

        tensor_metrics["step"] = progress.step
        asyncio.run(monitors.log(filter_rl_trainer_tensor_stats_for_wandb(tensor_metrics), step=progress.step))

        # Log time metrics
        time_metrics = {
            "time/step": step_time,
            "time/wait_for_batch": wait_for_batch_time,
            "time/load_data": load_data_time,
            "payload/dropped_micro_batches": dropped_micro_batches,
            "time/broadcast_weights": broadcast_weights_time,
            "time/save_ckpt": save_ckpt_time,
            "time/forward_backward": forward_backward_time,
            "step": progress.step,
        }
        asyncio.run(monitors.log(time_metrics, step=progress.step))

        # Log disk metrics
        disk_metrics = get_ckpt_disk_metrics(config.output_dir)
        disk_metrics["step"] = progress.step
        asyncio.run(monitors.log(disk_metrics, step=progress.step))

        # Send heartbeat if configured
        if heart is not None:
            heart.beat()

        if is_last_step:
            break
        progress.step += 1

    if config.trace_path:
        prof.__exit__(None, None, None)
        config.trace_path.mkdir(parents=True, exist_ok=True)
        trace_file = str(config.trace_path / f"trace_{dist.get_rank()}.json.gz")
        logger.info(f"Saving trace to {trace_file}")
        prof.export_chrome_trace(trace_file)
        logger.info(f"Saved trace to {trace_file}")

    # Write final checkpoint
    if config.ckpt is not None or step_action is not None:
        if not past_end:
            controller.progress.report("saving_checkpoint", step=progress.step)
            logger.info(f"Saving final checkpoint at step {progress.step}")
            ckpt_manager.save(progress.step, model, [optimizer], progress)
            ckpt_manager.wait()
            dataloader.commit(progress.step, release=is_data_master)
            if not paused:
                ckpt_manager.maybe_clean()
        ckpt_manager.close()
        if step_action is not None:
            controller.mark_saved(progress.step)
    if draft is not None:
        draft.publish(progress.step, config.output_dir)

    if gradient_manager is not None:
        gradient_manager.close()
    micro_batch_workers.close()

    logger.info(f"Peak memory: {max_peak_memory:.1f} GiB")
    last_step = progress.step - 1 if past_end else progress.step
    logger.success(f"RL trainer {'paused' if paused else 'finished'} at step {last_step}")
    asyncio.run(monitors.finalize(paused=paused))
    if paused and world.is_master:
        # The run's owner reads the committed pause from the control API, then stops the run.
        controller.progress.report("paused", step=progress.step)
        logger.info("Paused, serving the control API until the run is stopped")
        control_server.wait()


def main():
    """Main entry-point for RL trainer. Run using `uv run trainer`"""
    set_proc_title("Trainer")
    train(cli(TrainerConfig))


if __name__ == "__main__":
    main()
