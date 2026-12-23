import prime_rl._compat  # noqa: F401

import json
import math
import time
import asyncio
from datetime import timedelta

# Import environment before any other imports
# ruff: noqa: I001

from prime_rl.utils.act_offloading import maybe_activation_offloading
import torch
from torch.profiler import profile, ProfilerActivity
from transformers import AutoConfig
from prime_rl.trainer.ckpt import (
    Progress,
    prepare_init_checkpoint,
    prepare_resumed_model_files,
    setup_ckpt_manager,
    setup_model_files,
)
from prime_rl.configs.blocks.ckpt import ckpt_output_dir
from prime_rl.utils.pathing import (
    get_ckpt_dir,
    resolve_latest_ckpt_step,
)
from prime_rl.configs.components.trainer.pretrain import PretrainTrainerConfig
from prime_rl.configs.components.trainer.sft import SFTTrainerConfig
from prime_rl.configs.components.trainer.ckpt import TrainerCheckpointConfig
from prime_rl.transports.weights.base import prune_broadcasts_beyond
from prime_rl.transports.weights.sender import setup_weight_sender
from prime_rl.utils.cp import setup_context_parallel, setup_cp_params, shard_for_cp, validate_cp_seq_lens
from prime_rl.trainer.lora import get_lora_state, setup_checkpoint_adapter
from prime_rl.trainer.models.layers.lm_head import IGNORE_INDEX, LossGroups
from prime_rl.utils.logger import format_time, setup_logger
from prime_rl.trainer.optim import setup_optimizer
from prime_rl.trainer.scheduler import setup_scheduler
from prime_rl.trainer.micro_batches import run_micro_batches, step_result, to_host
from prime_rl.trainer.model import (
    forward,
    get_full_offload_dtype_policy,
    is_tt_moe_model,
    reshard_module,
    check_ckpt_dir,
    setup_tokenizer,
    setup_model,
    take_moe_routing_stats,
)
from prime_rl.trainer.moe_runtime import setup_moe_comm_env
from prime_rl.trainer.parallel_dims import get_parallel_dims, resolve_ep
from prime_rl.trainer.perf import get_perf_counter
from prime_rl.trainer.data import get_dataset_progress, get_dataset_state, setup_dataloader
from prime_rl.trainer.pretrain.loss_groups import group_counts, group_weights
from prime_rl.trainer.pretrain.data import (
    TokenDataset,
    check_ranks_see_same_data,
    detect_separator,
    setup_token_dataset,
    warn_if_no_document_separator,
)
from prime_rl.trainer.sft.data import SFTDataset, load_sft_dataset, setup_sft_dataset
from prime_rl.trainer.val import Validation
from prime_rl.trainer.utils import (
    GarbageCollection,
    MemoryProfiler,
    broadcast_step_action,
    clip_grad_norm_,
    get_ckpt_disk_metrics,
    get_peak_memory_across_ranks,
    prepare_gradient_offload,
    print_sample,
    scale_gradients_,
    setup_cpu_offload,
    setup_torch_distributed,
)
from prime_rl.trainer.vlm import setup_processor
from prime_rl.trainer.world import get_world
from prime_rl.control.controller import Controller
from prime_rl.control.server import ControlServer
from prime_rl.utils.distributed import all_gather_bytes, broadcast_bytes
from prime_rl.utils.heartbeat import Heartbeat
from prime_rl import monitors
from prime_rl.utils.utils import clean_exit
import torch.distributed as dist


@clean_exit
def train(config: SFTTrainerConfig | PretrainTrainerConfig):
    # Setup world and logger
    world = get_world()
    logger = setup_logger(
        config.log.level,
        json_logging=config.log.json_logging,
    )
    logger.info(f"Starting trainer in {world} (output_dir={config.run_dir})")

    # Setup the monitors
    asyncio.run(
        monitors.setup(
            producer="trainer",
            wandb=config.monitors.wandb,
            prime=config.monitors.prime,
            file=config.monitors.file,
            output_dir=config.run_dir,
            run_config=config,
            eval_env_names=[source.resolved_name for source in config.eval.source] if config.eval else [],
            overview_flavor="sft",
        )
    )

    # Setup heartbeat (only on rank 0)
    heart = None
    if config.heartbeat is not None and world.rank == 0:
        logger.info("Initializing heartbeat")
        heart = Heartbeat(config.heartbeat)

    ckpt_dir = get_ckpt_dir(ckpt_output_dir(config.run_dir, config.ckpt))
    checkpoint_step = None
    if config.resume is not None:
        if config.resume.dir is not None:
            checkpoint_step = config.resume.dir_step
        else:
            checkpoint_step = config.resume.step
            if checkpoint_step is None:
                checkpoint_step = resolve_latest_ckpt_step(ckpt_dir)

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
        config.model, config.tokenizer, ckpt_dir, config.resume, config.ckpt, checkpoint_step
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

    total_micro_batches = config.data.batch_size * config.model.cp
    micro_batches_per_step = world.world_size * config.data.micro_batch_size
    assert total_micro_batches % micro_batches_per_step == 0, (
        f"batch_size * cp ({total_micro_batches}) must be divisible by "
        f"world_size * micro_batch_size ({micro_batches_per_step})"
    )
    grad_accum_steps = total_micro_batches // micro_batches_per_step

    if parallel_dims.cp_enabled:
        assert config.data.seq_len % parallel_dims.cp == 0, "Sequence length must be divisible by CP degree"

    logger.info(f"Initializing tokenizer ({config.tokenizer})")
    check_ckpt_dir(config.model)
    tokenizer = setup_tokenizer(config.tokenizer, config.model.name)
    processor = setup_processor(config.model)
    if config.model.vlm is not None and processor is None:
        raise ValueError(f"[model.vlm] is set but no multimodal processor could be loaded for {config.model.name!r}")

    # Set up checkpoint manager
    logger.info(f"Initializing checkpoint manager ({config.ckpt})")
    model_files = setup_model_files(config.model, tokenizer, processor)
    adapter = setup_checkpoint_adapter(config.model.lora, config.ckpt, source_model_name)
    ckpt_manager = setup_ckpt_manager(
        config.run_dir, config.ckpt, model_files, resume=config.resume, remote_steps=remote_steps, adapter=adapter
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
    from_checkpoint = init_ckpt is not None
    # A LoRA run on an HF model loads its base before a resume too, so it can resume from adapter-only checkpoints
    base_from_model_name = adapter is not None and adapter.base_from_model_name
    loading_from_ckpt_later = (checkpoint_step is not None and not base_from_model_name) or from_checkpoint
    model = setup_model(config.model, parallel_dims, loading_from_ckpt_later)

    if parallel_dims.cp_enabled:
        setup_context_parallel(model, config.model, parallel_dims)

    if config.model.lora is not None:
        get_lora_state().reset_adapter_parameters()

    # Set up the optimizer
    controller.progress.report("initializing_optimizer")
    logger.info(f"Initializing optimizer ({config.optim})")
    optimizer, gradient_manager = setup_optimizer(
        config.optim,
        list(model.named_parameters()),
        parallel_dims,
        offload=config.model.offload,
        model=model,
        full_offload_dtype_policy=(get_full_offload_dtype_policy(model) if config.model.offload == "full" else None),
    )

    # Set up the learning rate scheduler
    logger.info(f"Initializing scheduler with {config.max_steps} steps ({config.scheduler})")
    scheduler = setup_scheduler(optimizer, config.scheduler, config.max_steps, config.optim.lr, checkpoint_step)

    # Set up the dataset and dataloader
    logger.info(f"Initializing data ({config.data})")
    multimodal = config.model.vlm is not None
    dp_rank, dp_size = parallel_dims.data_parallel
    if isinstance(config, PretrainTrainerConfig):
        rows = dp_size * config.data.num_workers * config.data.micro_batch_size
        assert config.data.batch_size % rows == 0, (
            f"batch_size ({config.data.batch_size}) must be divisible by data-parallel size x num_workers x "
            f"micro_batch_size ({rows}), so every dataloader worker reads whole micro-batches of every step"
        )

        # A resume sizes the subsets from the checkpoint's data state.
        resume = None
        if checkpoint_step is not None and not (config.ckpt and config.ckpt.skip_dataloader):
            # Without the files, loading the checkpoint fails with its own error.
            if (
                data_state := ckpt_manager.load_saved_data_state(checkpoint_step, path=external_local_path)
            ) is not None:
                resume = (data_state, checkpoint_step)

        def setup_dataset() -> TokenDataset:
            return setup_token_dataset(
                config.data,
                dp_rank=dp_rank,
                dp_size=dp_size,
                cache_dir=config.run_dir / "data",
                max_steps=config.max_steps,
                resume=resume,
            )

        # Rank 0 writes the table of long documents to the cache, the other ranks then read it. Rank 0's error reaches
        # every rank, so none waits for it.
        error, message = None, None
        if world.rank == 0:
            try:
                dataset = setup_dataset()
                message = b""
            except Exception as e:
                error = e
                message = f"{type(error).__name__}: {error}".encode(errors="backslashreplace")
        rank_0_error = broadcast_bytes(message).decode()
        if error is not None:
            raise error
        if rank_0_error:
            raise RuntimeError(f"Rank 0 failed to set up the data: {rank_0_error}")
        if world.rank != 0:
            dataset = setup_dataset()
        check_ranks_see_same_data(dataset.sampler)
        if dataset.mm.any():
            if config.model.vlm is None:
                raise ValueError("The data has multimodal sources (folders with mm.json), so set [model.vlm]")
            model_config = AutoConfig.from_pretrained(
                config.model.name, trust_remote_code=config.model.trust_remote_code
            )
            for name, fmt in zip(dataset.sampler.names, dataset.mm_formats):
                if fmt is not None:
                    fmt.check(model_config, name)
            if config.data.num_workers < 2:
                logger.warning(
                    "The dataloader workers decode and resize the images of multimodal sources: set data.num_workers "
                    "to 4-8 so that they keep up"
                )
        if config.data.eod_mask_loss:
            dataset.eod_mask_token = detect_separator(dataset.sampler.shards, tokenizer)
        else:
            warn_if_no_document_separator(dataset.sampler.shards, tokenizer)
    else:
        dataset = setup_sft_dataset(
            tokenizer,
            config.data,
            dp_rank=dp_rank,
            dp_size=dp_size,
            renderer_config=config.renderer,
            processor=processor,
            multimodal=multimodal,
        )
    dataloader = setup_dataloader(dataset, config.data, config.model.cp)

    val_raw_datasets = None
    if config.val is not None and isinstance(config, SFTTrainerConfig):
        logger.info(f"Loading validation dataset ({config.val.data})")
        val_raw_datasets = load_sft_dataset(config.val.data)
    validation = None
    if config.val is not None and isinstance(config, PretrainTrainerConfig):
        validation = Validation(config.val, tokenizer, parallel_dims, config.run_dir)

    # Optionally, resume training from a checkpoint
    progress = Progress()

    if checkpoint_step is not None:
        skip = config.ckpt or TrainerCheckpointConfig()
        controller.progress.report("restoring_checkpoint", step=checkpoint_step)
        ckpt_manager.load(
            checkpoint_step,
            model,
            [optimizer],
            progress,
            dataloader=dataloader if not skip.skip_dataloader else None,
            path=external_local_path,
        )
        # The checkpoint finished step ``checkpoint_step``; resume training at the next step.
        progress.step += 1
        if isinstance(dataset, SFTDataset) and not skip.skip_dataloader:
            read_rank_state = ckpt_manager.dataloader_state_reader(checkpoint_step, path=external_local_path)
            view = dataset.saved_view(dataloader, None, world.rank, world.world_size, read_rank_state=read_rank_state)
            views = [json.loads(saved) for saved in all_gather_bytes(json.dumps(view).encode())]
            if (start := dataset.start_together(dataloader, views)) is not None:
                draw, skipped = start
                logger.info(
                    f"The SFT data changed: every dataloader worker starts at draw {draw}, the furthest one reached; "
                    f"{skipped} draws up to there are not trained on"
                )
        logger.info(
            f"Resuming from step {checkpoint_step} (total_tokens={progress.total_tokens}, "
            f"total_samples={progress.total_samples}, dataset_state={get_dataset_state(dataloader)})"
        )
    elif config.model.lora is not None and config.model.lora.init_from is not None:
        ckpt_manager.init_adapter(config.model.lora.init_from, model, [optimizer])
    elif from_checkpoint:
        ckpt_manager.load_weights(init_ckpt, model, [optimizer])
    else:
        logger.info("Starting from scratch")

    # Create the iterator only after a potential resume: iter() forks workers with a
    # copy of the dataset's *current* state, so a later load_state_dict never reaches
    # an already-running worker (the run silently restarts the data from the beginning
    # and re-saves the stale position).
    dataiter = iter(dataloader)

    cp_enabled = parallel_dims.cp_enabled
    cp_rank = parallel_dims.world_mesh["cp"].get_local_rank() if cp_enabled else 0
    dp_cp_group = parallel_dims.get_mesh("dp_cp").get_group()
    cp_size = parallel_dims.cp
    # Pretraining sums the loss of every source, and with data.source.loss_share weights the sources' labels.
    group_names = dataset.sampler.names if isinstance(dataset, TokenDataset) else None
    group_shares = None
    if isinstance(config, PretrainTrainerConfig) and any(
        source.loss_share is not None for source in config.data.source
    ):
        shares = [math.nan if source.loss_share is None else source.loss_share for source in config.data.source]
        group_shares = torch.tensor(shares, dtype=torch.float64, device="cuda")

    def compute_loss(
        micro_batch: dict, groups: dict[str, torch.Tensor] | None = None, group_weight: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass returning (loss_sum, token_count) over unmasked tokens. With ``groups``, adds every source's
        summed loss and scored labels to ``groups["group_loss"]`` and ``groups["group_tokens"]``, and weights every
        label by its source's ``group_weight`` when given."""
        input_ids = micro_batch["input_ids"].to("cuda", non_blocking=True)
        position_ids = micro_batch["position_ids"].to("cuda", non_blocking=True)
        target_ids = micro_batch["target_ids"].to("cuda", non_blocking=True)
        loss_mask = micro_batch["loss_mask"].to("cuda", non_blocking=True)
        seq_lens = micro_batch["seq_lens"].to("cuda", non_blocking=True)
        mm_kwargs = micro_batch.get("mm_kwargs")
        if mm_kwargs is not None:
            mm_kwargs = {key: value.to("cuda", non_blocking=True) for key, value in mm_kwargs.items()}
        mm_type_ids = micro_batch.get("mm_token_type_ids")
        if mm_type_ids is not None:
            mm_type_ids = mm_type_ids.to("cuda", non_blocking=True)

        seq_lens_are_pre_shard = False

        if cp_enabled:
            # CP requires the sequence length to be divisible by cp_size. CatDataset
            # pads every pack to a multiple of it; shard_for_cp raises on violations.
            validate_cp_seq_lens(micro_batch["seq_lens"], input_ids.shape[-1])
            # The VLM shards image inputs itself, after building their positions.
            defer_vlm_cp_to_model = mm_kwargs is not None
            if not defer_vlm_cp_to_model:
                input_ids, position_ids = setup_cp_params(input_ids, position_ids, cp_rank, cp_size)
            seq_lens_are_pre_shard = True
            target_ids = shard_for_cp(target_ids, cp_rank=cp_rank, cp_world_size=cp_size)
            loss_mask = shard_for_cp(loss_mask, cp_rank=cp_rank, cp_world_size=cp_size)

        token_count = loss_mask.sum(dtype=torch.int64)
        host_loss_mask = micro_batch["loss_mask"]
        if cp_enabled:
            host_loss_mask = shard_for_cp(host_loss_mask, cp_rank=cp_rank, cp_world_size=cp_size)
        num_labels = int(host_loss_mask.sum())

        loss_groups = None
        if groups is not None:
            ids = micro_batch["loss_groups"]
            if cp_enabled:
                ids = shard_for_cp(ids, cp_rank=cp_rank, cp_world_size=cp_size)
            ids = ids.to("cuda", non_blocking=True)
            weights = group_weight[ids] if group_weight is not None else None
            loss_groups = LossGroups(ids, len(group_names), weights)
            groups["group_tokens"].index_add_(0, ids.flatten(), loss_mask.flatten().double())

        # Labels without a temperature make the LM head return the summed cross-entropy directly.
        labels = target_ids.masked_fill(~loss_mask, IGNORE_INDEX)

        with maybe_activation_offloading(config.model.ac_offloading, model):
            out = forward(
                model,
                input_ids,
                position_ids,
                seq_lens=seq_lens,
                labels=labels,
                mm_kwargs=mm_kwargs,
                mm_token_type_ids=mm_type_ids,
                seq_lens_are_pre_shard=seq_lens_are_pre_shard,
                num_labels=num_labels,
                loss_groups=loss_groups,
            )
            loss_sum = out["loss"]
            if groups is not None:
                groups["group_loss"] += out["group_loss"].detach().double()

        del out
        return loss_sum, token_count

    def run_eval_loop(data_iter):
        """Validation forward loop. Returns token-weighted global mean loss."""
        total_loss_sum = torch.tensor(0.0, device="cuda")
        total_token_count = torch.tensor(0, dtype=torch.int64, device="cuda")
        nan_count = torch.tensor(0, device="cuda")

        # Variable-length packing yields different per-rank batch counts. Under FSDP
        # every forward is a collective, so all ranks must agree on when to stop —
        # otherwise the first rank to exit deadlocks the rest in the next all-gather.
        # Sync per batch and exit together as soon as any rank exhausts its iterator.
        data_iter = iter(data_iter)

        with torch.no_grad():
            while True:
                micro_batch = next(data_iter, None)
                has_data = torch.tensor(micro_batch is not None, dtype=torch.int32, device="cuda")
                dist.all_reduce(has_data, op=dist.ReduceOp.MIN)
                if has_data.item() == 0:
                    break
                loss_sum, token_count = compute_loss(micro_batch)
                if not torch.isnan(loss_sum.detach()):
                    total_loss_sum += loss_sum.detach()
                    total_token_count += token_count
                else:
                    nan_count += 1

        dist.all_reduce(total_loss_sum, op=dist.ReduceOp.SUM, group=dp_cp_group)
        dist.all_reduce(total_token_count, op=dist.ReduceOp.SUM, group=dp_cp_group)
        dist.all_reduce(nan_count, op=dist.ReduceOp.SUM)

        mean_loss = (total_loss_sum / total_token_count).item() if total_token_count.item() > 0 else float("nan")
        return mean_loss, nan_count.item()

    def run_sft_validation(step: int) -> dict[str, float]:
        val_dataset = setup_sft_dataset(
            tokenizer,
            config.val.data,
            dp_rank=dp_rank,
            dp_size=dp_size,
            max_epochs=1,
            raw_datasets=val_raw_datasets,
            renderer_config=config.renderer,
            processor=processor,
            multimodal=multimodal,
        )
        val_dataloader = setup_dataloader(val_dataset, config.val.data, config.model.cp)
        mean_loss, nan_count = run_eval_loop(val_dataloader)
        if nan_count > 0:
            logger.warning(f"Validation at step {step}: {nan_count} batches had NaN loss")
        if mean_loss != mean_loss:
            logger.warning(f"Validation at step {step} had no valid tokens")
        else:
            logger.success(f"Validation | Step {step} | Loss {mean_loss:.4f}")
        return {"val/loss": mean_loss, "val/perplexity": math.exp(min(mean_loss, 20))}

    def run_validation(step: int) -> None:
        # No train/eval switch: no dropout in these models, and toggling would trigger torch.compile recompilation
        metrics = validation.run(model, step) if validation is not None else run_sft_validation(step)
        if is_tt_moe_model(model):
            # Keep validation routing out of the next training step's statistics.
            take_moe_routing_stats(model)
        asyncio.run(monitors.log({**metrics, "step": step}, step=step))

    def logged_micro_batches(micro_batches):
        for micro_batch in micro_batches:
            print_sample(
                micro_batch["input_ids"].flatten().tolist(), micro_batch["loss_mask"].flatten().tolist(), tokenizer
            )
            yield micro_batch

    gc_handler = GarbageCollection(config.gc.interval) if config.gc else None

    # A broadcast must land at every step an online eval env is due. The schedule is
    # deterministic, so all ranks agree when to enter the transport collective.
    online_eval_intervals = sorted({source.interval for source in config.eval.source}) if config.eval else []

    def is_online_eval_step(step: int) -> bool:
        return any(step % interval == 0 for interval in online_eval_intervals)

    weight_sender = None
    if online_eval_intervals:
        assert config.weight_broadcast is not None
        logger.info(f"Initializing weight broadcast ({config.weight_broadcast})")
        weight_sender = setup_weight_sender(
            config.run_dir,
            config.weight_broadcast,
            config.model.lora,
            model_name=source_model_name,
        )
        # Startup broadcast of the incoming policy: fails fast on a broken
        # transport and lets the evals process re-trigger at the resume step
        # (older broadcasts may have been cleaned).
        startup_version = checkpoint_step or 0
        if world.is_master:
            prune_broadcasts_beyond(config.run_dir, startup_version)
        controller.progress.report("broadcasting_weights", step=progress.step)
        logger.info(f"Broadcasting startup policy weights (v{startup_version}) for online evals")
        weight_sender.broadcast(model, startup_version)

    logger.info(f"Starting training loop (max_steps={config.max_steps or 'infinite'})")
    max_memory = torch.cuda.mem_get_info()[1] / 1024**3  # GiB
    is_first_step = True
    if config.trace_path:
        logger.info(f"Tracing to {config.trace_path}")
        prof = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True).__enter__()
    max_peak_memory = 0.0
    while True:
        # Reset peak memory stats
        torch.cuda.reset_peak_memory_stats()
        if gc_handler is not None:
            gc_handler.run(progress.step)
        is_last_step = config.max_steps is not None and progress.step >= config.max_steps
        controller.progress.report("training", step=progress.step)
        step_action = broadcast_step_action(controller, progress.step) if config.control is not None else None
        paused = step_action == "pause"
        is_last_step = is_last_step or paused

        memory_profiler = (
            MemoryProfiler(progress.step, config.memory_profiler_path) if config.memory_profiler_path else None
        )

        step_start_time = time.perf_counter()

        run_validation_this_step = config.val is not None and (
            (is_first_step and config.val.eval_on_start)
            or (not is_first_step and progress.step % config.val.interval == 0)
        )
        if gradient_manager is None:
            micro_batches = (next(dataiter) for _ in range(grad_accum_steps))
        else:
            micro_batches = [next(dataiter) for _ in range(grad_accum_steps)]
            local_token_count = sum(int(micro_batch["loss_mask"].sum()) for micro_batch in micro_batches)
            global_step_token_count = torch.tensor(local_token_count, dtype=torch.int64, device="cuda")
            dist.all_reduce(global_step_token_count, op=dist.ReduceOp.SUM, group=dp_cp_group)
            global_token_count_val = global_step_token_count.item() // cp_size
            grad_scale = (
                parallel_dims.fsdp_gradient_divide_factor / global_token_count_val
                if global_token_count_val > 0
                else 1.0
            )
            prepare_gradient_offload(
                gradient_manager,
                grad_scale,
                overlap_optimizer=not run_validation_this_step,
            )
        group_weight = None
        if group_shares is not None:
            # The weights need every source's scored labels in the step, over all ranks: counted on the host.
            micro_batches = list(micro_batches)
            counts = torch.from_numpy(group_counts(micro_batches, len(group_names))).double()
            counts = counts.pin_memory().to("cuda", non_blocking=True)
            dist.all_reduce(counts, op=dist.ReduceOp.SUM, group=dp_cp_group)
            # Every CP rank holds the same rows.
            group_weight = group_weights(counts / cp_size, group_shares).float()
        if config.log.log_data:
            micro_batches = logged_micro_batches(micro_batches)

        loss_tokens = torch.zeros((), dtype=torch.float64, device="cuda")
        sums = {"loss_tokens": loss_tokens}
        groups = None
        if group_names is not None:
            groups = {
                key: torch.zeros(len(group_names), dtype=torch.float64, device="cuda")
                for key in ("group_loss", "group_tokens")
            }
            sums |= groups

        def summed_loss(micro_batch: dict) -> torch.Tensor:
            loss_sum, token_count = compute_loss(micro_batch, groups, group_weight)
            loss_tokens.add_(token_count)
            return loss_sum

        # GPU time: the micro-batch loop only queues work.
        forward_backward_start, forward_backward_end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        forward_backward_start.record()
        perf_counter = get_perf_counter(model)
        step_stats = run_micro_batches(
            model,
            micro_batches,
            summed_loss,
            grad_accum_steps,
            parallel_dims,
            perf_counter,
            gradient_manager,
            sums=sums,
        )
        if gradient_manager is None:
            # The gradients of the summed loss are divided by the step's loss tokens once, after the last backward.
            tokens = step_stats["loss_tokens"]
            factor = parallel_dims.fsdp_gradient_divide_factor / tokens.clamp(min=1)
            scale_gradients_(None, model, torch.where(tokens > 0, factor, 1.0).float())
        forward_backward_end.record()

        # Run validation after forward-backward (so torch.compile sees training graph first) but before
        # optimizer step (so eval_on_start evaluates untrained weights)
        if run_validation_this_step:
            run_validation(progress.step)
            # The no-grad validation forward leaves the [lm_head, norm] FSDP2 group unsharded (it
            # opts out of reshard_after_forward), so clip_grad_norm_ below would skip its grad-less
            # unsharded parameters. Reshard so clipping sees every gradient.
            reshard_module(model)

        grad_norm: torch.Tensor | None = None
        group_grad_norms: dict[str, torch.Tensor] = {}
        if config.optim.max_norm is not None:
            logger.debug(f"Clipping gradients with max norm {config.optim.max_norm}")
            grad_norm, group_grad_norms = clip_grad_norm_(gradient_manager, model, config.optim.max_norm)
        # An async checkpoint must finish copying the state before the optimizer step mutates it
        ckpt_manager.wait_for_staging()
        logger.debug("Optimizer step")
        optimizer.step()
        optimizer.zero_grad()

        # Update learning rate scheduler
        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        norms = (
            {"grad_norm": grad_norm, **{f"grad_norm/{group}": norm for group, norm in group_grad_norms.items()}}
            if grad_norm is not None
            else {}
        )
        step_stats, norms = to_host(step_stats, norms)
        result = step_result(step_stats, parallel_dims)
        loss = result.loss_sum / step_stats["loss_tokens"].item() if step_stats["loss_tokens"] > 0 else 0.0
        grad_norm_value = norms["grad_norm"].item() if norms else None
        forward_backward_time = forward_backward_start.elapsed_time(forward_backward_end) / 1000
        if result.nan_count > 0:
            logger.warning(f"{result.nan_count} micro-batches had a NaN loss, left out of the logged loss")

        # Count the step before checkpointing it, so a resume continues the counters from here.
        progress.total_tokens += result.num_tokens
        dataset_progress = get_dataset_progress(dataloader)
        progress.total_samples = dataset_progress["step"]

        # Checkpoint the step we just finished. The last step's checkpoint is written once after
        # the loop, so skip it here to avoid a double-save. Weight broadcasts land at
        # online-eval steps — they are how the inference server picks up the new policy.
        save_ckpt_time = 0
        is_ckpt_step = bool(config.ckpt and config.ckpt.interval) and progress.step % config.ckpt.interval == 0
        if (is_ckpt_step or step_action == "checkpoint") and not is_last_step:
            controller.progress.report("saving_checkpoint", step=progress.step)
            logger.info(f"Saving checkpoint at step {progress.step}")
            save_ckpt_start_time = time.perf_counter()
            ckpt_manager.save(progress.step, model, [optimizer], progress, dataloader=dataloader)
            if step_action == "checkpoint":
                # The action commits once the checkpoint is on storage, including the remote.
                ckpt_manager.flush()
                controller.mark_saved(progress.step)
            save_ckpt_time += time.perf_counter() - save_ckpt_start_time

            ckpt_manager.maybe_clean()

        broadcast_weights_time = 0
        if weight_sender is not None and not is_last_step and is_online_eval_step(progress.step):
            logger.info(f"Broadcasting weights at step {progress.step}")
            broadcast_start_time = time.perf_counter()
            weight_sender.broadcast(model, step=progress.step)
            broadcast_weights_time = time.perf_counter() - broadcast_start_time

        # Optionally, dump memory snapshot
        if memory_profiler is not None:
            memory_profiler.step()

        # Throughput / MFU per step over the full step wall time, as torchtitan reports them with
        # log_freq=1 (tokens since last log / elapsed time).
        step_time = time.perf_counter() - step_start_time
        throughput = perf_counter.get_step_tokens_per_second(result.num_tokens, step_time)
        mfu = perf_counter.get_step_mfu(result.num_flops, step_time)
        mfu_6dn = perf_counter.get_step_mfu(
            perf_counter.flop_counter.flops_per_token_6dn * result.num_tokens, step_time
        )
        peak_memory, non_torch_memory, peak_allocated_memory = get_peak_memory_across_ranks()
        max_peak_memory = max(max_peak_memory, peak_memory)

        # Log step metrics
        step_message = f"Step {progress.step} | {format_time(step_time):>7} | Loss {loss:.4f}"
        if grad_norm_value is not None:
            step_message += f" | Grad. Norm {grad_norm_value:.4f}"
        step_message += f" | LR {current_lr:.2e} | Throughput {throughput:.0f} tokens/s | MFU {mfu:.1f}% | MFU 6DN {mfu_6dn:.1f}% | Peak Mem. {peak_memory:.1f}/{max_memory:.1f} GiB ({peak_memory / max_memory * 100:.1f}%)"
        for name, label in (
            ("max_vio/mean", "Max Vio"),
            ("ep_imbalance/rank/mean", "EP Imbalance"),
            ("routing_confidence/mean", "Routing Conf."),
        ):
            if name in result.metrics and (value := result.metrics[name]) > 0:
                step_message += f" | {label} {value:.4f}"
        logger.success(step_message)

        # Log progress metrics
        samples_by_source = dataset_progress["num_samples"]
        tokens_by_source = dataset_progress["num_tokens"]
        total_samples = sum(samples_by_source.values())
        total_tokens = sum(tokens_by_source.values())
        progress_metrics = {
            "progress/epoch": dataset_progress["epoch"],
            "progress/num_samples": progress.total_samples,
            "progress/num_tokens": progress.total_tokens,
            "step": progress.step,
        }
        if len(samples_by_source) > 1:
            progress_metrics.update(
                **{
                    f"progress/{name}/ratio_samples": num_samples / total_samples
                    for name, num_samples in samples_by_source.items()
                },
                **{
                    f"progress/{name}/ratio_tokens": num_tokens / total_tokens
                    for name, num_tokens in tokens_by_source.items()
                },
            )
        if isinstance(dataset, SFTDataset):
            progress_metrics.update(dataset.progress(dataset_progress))
        if isinstance(dataset, TokenDataset):
            progress_metrics.update(dataset.sampler.progress(dataset_progress["cursor"]))
        asyncio.run(monitors.log(progress_metrics, step=progress.step))

        # Log performance metrics
        perf_metrics = {
            "perf/throughput": throughput,
            "perf/throughput_per_gpu": throughput / world.world_size,
            "perf/peak_memory": peak_memory,
            "perf/non_torch_memory": non_torch_memory,
            "perf/peak_allocated_memory": peak_allocated_memory,
            "perf/mfu": mfu,
            "perf/mfu_6dn": mfu_6dn,
            "step": progress.step,
        }
        asyncio.run(monitors.log(perf_metrics, step=progress.step))

        # Log optimizer metrics
        optim_metrics = {
            "optim/lr": current_lr,
            "step": progress.step,
        }
        if grad_norm_value is not None:
            optim_metrics["optim/grad_norm"] = grad_norm_value
        optim_metrics.update(
            {f"optim/{key}": value.item() for key, value in norms.items() if key.startswith("grad_norm/")}
        )
        asyncio.run(monitors.log(optim_metrics, step=progress.step))

        loss_log_metrics = {
            "loss/mean": loss,
            "loss/perplexity": math.exp(min(loss, 20)),
            "loss/nan_count": result.nan_count,
            "step": progress.step,
        }
        if group_names is not None:
            # Every source's mean loss per scored label, unweighted.
            group_loss, group_tokens = step_stats["group_loss"].tolist(), step_stats["group_tokens"].tolist()
            for name, group_sum, tokens in zip(group_names, group_loss, group_tokens):
                if tokens > 0:
                    loss_log_metrics[f"loss/{name}"] = group_sum / tokens
        # Log tensor stats
        asyncio.run(monitors.log(loss_log_metrics, step=progress.step))

        # Log time metrics
        time_metrics = {
            "time/step": step_time,
            "time/save_ckpt": save_ckpt_time,
            "time/broadcast_weights": broadcast_weights_time,
            "time/forward_backward": forward_backward_time,
            "step": progress.step,
        }
        asyncio.run(monitors.log(time_metrics, step=progress.step))

        # Log disk metrics
        disk_metrics = get_ckpt_disk_metrics(config.run_dir)
        disk_metrics["step"] = progress.step
        asyncio.run(monitors.log(disk_metrics, step=progress.step))

        if result.metrics:
            asyncio.run(monitors.log({**result.metrics, "step": progress.step}, step=progress.step))

        is_first_step = False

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
        controller.progress.report("saving_checkpoint", step=progress.step)
        logger.info(f"Saving final checkpoint at step {progress.step}")
        ckpt_manager.save(progress.step, model, [optimizer], progress, dataloader=dataloader)
        ckpt_manager.wait()
        if not paused:
            ckpt_manager.maybe_clean()
        ckpt_manager.close()
        if step_action is not None:
            controller.mark_saved(progress.step)

    # Broadcast the final weights so the evals process can run its forced final epoch. A paused
    # run has no final epoch.
    if weight_sender is not None and not paused:
        logger.info("Broadcasting final weights")
        weight_sender.broadcast(model, step=progress.step)

    if gradient_manager is not None:
        gradient_manager.close()

    logger.info(f"Peak memory: {max_peak_memory:.1f} GiB")
    logger.success("Trainer paused" if paused else "Trainer finished")
    asyncio.run(monitors.finalize(paused=paused))
    if paused and world.is_master:
        # The run's owner reads the committed pause from the control API, then stops the run.
        controller.progress.report("paused", step=progress.step)
        logger.info("Paused, serving the control API until the run is stopped")
        control_server.wait()
