# ModelExpress

The trainer sends its weights to vLLM through [ModelExpress](https://github.com/ai-dynamo/modelexpress) (MX). Inference GPUs pull their shards over RDMA (NIXL) from a host snapshot of the trainer shards, so the trainer does not run a collective with inference.

## Setup

The `inference` extra installs the MX client (`modelexpress==0.10.0.dev20261222`) and the `modelexpress-server` package, which puts the server (0.8.0) and Valkey (the Redis-compatible store it keeps its state in) into the environment's `bin/`. Nothing else needs to be built.

`uv run rl`, and `uv run sft` with online evals, start a run-scoped server and Valkey (logs under `logs/modelexpress/`). Multi-node SLURM jobs start them on the trainer head node. To use an existing server instead, set `slurm.launch_modelexpress = false` and configure `weight_broadcast.host` and `weight_broadcast.port`.

## Config

```toml
[weight_broadcast]
staging_buffer_bytes = 4294967296  # the default; "None" stages the full update
staging_buffers_count = 2          # the default; overlaps the next read with the current install
```

- `staging_mode`: `COPY_TO_HOST` (default) snapshots trainer shards into host memory. `COPY_TO_DEVICE` uses extra GPU memory. `IN_PLACE` copies nothing, but requires the trainer tensors to stay unchanged and already have the transfer dtype until inference has installed them.
- `sparse` (default false): send only the values that a step changed, see [Sparse Weight Updates](sparse-weight-updates.md). `staging_mode` and the staging buffers are not used then.
- `metadata_port` (default 5655): base port of the trainer's NIXL metadata listener. Each trainer GPU listens on this port plus its local device id.
- `manifest_port` (default 6555): base port of the trainer's gRPC server that describes its shards. Each trainer GPU serves on this port plus its local device id.
- `staging_buffer_bytes` × `staging_buffers_count` bounds the extra receiver memory per inference GPU. A buffer is never larger than the GPU's shard, and it must hold the largest tensor. A GPU whose free memory does not hold all buffers plus 1 GiB, such as an 80 GB GPU at the default `gpu_memory_utilization`, uses fewer, down to one. With `staging_buffer_bytes = "None"` each GPU stages a full copy of its shard, which can OOM at high `gpu_memory_utilization`.

## Behavior

- The trainer and inference layouts need not match. Each trainer rank publishes the region of each tensor it holds and each inference worker reads the slices its weight loaders take, so trainer FSDP, HSDP (`dp_replicate`), expert parallelism (`ep`, also below the FSDP size and with uneven shards) and context parallelism (`cp`) combine with tensor, data and expert parallelism in vLLM.
- Each inference worker registers with MX under an id it derives itself, from the run's session, its GPU's UUID, its process id and a random nonce (containers that share a GPU can reuse process ids). The orchestrator sends every engine the same initialization and needs no knowledge of the inference layout: data-parallel engines, external-LB servers, P/D roles and replicas of any size each get their own ids.
- The first update is slower while MX plans the transfer; later updates reuse the plan.
- Inference is paused only after the trainer has published the version. An update that fails on a running engine leaves inference paused; restart the trainer and inference together, since there is no rollback. An engine that is gone is skipped.
- With a copying `staging_mode`, the trainer keeps the version it published until its next broadcast, so an engine that restarts in an RL run [rejoins](inference.md#engines-that-restart) from it. With `IN_PLACE` the version is gone once inference has installed it, and an engine that restarts fails the run. With `sparse`, the trainer keeps the weights for this anyway.
- Trainer rank 0 and the orchestrator (in SFT, the online-eval process) must share the broadcast directory, which holds only rendezvous markers, not weights.
- In P/D deployments, prefill and decode GPUs form one transfer group. Each update pauses the prefill engines first, since a prefill engine's pause waits until decode has pulled the KV it holds, then the decode engines, installs the version on all of them and resumes them.
- NIXL needs a network device that UCX can open. The launcher limits UCX to the node's active RDMA ports (`UCX_NET_DEVICES`), since UCX fails on some other devices, such as an Ethernet bond. Set the variable in `trainer.env_vars` and `inference.env_vars` to choose the devices yourself. On a machine without a network interface, such as a gVisor container, NIXL runs over shared memory and CUDA IPC, so all processes must share the machine.
- With speculative decoding, MX updates the target model and the draft keeps its own weights; a drafter that shares the target's embedding or LM head reads the updated ones. A draft swap (`[orchestrator.speculative_decoding] draft`, changed live) loads from disk at the next update, after the target is installed and before inference resumes.

## Verifying updates

`tools/check_weight_update_bit_exact.py` takes a local HF safetensors checkpoint, W0, and writes two deterministic perturbations of its floating-point tensors, W1 and W2. vLLM cold-loads each version. The trainer publishes W0, W1, W0, W2 and W0 through ModelExpress. Each live install must match its own cold load on every worker for tensor inventory, bytes, dtype, shape, strides, and storage aliasing. The check also requires the live parameters to keep their addresses across updates.

For ModelExpress, the checker verifies each published wire manifest for tensor names, dtypes, shapes, and shard geometry. `--wire-fp32` accepts a regex over native trainer names to specify the expected FP32 tensors independently. The default uses the model's dtype policy. `--forward` additionally compares greedy generations and sampled logprobs against the cold references. `--bf16-values` accepts a regex over checkpoint names for FP32 tensors that the trainer rounds to BF16 on load.

```bash
uv run python tools/check_weight_update_bit_exact.py MODEL_DIR OUTPUT_DIR \
  --trainer-gpus 0,1 --inference-gpus 2,3 --vllm '{"max_model_len": 4096}' \
  --staging-buffer-bytes 4294967296 --staging-buffers-count 2 --forward
```

`--trainer-gpus` selects the FSDP ranks. `--inference-gpus` selects the engine devices, and `--vllm` can set the TP and DP layout explicitly. Use an empty output directory for `report.json`, per-worker fingerprints, and logs. The temporary checkpoints need disk space for two additional copies of the model.

For engines that differ, such as prefill and decode, repeat `--engine '{"gpus": "2,3", "role": "prefill", "vllm": {...}, "config": {"pd_kv_transfer": {}}}'` instead of `--inference-gpus` and `--vllm`. With `--trainer-hosts` and `hosts` in each `--engine`, the processes run on other nodes, and an engine with several hosts spans them, through `--remote-launcher` (`srun` by default). `--model '{"lora": {"merge_for_inference": true}}'` checks updates of merged LoRA adapters.

`--sparse` takes four real optimizer steps, sends each as a sparse update, and compares the engines with cold loads of the trained weights. `--engine-restarts-at 2` kills the first engine before the third update and starts it again: it must catch up from the trainer's log, and no engine may read all weights.

The `modelexpress` and `b200-modelexpress` groups of the full GPU suite run every architecture from one trainer GPU to one engine GPU, on H100 and B200. The nightly `modelexpress` suite in `regression.yml` runs them from four trainer GPUs to four engine GPUs in several layouts.

## LoRA adapters

<img src="assets/lora-adapter-updates.svg" width="830" alt="Before: the trainer writes the adapter to a shared filesystem, and every engine loads the files. Now: the trainer copies the adapter to its page-locked memory, and every engine reads it from there over RDMA while it serves." />

A LoRA run sends only its adapter, unless `model.lora.merge_for_inference` is set. The first trainer rank gathers the adapter in page-locked host memory and offers it as a ModelExpress version. The engines read it over RDMA while they serve, compare its checksum, and give it to vLLM from memory, so the engines need no filesystem that the trainer writes to. The trainer does not wait for them: the adapter stays readable until the next one, and only then does the trainer wait for engines that still read.

The `staging_*` and `sparse*` settings of `[weight_broadcast]` do not apply, and a run that sets them is rejected. The [admin route](inference.md#admin-routes) is `/load_lora_adapter`.

## Trainer restarts

With `rollout_transport.retain`, a restarted trainer registers new shards, and the engines plan their updates again from them. If the trainer dies in a broadcast before it has published the version, the new one offers the version again. If it dies while the engines read its memory, the update fails and leaves inference paused, so the run stops and must be resumed. `--trainer-dies-at 2` makes the checker kill the trainer in its third broadcast and start another one.

## Limitations

Frozen n-gram tables (`model.freeze_engram_tables`, required by DeepSeek-V4.1) stay out of every update: the engine keeps the tables it loaded. So do the n-gram tables of Qwen3.8 with LoRA, and the vision weights of DeepSeek-V4.1, which the trainer does not load. Pipeline parallelism is untested.
