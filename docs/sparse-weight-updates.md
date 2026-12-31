# Sparse Weight Updates

With `[weight_broadcast] sparse = true`, the trainer sends only the values that a step changed. Every trainer rank keeps two things in its host memory: a copy of the weights it sends, as of the last version, and a log with the changes of the last versions, as many as fit. It registers both with [ModelExpress](model-express.md) (MX) as plain `uint8` tensors, and engines read them over RDMA (NIXL). An engine reads the changes while it serves, and pauses only to write them. The trainer goes on meanwhile, and waits for the engines only if they have not installed a version when it has the next one.

![A full and a sparse weight update of INTELLECT-4 on the same time axis. Full: the trainer is blocked for 3.92 s and the engines are paused for 2.63 s. Sparse: 1.08 s and 0.18 s, and the engines read the changes while they serve.](assets/sparse-weight-updates.svg)

An engine that missed versions, or that copied the weights of another engine while that one was updated, catches up from the log. One that cannot, such as one that started with random weights, reads all its weights from the trainer's copy instead, while it is paused.

![What each engine reads: a running engine the last step's changes, one that missed updates all changes since then, a new one copies a running engine and then reads the changes, and one that is too far behind reads all weights from the trainer's copy.](assets/sparse-weight-log.svg)

```toml
[weight_broadcast]
sparse = true
sparse_buffer_fraction = 0.05
```

Turn it on for full fine-tuning at a small learning rate, where most bf16 values round to what they were before the step, and engines that keep the weights in bf16 or [FP8](#formats). The trainer log says after every update which share of the weights changed, and what the fullest bf16 or FP8 log on any rank needed of its `sparse_buffer_fraction`. If a step needs more, every engine reads all weights.

The rest of this page is the contract between the trainer and an engine, which can be written in any language.

## Adding an engine

The orchestrator knows three routes, which every engine serves, and nothing else about it:

| Route | Body | Does |
|---|---|---|
| `/weight_formats` | `tensors`: name to dtype and shape | answers in which [format](#formats) the engine keeps tensors, once per run |
| `/pull_sparse_weights` | `server_url`, `version_uid`, `weight_version` | reads and checks what the version changed, while the engine serves |
| `/apply_sparse_weights` | the same, and `is_paused` | pauses, writes and resumes, or only writes if `is_paused`. Answers the seconds of each: `pause`, `transfer`, `resume` |

Behind them, an engine in Python shares all but the last row with the others:

| Module | Job |
|---|---|
| `prime_rl/utils/sparse_weights.py` | the format |
| `prime_rl/inference/sparse_weights/reader.py` | reads a version's changes, or all weights, from the trainer |
| `prime_rl/inference/sparse_weights/updater.py` | decides which changes to use, compares checksums, falls back to reading all weights |
| `prime_rl/inference/sparse_weights/held.py` | writes and sums the weights where the engine keeps them, on the GPU |
| `prime_rl/inference/vllm/worker/sparse_weights.py` | finds these places in vLLM. Another engine has its own |

An engine lists for every checkpoint tensor the blocks that a worker keeps, and in which parameter (`Write`), and passes a function that brings what it derives from its weights up to date (`HeldWeights`). It also names two groups of workers: those that share a tensor among them, and those that pause together. An engine in another language does all of this itself, from the rest of this page.

## The buffer

A *part* is what one trainer rank sends of the tensors of one dtype. A rank can have several parts, or none. A part's buffer has the same size and address for the whole run. All integers are little-endian, and all sections begin at multiples of 8 bytes.

| Section | Content |
|---|---|
| Header, at 0 | `"SPARSEWT"`, then u64: format (2), number of pages and pieces, start, bytes and checksum of the layout, start and bytes of the log, number of updates in it; 64 entries for updates; checksum of the header |
| Layout | JSON, padded with spaces: `{"dtype": "BF16", "pieces": [[name, shape, start, count], ...]}`. The same in every version |
| Log | Up to 64 updates, in a ring |

An entry has 5 u64: version, base version, number of changes, start of the update in the buffer, checksum of its index. Entries are in ascending order, and unused ones are 0. An update has three sections, one after the other:

| Section | Content |
|---|---|
| Index | per page: first change (u32), then number of changes (u32), then checksum (u64); per piece: checksum of its elements after the update (u64) |
| Offsets | per change, the index of the element in its page (u16), padded to 8 bytes |
| Values | per change, the new value in the part's dtype |

The trainer takes an update out of the header before it writes over it, and enters a new one once it is complete.

- **Names and dtypes** are those of the Hugging Face checkpoint, except for tensors in another [format](#formats). Dtypes are spelled as in safetensors: `BF16`, and `F32` for the few tensors the model keeps in fp32.
- **A piece** is `count` consecutive elements of a tensor from flat, row-major index `start` on. A tensor that several trainer ranks hold has a piece on each. No element is in two pieces.
- **A page** is 65,536 consecutive elements of a piece, from the piece's first element on; its last page may be shorter. Pages are numbered through the pieces in order. The changes of a page are consecutive and ascending. The pages themselves can lie in any order, so readers must use the index.
- **Values are absolute**, not differences: applying them twice does no harm, and nothing is rounded.
- **Tensors that are in no part** are the frozen n-gram tables and the checkpoint tensors that the trainer does not load (`mtp.*`). An engine must load them itself. Other frozen weights are in a part and never change.

### Size

A log has room for `ceil(sparse_buffer_fraction * elements)` changes of its part, at least 4,096, and for 64 indexes. It never grows. With steps that change 0.2% of the weights, the default of 5% keeps more than 20 versions. `sparse_buffer_fraction` applies to bf16 and FP8 weights only: a step changes nearly every fp32 value, so a part whose values have 4 bytes or more has room to change all its elements 8 times. A change takes 2 bytes plus its value: 3 for FP8, 4 for bf16, 6 for fp32. An index takes 16 bytes per page.

The copy of all weights holds the elements of a part's pieces one after the other, in the part's dtype and without gaps. Like the buffers, it is page-locked host memory. For bf16 and the default `sparse_buffer_fraction`, both together take 2.2 bytes for each element that the rank sends: 630 GB for 284B parameters, summed over all ranks, of which 61 GB are logs.

To find what changed, the trainer compares the live weights with a copy that it makes on the GPU right before the optimizer step, if that leaves 10% of the GPU's memory free at the peak. Otherwise it streams the copy in host memory through the GPU, which takes longer.

## Formats

Some engines quantize weights when they load them. The trainer does the same before it looks for changes, so an engine only copies bytes, and the checksums are of exactly what it holds. No setting is needed, as the engines say what they keep:

![Once, before the first version, the trainer asks in which format the engines keep each weight. After every step it rounds the experts to MXFP8, compares with the last version, and sends each engine what changed in its format.](assets/sparse-weight-formats.svg)

1. For its first version, the trainer lists dtype and shape of all of the checkpoint's tensors.
2. The orchestrator asks every engine at `/weight_formats`. The answer is `{"formats": {<tensor>: <format>}}`, with `""` for a tensor that the engine keeps as it is, and without those that it does not hold, such as the experts of another data parallel rank. The orchestrator passes on all formats of each tensor.
3. The trainer sends a tensor once in every format that an engine keeps it in, and as it is only if an engine needs that, or none holds it. So engines of several kinds can take updates from the same run.

The formats are fixed from then on. An engine that joins later and keeps a tensor in another one is refused with the tensor's name.

There are two formats. Both keep the weights as E4M3 values, and differ in the scales:

| Format | A scale for | Parts of `<tensor>:<format>`, the values | Parts of `<tensor>:<format>_scale` |
|---|---|---|---|
| `mxfp8` (Blackwell) | every 32 weights of a row | `F8_E4M3` | `U8`, `[..., columns / 32]` |
| `fp8_128x128` (Hopper, also runs on Blackwell) | every block of 128 rows and 128 columns | `F8_E4M3` | `F32`, `[rows / 128, columns / 128]`, rounded up |

When the scale of a block changes, all bytes of the block that differ are in the same version.

The bytes that an engine starts from must come from the same rounding, of the bf16 weights and not of the fp32 ones. An engine that rounds differently reads all weights at its first update.

**`mxfp8`** is defined on bits. The largest magnitude of a block has exponent field `k` and mantissa field `m`:

- the scale byte is `k - 8`, plus 1 if `m > 96`, clamped to 0..254. That is the smallest power of two with which the block fits below 448, the largest E4M3 value.
- each value is divided by `2^(scale - 127)`, and rounded to the nearest E4M3 value, ties to even.
- a value that rounds to zero is +0 (0x00) whatever its sign, also -0.0, and if the scale byte is 0, all values of the block are. A step flips the signs of many weights that round to zero, which changes no result and would be sent as changes.

vLLM's `mxfp8_e4m3_quantize` gives the same bytes but for the zeros' signs when FlashInfer is installed, and the vLLM worker clears those. Its PyTorch fallback differs at scale 0, where it writes values other than zero; that takes a block whose largest magnitude is above 0 and at most 2.6e-36.

**`fp8_128x128`** is defined in fp32 arithmetic:

- the scale is `max(largest magnitude, 1e-4) * r`, with `r` the fp32 number nearest to 1/448. Dividing by 448 gives another last bit for half of the scales.
- each value is multiplied by the inverse of the scale, and rounded to the nearest E4M3 value, ties to even. The inverse comes from the GPU's `div.full.f32`, which Triton makes of `1.0 / scale`. Its last bit can differ from that of the exact division.
- blocks are counted from the first row and column of the checkpoint's tensor. Those at its end may have fewer rows or columns.
- only matrices are supported, and not experts that the checkpoint fuses into one tensor, as in Qwen3.5-MoE.

![One scale for each block of 128 x 128 weights. If a step does not change the largest weight of a block, engines get only the bytes that changed. If it does, the block is rounded again, and they also get the new scale. Two trainer GPUs that share a block agree on its largest weight first.](assets/sparse-weight-blocks.svg)

These are the bytes of vLLM's `per_block_cast_to_fp8` when it is compiled, as it is by default, and those of the trainer's own FP8 kernels. Trainer ranks whose shards end inside of a block agree on its largest magnitude first, and the one with its first row sends the scale.

The vLLM worker finds out which weights vLLM quantized (`mxfp8` or `fp8_per_block`, as `quantization` or in a `quantization_config`, on NVIDIA GPUs), and how each kernel wants their values and scales arranged. It refuses if vLLM's blocks are not those of the checkpoint's tensors, or if a kernel does more than reorder and pad them. The first happens if a tensor-parallel worker's share of a matrix, or a matrix that vLLM packs with others, is not a multiple of 128. The second happens if DeepGEMM runs `fp8_per_block`: by default it rounds the weights again, to scales that are powers of two. On Hopper, `VLLM_USE_DEEP_GEMM_E8M0 = "0"` in the engine's `env_vars` turns that off.

## Reading a version

The protocol is that of `modelexpress==0.10.0.dev20261222`: gRPC package `model_express.refit`, `RefitService` on the MX server and `RefitWorkerService` on every trainer rank. MX's own generator client is not needed, and cannot read parts of a tensor.

| Call | Fields sent | Fields used |
|---|---|---|
| `GetWeightVersion` | `uid` | `version.model_name`, and `version.trainer_mesh_id` and `trainer_mesh_generation`, which change when the trainer restarts |
| `RegisterWorker` | `worker` {`worker_id`: any unique name, `role`: `WORKER_ROLE_GENERATOR`, `model_name`}, `ttl_seconds` | |
| `RegisterVersionLease` | `version_id`, `worker_id`, `ttl_seconds` | `lease.lease_id` |
| `ListWeightVersionShards` | `version_id` | `shards[]`: `metadata_endpoint`, `stable_metadata_digest` |
| `GetTrainerShardMetadata`, at that endpoint | `metadata_digest` | `metadata`, JSON whose SHA-256 is the digest |
| `DeleteVersionLease` | `version_id`, `worker_id`, `lease_id` | |

The JSON has the NIXL agent's metadata, `agent_meta_b64`, to load with NIXL, and `tensors[]`. A tensor named `sparse.<rank>.<number>` is the buffer of a part, and `weights.<rank>.<number>` the copy of all its weights. `shards[0]` gives `addr` and `device_id` for NIXL reads of `DRAM` memory. The digest stays the same between versions, so each manifest is fetched once.

1. The orchestrator tells the engine the address of the MX server, the version's id and its number, with every update. An engine needs nothing from before, so it can join at any time.
2. Take a lease on the version, so that the trainer leaves its memory alone.
3. Once per trainer, read each header and layout. They tell which pages hold elements of the rows that this worker keeps.
4. Read the header and the indexes of the updates that lead on from the weights here (see [Versions](#versions)), and check them. Read the offsets and values of the held pages that changed; joining nearby ranges saves reads. Check the page checksums and release the lease.
5. Pause and write the values, update by update. If the updates do not lead on, or a checksum is wrong, take a lease again and read the held pages from the copy of all weights.
6. Compare the checksums of the weights with those of the pieces, and resume only if they are right.

### Leases

The copy of all weights is that of the newest version until the trainer has the next one. The trainer then waits until the orchestrator has reported the old version as installed, and for all leases on it, before it writes to its memory. A lease ends when the reader deletes it or after its `ttl_seconds`. The vLLM worker takes 20 seconds and renews the lease every 5 while it reads, by sending `RegisterWorker` and `RegisterVersionLease` again, so an engine that dies in a read delays the trainer by at most that long, and one that goes on reading is waited for. After `weight_broadcast.timeout` the trainer goes on, whatever the leases say.

A reader that loses its lease can therefore read a mix of two versions. The piece checksums find that. The vLLM worker then reads everything again, and stops the run with an error if the weights are still wrong after three times. It never serves weights that did not pass.

## Checksums

All are sums modulo 2^64, so they can be computed in parallel and in any order. Values of 2 bytes and more count as signed integers, single bytes as unsigned ones.

| Checksum | Over | Checked |
|---|---|---|
| Header, index, layout | `(i + 1) * word[i]` over the section's u64 words; the header without its own checksum | before anything else is used |
| Page | `(offset + 1) * (2^32 + value)` over its changes | before a live weight is touched |
| Piece | `(i + 1) * value` over **all** elements of the piece after the update, `i` their index in the tensor | before or after the update |

The first two find a changed, missing or old byte in what was read. The last one is over the weights themselves, and finds a wrong base, a wrong mapping and a wrong rounding. It adds up over the pieces of a tensor and over the workers of an engine. An engine can compare it in two ways:

- **From the changes** (recommended): keep the sum of every tensor from the last update, read the live values at the changed positions, and add `(i + 1) * (new - old)` for each. This needs no pause, and if the result is not the trainer's, the live weights are still untouched. The same sum is 0 once the changes are written.
- **Over all live weights**, after the update. This also finds weights that something else has changed, but reads all of them.

The vLLM worker does the second one in the first update, after it has read all weights, and when it catches up by more than one version. Otherwise it does the first one.

Some tensors have all experts of a layer, of which each data parallel rank holds a few. All ranks together compare those, after the update.

## Versions

Every update has the number of its version and of its base version. The changes of a version lead on from its base version, and the log mostly has the updates before it too. So there are three cases:

- **The engine knows its version**, and the log leads from there to the new one: it writes these updates in their order.
- **It does not know its version**, as after a load from disk or from another engine: it writes all updates of the log. Values are absolute, so they also repair a mix of versions, if none of them is older than the log. The checksums tell.
- **Neither works:** it reads all weights.

A version that has itself as base version holds no changes, only checksums. An engine that holds the same weights already is done, and any other reads all of them. The trainer sends such a version

- as the first one of a run. The log then has only this one. An engine that has loaded the checkpoint that the trainer starts from finds the right checksums and reads nothing. One with random weights (`load_format = "dummy"`) reads everything.
- after a step that changed more than one of its buffers holds.

Every engine pauses on its own, so the others go on while one reads all weights. The ranks of a data parallel engine pause together, and none resumes if one fails. All engines pause at once when prefill and decode are disaggregated, or when a draft model is swapped too.

### Engines that join

An engine with `load_format = "modelexpress"` copies its weights from the GPUs of another one with the same layout, over RDMA, and the trainer has no part in it. MX's own loader does this. It finds the other engine at the server in `MODEL_EXPRESS_URL`, and loads from disk if there is none. Every engine that others may copy from needs both settings too, and listens on `MX_METADATA_PORT` and `MX_WORKER_GRPC_PORT` plus the index of the GPU. Engines that share a node need different ports, which `server_per_rank` takes care of; if they collide, MX loads from disk. The other engine goes on serving and is updated during the copy, so the weights can be of several versions. The first update repairs them from the log.

MX can also copy what the other engine compiled (torch, Triton and FlashInfer kernels), and FlashInfer's autotune results, so that a new engine need not compile and tune again. Set `MX_ARTIFACT_TRANSFER = "1"` in the `env_vars` of all engines for that. Qwen3-30B-A3B was then healthy after 167 s instead of 223 s, and after 202 s instead of 303 s in MXFP8, which takes longer to tune.

It is off by default, because MX packs whole cache folders and unpacks them over what is there. Use it only if every engine has cache folders of its own that start empty, as in a new pod, and not with a shared `~/.cache`. MX tries it once per folder, and keeps a marker for that in the temporary directory (`modelexpress-artifacts/locks`). Delete the marker if you empty the folders, or MX skips the copy without a message.

## Limitations

- The weights must be sharded along their first dimension (a weight of one row along its columns). A checkpoint tensor may be a slice of a trainer tensor or its transpose, or join several of them, such as the gate and up projections of experts. Each rank must then have whole slices of its first dimension. LoRA is not supported.
- The vLLM worker supports tensors that the engine keeps as blocks of rows and columns, in the trainer's dtype, a narrower one (fp32 as bf16, int64 as int32), or bf16 as fp32. Of a tensor in a narrower dtype, such as the norms of DeepSeek-V4, it holds a copy in the trainer's dtype and rounds that. The checksums are of the copy, so such an engine reads all weights at the first update unless the checkpoint's values are the same in the narrower dtype. The model's loader should only copy weights and fill padding. Where it does more, the worker holds a copy of the checkpoint's tensors, and runs the loader on them again after every update. That is the case for the `A_log` of Nemotron-H, of which vLLM keeps the negative exponential, for some biases of gpt-oss, and for the attention sinks of DeepSeek-V4 with tensor parallelism. The checksums are of these copies too, so such an engine reads all weights at the first update. More than 256 MB of them are not supported, nor are experts. N-gram tables may be on the GPU or in page-locked host memory, also shared by the ranks of a node, but not on disk. Tensors that vLLM derives from the weights after loading are derived again in every update. The only quantizations that it supports are MXFP8 and FP8 with a scale per 128 x 128 block ([Formats](#formats)), and not of layers for which the loader does more than copy, nor of weights of which the engine keeps the transpose.
- A model or an engine that is not supported stops the run at its first update, with the name of a tensor. So does a parameter of the engine that the trainer does not send, because it would keep its old values without notice. The exceptions are n-gram tables, and the vision weights of DeepSeek-V4.1, which the trainer does not train.
- Weights that no worker holds, and replicated heads (fewer key-value heads than tensor-parallel workers), are not covered by the checksum after the update. An engine with replicated heads reads all weights at the first update, as it cannot tell whether it holds them.
- An engine reads whole pages. With tensor parallelism, it also reads the columns that it does not keep.
