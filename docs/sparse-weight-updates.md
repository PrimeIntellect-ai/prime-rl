# Sparse Weight Updates

With `[weight_broadcast] sparse = true`, the trainer sends only the values that a step changed. Every trainer rank keeps two things in its host memory: a copy of the weights it sends, as of the last version, and buffers with the changes since the version before. It registers both with [ModelExpress](model-express.md) (MX) as plain `uint8` tensors, and engines read them over RDMA (NIXL). An engine reads the changes while it serves, and pauses only to apply them. An engine that cannot use the changes, such as one that just started, reads all its weights from the copy instead, while it is paused.

```toml
[weight_broadcast]
type = "modelexpress"
sparse = true
sparse_buffer_fraction = 0.05
```

Turn it on for full fine-tuning at a small learning rate, where most bf16 values round to what they were before the step, and engines that keep the weights in bf16. The trainer log says after every update which share of the weights changed, and what the fullest bf16 buffer on any rank needed of its `sparse_buffer_fraction`. If a step needs more, every engine reads all weights.

The rest of this page is the contract between the trainer and an engine, which can be written in any language. `prime_rl/utils/sparse_weights.py` holds the format and `prime_rl/inference/sparse_reader.py` a reader that depends on no engine.

## The buffer

A *part* is what one trainer rank sends of the tensors of one dtype. A rank can have several parts, or none. A part's buffer with changes has the same size and address in every version. All integers are little-endian, and all sections begin at multiples of 8 bytes.

| Section | Content |
|---|---|
| Header, at 0 | `"SPARSEWT"`, then 15 u64: format (1), version, base version, number of changes, pages and pieces, start of the index, start and bytes of the layout, start of the offsets, start of the values, capacity, checksums of index, layout and header |
| Index | per page: first change (u32), then number of changes (u32), then checksum (u64); per piece: checksum of its elements after the update (u64) |
| Layout | JSON, padded with spaces: `{"dtype": "BF16", "pieces": [[name, shape, start, count], ...]}`. The same in every version |
| Offsets | per change, the index of the element in its page (u16) |
| Values | per change, the new value in the part's dtype |

- **Names and dtypes** are those of the Hugging Face checkpoint. Dtypes are spelled as in safetensors: `BF16`, and `F32` for the few tensors the model keeps in fp32.
- **A piece** is `count` consecutive elements of a tensor from flat, row-major index `start` on. A tensor that several trainer ranks hold has a piece on each. No element is in two pieces.
- **A page** is 65,536 consecutive elements of a piece, from the piece's first element on; its last page may be shorter. Pages are numbered through the pieces in order. The changes of a page are consecutive and ascending. The pages themselves can lie in any order, so readers must use the index.
- **Values are absolute**, not differences: applying them twice does no harm, and nothing is rounded.
- **Tensors that are in no part** are the frozen n-gram tables and the checkpoint tensors that the trainer does not load (`mtp.*`). An engine must load them itself. Other frozen weights are in a part and never change.

### Size

A buffer has room for `ceil(sparse_buffer_fraction * elements)` changes of its part, at least 4,096, and never grows. `sparse_buffer_fraction` applies to bf16 weights only: a step changes nearly every fp32 value, so a part whose values have 4 bytes or more has room for all its elements. A change takes 2 bytes plus its value: 4 for bf16, 6 for fp32. The index takes 16 bytes per page.

The copy of all weights holds the elements of a part's pieces one after the other, in the part's dtype and without gaps. Like the buffers, it is page-locked host memory. For bf16 and the default `sparse_buffer_fraction`, both together take 2.2 bytes for each element that the rank sends: 625 GB for 284B parameters, summed over all ranks, of which 57 GB are buffers.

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
4. Read header and index, and check them. If the changes lead on from the weights here (see [Versions](#versions)), read the offsets and values of the held pages that changed; joining nearby ranges saves reads. Check the page checksums and release the lease.
5. Pause and write the values. If the changes do not lead on, or a checksum is wrong, take a lease again and read the held pages from the copy of all weights.
6. Compare the live weights with the piece checksums, and resume only if they are right.

### Leases

A version stays readable until the trainer has a new one. The trainer then waits for all leases on the old version before it writes to its memory. A lease ends when the reader deletes it or after its `ttl_seconds`. The vLLM worker takes 20 seconds and renews the lease between its reads, by sending `RegisterWorker` and `RegisterVersionLease` again, so an engine that dies in a read delays the trainer by at most that long, and one that goes on reading is waited for. After `weight_broadcast.timeout` the trainer goes on, whatever the leases say.

A reader that loses its lease can therefore read a mix of two versions. The piece checksums find that. The vLLM worker then reads everything again, and stops the run with an error if the weights are still wrong after three times. It never serves weights that did not pass.

## Checksums

All are sums modulo 2^64, so they can be computed in parallel and in any order. Values count as signed integers.

| Checksum | Over | Checked |
|---|---|---|
| Header, index, layout | `(i + 1) * word[i]` over the section's u64 words; the header without its own checksum | before anything else is used |
| Page | `(offset + 1) * (2^32 + value)` over its changes | before a live weight is touched |
| Piece | `(i + 1) * value` over **all** elements of the piece after the update, `i` their index in the tensor | before or after the update |

The first two find a changed, missing or old byte in what was read. The last one is over the weights themselves, and finds a wrong base, a wrong mapping and a wrong rounding. It adds up over the pieces of a tensor and over the workers of an engine. An engine can compare it in two ways:

- **Before the pause** (recommended): keep the sum of every tensor from the last update, read the live values at the changed positions, and add `(i + 1) * (new - old)` for each. If the result is not the trainer's, the live weights are still untouched.
- **After the update**, over all live weights: in the pause, or right after resuming if the engine stops serving on a mismatch. This also finds a wrong write. The vLLM worker does it in the pause.

## Versions

The header has the number of the version and of its base version. There is one rule: the changes lead on from an engine's weights if the engine holds the base version. Any other engine reads all weights.

A version that has itself as base version holds no changes, only checksums. An engine that holds the same weights already is done, and any other reads all of them. The trainer sends such a version

- as the first one of a run. An engine that has loaded the checkpoint that the trainer starts from finds the right checksums and reads nothing. One with random weights (`load_format = "dummy"`) reads everything.
- after a step that changed more than one of its buffers holds.

An engine that joins, restarts or misses a version holds no version or an old one, so it reads all weights once and applies changes from then on. The orchestrator pauses and resumes all engines of an update together, so the others wait for it.

## Limitations

- The weights must be sharded along their first dimension, and every checkpoint tensor must be a contiguous slice of a trainer tensor. That does not hold for the trainer's Qwen3.5-MoE, Qwen3.8 Flash Next, Inkling 2 and gpt-oss. LoRA is not supported.
- The vLLM worker supports tensors that the engine keeps as blocks of rows and columns, in the trainer's dtype, a narrower one (fp32 as bf16, int64 as int32), or bf16 as fp32. Of a tensor in a narrower dtype, such as the norms of DeepSeek-V4, it holds a copy in the trainer's dtype and rounds that. The checksums are of the copy, so such an engine reads all weights at the first update unless the checkpoint's values are the same in the narrower dtype. The model's loader may only copy weights and fill padding. That does not hold for Nemotron-H, as vLLM keeps the negative exponential of its `A_log`. Nor does it for DeepSeek-V4 with tensor parallelism if a worker then has fewer attention heads than its kernel takes, as prime-rl pads its attention sinks by rewriting the whole tensor. Tensors that vLLM derives from the weights after loading are derived again in every update. For experts it finds out how vLLM rearranged them for their kernel. Quantized engines are not supported.
- A model or an engine that is not supported stops the run at its first update, with the name of a tensor. So does a parameter of the engine that the trainer does not send, because it would keep its old values without notice. The exceptions are n-gram tables, and the vision weights of DeepSeek-V4.1, which the trainer does not train.
- Weights that no worker holds, and replicated heads (fewer key-value heads than tensor-parallel workers), are not covered by the checksum after the update. An engine with replicated heads reads all weights at the first update, as it cannot tell whether it holds them.
- An engine reads whole pages. With tensor parallelism, it also reads the columns that it does not keep.
