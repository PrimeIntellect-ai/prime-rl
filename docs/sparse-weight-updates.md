# Sparse Weight Updates

With `[weight_broadcast] sparse = true`, the trainer sends only the values that a step changed. Every trainer rank writes its changes into fixed-size buffers in its host memory and registers them with [ModelExpress](model-express.md) (MX) as plain `uint8` tensors. Engines read the parts they need from there over RDMA (NIXL), while they serve, and pause only to apply them.

```toml
[weight_broadcast]
type = "modelexpress"
sparse = true
sparse_max_changed = 0.05
```

Turn it on for full fine-tuning at a small learning rate, where most bf16 values round to what they were before the step, and engines that keep the weights in bf16. The trainer log says after every update which share of the weights changed. If that is often more than `sparse_max_changed`, raise it or leave sparse off, as those steps go out in full anyway. It costs page-locked memory on the trainer's hosts: about 2.2 bytes for each parameter in bf16, see [Size](#size). Engines still set up the full update, as the way back when a sparse one cannot be used.

The rest of this page is the contract between the trainer and an engine, which can be written in any language. `prime_rl/utils/sparse_weights.py` holds the format and `prime_rl/inference/sparse_reader.py` a reader that depends on no engine.

## The buffer

A *part* is what one trainer rank changed in tensors of one dtype. A rank can have several parts, or none. A part's buffer has the same size and address in every version. All integers are little-endian, and all sections begin at multiples of 8 bytes.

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
- **Tensors that are not trained** are in no part, such as frozen n-gram tables and checkpoint tensors that the trainer does not load (`mtp.*`). An engine keeps the ones it loaded.

### Size

A buffer has room for `ceil(sparse_max_changed * elements)` changes of its part, at least 4,096, and never grows. A change takes 2 bytes plus its value: 4 for bf16. The index takes 16 bytes per page. Next to its buffers, a rank keeps one copy of its weights in the wire dtype, to compare the next step with. Both are page-locked host memory. For bf16 and the default `sparse_max_changed` of 0.05, that is 2.2 bytes for each element that the rank sends: 625 GB for 284B parameters, summed over all ranks, of which 57 GB are buffers.

If one rank changed more than fits, no rank offers its changes, and the step goes out in full.

## Reading a version

The protocol is that of `modelexpress==0.10.0.dev20261222`: gRPC package `model_express.refit`, `RefitService` on the MX server and `RefitWorkerService` on every trainer rank. MX's own generator client is not needed, and cannot read parts of a tensor.

| Call | Fields sent | Fields used |
|---|---|---|
| `GetWeightVersion` | `uid` | `version.model_name` |
| `RegisterWorker` | `worker` {`worker_id`: any unique name, `role`: `WORKER_ROLE_GENERATOR`, `model_name`}, `ttl_seconds` | |
| `RegisterVersionLease` | `version_id`, `worker_id`, `ttl_seconds` | `lease.lease_id` |
| `ListWeightVersionShards` | `version_id` | `shards[]`: `metadata_endpoint`, `stable_metadata_digest` |
| `GetTrainerShardMetadata`, at that endpoint | `metadata_digest` | `metadata`, JSON whose SHA-256 is the digest |
| `DeleteVersionLease` | `version_id`, `worker_id`, `lease_id` | |

The JSON has the NIXL agent's metadata, `agent_meta_b64`, to load with NIXL, and `tensors[]`. A tensor named `sparse.<rank>.<number>` is a part; its `shards[0]` gives `addr` and `device_id` for NIXL reads of `DRAM` memory. The digest stays the same between versions, so each manifest is fetched once.

1. The trainer announces the version's id through the orchestrator. Take a lease on it, so that the trainer leaves the buffers alone.
2. Once per run, read each header and layout. They tell which pages hold elements of the rows that this worker keeps.
3. Read header and index, and check them. Read the offsets and values of the held pages that changed; joining nearby ranges saves reads.
4. Check the page checksums, release the lease, and check what the weights will be. Then pause, write the values, and resume.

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

The first version of a run has itself as base version and no changes. It only says, with its piece checksums, what the weights must be. An engine that has loaded the checkpoint that the trainer starts from passes this, and step 1 then holds the changes from that checkpoint: such a run needs no full update at all. An engine that cannot compare all its weights must refuse.

Every other version applies only to an engine that holds its base version. An engine refuses if it holds another one, or if a checksum is wrong; its weights are then as they were. If its live weights are wrong after an update, it stays paused.

After a refusal, every engine gets the same step again by the run's full method. For prime-rl that is a full MX update; another setup can use a checkpoint directory that the engine loads. The step after it is sparse again. There is no history of updates to replay.

## Limitations

- The weights must be sharded along their first dimension, and every checkpoint tensor must be a contiguous slice of a trainer tensor. LoRA is not supported.
- The vLLM worker supports tensors that the engine keeps in bf16 or fp32, as blocks of rows and columns. For experts it finds out how vLLM rearranged them for their kernel. It refuses quantized weights, and any other layout fails the first comparison, so every update of such a run is a full one.
- Weights that no worker holds, and replicated heads (fewer key-value heads than tensor-parallel workers), are not covered by the checksum after the update.
