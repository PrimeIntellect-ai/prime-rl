import msgspec
import numpy as np


class MMImageRef(msgspec.Struct, array_like=True, gc=False):
    url: str
    offset: int
    length: int


class MMRefs(msgspec.Struct, array_like=True, gc=False):
    images: list[MMImageRef]


# Routed experts are large per-token arrays. tolist() is too expensive, so we
# send raw bytes through msgpack and carry the shape/dtype needed to rebuild.
class RoutedExperts(msgspec.Struct, array_like=True, gc=False, omit_defaults=True):
    data: bytes
    shape: list[int]  # [seq_len, layers, topk]
    dtype: str


class SamplerSupport(msgspec.Struct, array_like=True, gc=False, omit_defaults=True):
    """The sampler's support per token in CSR form: an int32 count per token position (0 = none),
    the flat int32 ``ids`` and a bool per token marking a replayed sampling mask (any other row is
    a head of the sampler's distribution). ``logprobs`` optionally carries the sampler's float32
    logprob of each id, NaN where a packed sample has none."""

    ids: bytes
    counts: bytes
    replayed: bytes
    logprobs: bytes | None = None


# Where an env worker that keeps a trace's arrays leaves the references to them:
# ``trace.info[PAYLOAD_INFO_KEY] = {"url": ..., "branches": {index: {"id", "fields", ...}}}``.
PAYLOAD_INFO_KEY = "prime_rl_payload"
# Where a KV-cache programming rollout records its authoritative MutationProgram JSON.
KV_MUTATION_PROGRAM_INFO_KEY = "kv_mutation_program"
KV_MUTATION_PROGRAMS_INFO_KEY = "kv_mutation_programs"
KV_UNIT_BLOCK_SIZE_INFO_KEY = "kv_unit_block_size"


# A sample's training arrays kept by the env worker at ``url`` (see
# ``prime_rl.transports.payload``): the trainer fetches them by ``id`` and keeps the first
# ``num_tokens``.
class PayloadSlice(msgspec.Struct, array_like=True, gc=False):
    url: str
    id: str
    num_tokens: int
    fields: list[str]  # which of routed_experts / sampler_support (/ its logprobs) it holds
    routed_shape: list[int] | None = None  # [layers, top_k] of its routing rows
    routed_dtype: str | None = None


# One branch's training arrays as an env worker serves them.
class BranchArrays(msgspec.Struct, array_like=True, gc=False, omit_defaults=True):
    routed_experts: RoutedExperts | None = None
    sampler_support: SamplerSupport | None = None


# Produced by the orchestrator's train sink; consumed in-process by
# ``prepare_batch``, which packs samples into per-rank ``MicroBatch``es.
class TrainingSample(msgspec.Struct, array_like=True, gc=False, omit_defaults=True):
    """A single training example — one branch of a rollout as a flat token sequence.

    There is no prompt/completion split: an agentic, multi-turn branch interleaves context and
    model-sampled spans, so ``mask`` marks which tokens are trainable (model-sampled) and
    ``logprobs`` / ``temperatures`` are aligned per token. All four arrays share the length of
    ``token_ids``.

    Per-token streams are numpy arrays (int32 ids, bool mask, float32 values): a sample lives
    only in the orchestrator, and per-token Python lists would make its garbage collector walk
    every token. ``prepare_sample`` turns them into the ``MicroBatch`` wire format."""

    token_ids: np.ndarray
    mask: np.ndarray
    logprobs: np.ndarray
    temperatures: np.ndarray
    env_name: str
    ref_logprobs: np.ndarray | None = None  # reference-model logprobs (ref_kl component)

    mm_refs: MMRefs | None = None

    # mm_token_type_ids: token type ids per token [batch seq] (0=text, 1=image, 2=video)
    mm_token_type_ids: np.ndarray | None = None

    # Per-token component weight streams (full prompt+completion length),
    # stamped by the orchestrator from the env's algorithm. The training loss
    # is a sum of three components, each normalized by its own global token
    # count: rl (importance-weighted PG + KL), ce (masked NLL), and ref_kl
    # (reverse KL to a reference model as the PG signal). A weight scales that
    # component's per-token loss; 0.0 leaves the token out of the component
    # (mask and denominator). ``None`` means absent: no ce/ref_kl component,
    # and an rl weight of 1.0 on every trainable token — so the plain GRPO
    # wire stays as small as before.
    rl_weights: np.ndarray | None = None
    ce_weights: np.ndarray | None = None
    ref_kl_weights: np.ndarray | None = None

    # Per-token advantages (full prompt+completion length), the fourth stream:
    # the orchestrator broadcasts the rollout's scalar over the completion for
    # scalar algorithms. ``None`` means no rl credit assigned — legal only for
    # samples without live rl member tokens (the trainer raises otherwise).
    advantages: np.ndarray | None = None

    # Identity of the branch this sample was built from, so the trainer can key
    # its per-token annotations back to the rollout trace. ``None`` on synthetic
    # samples (e.g. fake data).
    trace_id: str | None = None
    branch_index: int | None = None
    staleness: np.ndarray | None = None
    # The branch's training arrays (routing rows, sampling mask, top-k head), kept by an
    # env worker; None when the branch has none.
    payload: PayloadSlice | None = None
    # Serialized KV-cache MutationProgram JSON for single-pass MVCC training (None if unmutated).
    mutation_program: str | None = None
    kv_unit_block_size: int | None = None


# Per-token streams of a MicroBatch and the dtype each travels as. The orchestrator holds them as
# numpy arrays and the batch encoder ships each as its raw bytes (`encode_array`); the trainer
# decodes them as memoryviews into the received frame and reads each with `np.frombuffer`.
MICRO_BATCH_DTYPES: dict[str, type[np.generic]] = {
    "input_ids": np.int32,
    "loss_mask": np.bool_,
    "advantages": np.float32,
    "inference_logprobs": np.float32,
    "position_ids": np.int32,
    "temperatures": np.float32,
    "ref_logprobs": np.float32,
    "mm_token_type_ids": np.int32,
    "rl_weights": np.float32,
    "ce_weights": np.float32,
    "ref_kl_weights": np.float32,
    "staleness": np.int16,
}


def encode_array(value: object) -> memoryview:
    """msgspec ``enc_hook``: a numpy array as its raw bytes."""
    if isinstance(value, np.ndarray):
        return np.ascontiguousarray(value).data
    raise NotImplementedError(f"cannot encode {type(value).__name__}")


# Orchestrator -> Trainer
class MicroBatch(msgspec.Struct, array_like=True, gc=False, omit_defaults=True):
    """A micro batch of data for training. Per-token streams are numpy arrays in the orchestrator
    and raw buffers on the wire (``MICRO_BATCH_DTYPES``)."""

    input_ids: memoryview
    loss_mask: memoryview
    advantages: memoryview
    inference_logprobs: memoryview
    position_ids: memoryview
    sequence_lengths: list[int]
    temperatures: memoryview  # Per-token temperatures used during generation
    env_names: list[str]  # One per sequence, parallel to ``sequence_lengths``
    seq_lens: list[int]
    ref_logprobs: memoryview | None = None
    routed_experts: RoutedExperts | None = None

    mm_refs: MMRefs | None = None
    # mm_token_type_ids: token type ids per token [batch seq] (0=text, 1=image, 2=video)
    mm_token_type_ids: memoryview | None = None

    # Per-token component weight streams (see TrainingSample). ``None`` means
    # absent: no ce/ref_kl component, rl weight 1.0 everywhere — packing
    # materializes a stream as soon as one packed sample carries it.
    rl_weights: memoryview | None = None
    ce_weights: memoryview | None = None
    ref_kl_weights: memoryview | None = None

    sampler_support: SamplerSupport | None = None

    # Per-sequence branch identity, parallel to ``sequence_lengths`` (see
    # TrainingSample.trace_id). ``""`` / ``-1`` mark an unknown sequence
    # (e.g. a dummy micro batch). ``None`` when no packed sample carried one.
    trace_ids: list[str] | None = None
    branch_indices: list[int] | None = None
    # Trailing padding tokens, folded into the last sequence's length by ``pad_micro_batch``.
    padding: int = 0
    staleness: memoryview | None = None
    # Per sequence, parallel to ``sequence_lengths``: the arrays an env worker kept for it
    # (None if it has none). The trainer fetches them into ``routed_experts`` and
    # ``sampler_support``; None if no sequence has arrays.
    payloads: list[PayloadSlice | None] | None = None
    # Per sequence, parallel to ``sequence_lengths``: serialized KV MutationProgram JSON strings.
    mutation_programs: list[str | None] | None = None
    kv_unit_block_size: int | None = None
