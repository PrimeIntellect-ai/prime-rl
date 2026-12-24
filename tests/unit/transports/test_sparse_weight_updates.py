"""Sparse weight updates between a trainer model and an engine model on one GPU, without ModelExpress in between."""

import ctypes
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from torch import nn

pytestmark = pytest.mark.gpu
pytest.importorskip("modelexpress_rl")

from prime_rl.inference.sparse_reader import RemotePart  # noqa: E402

ROWS, COLS = 300, 512
# More fp32 values than any buffer has room for at least
SCALES = 8192


class Trainer(nn.Module):
    """Trains in fp32 and sends bf16, except ``scale``."""

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(ROWS, COLS))
        self.other = nn.Parameter(torch.randn(ROWS, COLS, dtype=torch.bfloat16))
        self.norm = nn.Parameter(torch.randn(COLS))
        self.scale = nn.Parameter(torch.randn(SCALES))
        self.frozen = nn.Parameter(torch.randn(4), requires_grad=False)
        self.register_buffer("bias", torch.randn(ROWS))

    @staticmethod
    def keep_in_fp32_for_weight_transfer(name):
        return name == "scale"


class Engine(nn.Module):
    """Holds only some rows and columns of ``weight``, packs ``other`` in two halves the other way around, and keeps
    ``bias`` in fp32."""

    def __init__(self, rows=100, cols=(100, 200)):
        super().__init__()
        self.rows, self.cols = rows, cols
        self.sliced = nn.Parameter(torch.zeros(rows, cols[1], dtype=torch.bfloat16))
        self.packed = nn.Parameter(torch.zeros(ROWS, COLS, dtype=torch.bfloat16))
        self.norm = nn.Parameter(torch.zeros(COLS, dtype=torch.bfloat16))
        self.scale = nn.Parameter(torch.zeros(SCALES))
        self.frozen = nn.Parameter(torch.zeros(4, dtype=torch.bfloat16))
        self.bias = nn.Parameter(torch.zeros(ROWS))

    def load_weights(self, weights):
        for name, tensor in weights:
            if name == "weight":
                self.sliced.data.copy_(tensor[: self.rows].narrow(1, *self.cols))
            elif name == "other":
                self.packed.data[ROWS // 2 :].copy_(tensor[: ROWS // 2])
                self.packed.data[: ROWS // 2].copy_(tensor[ROWS // 2 :])
            else:
                getattr(self, name).data.copy_(tensor)


class LocalMemory:
    """Reads the encoder's memory in place of ``TrainerMemory``."""

    def __init__(self, encoder):
        self.encoder = encoder
        self.full_reads = 0
        self.before_wait = lambda: None

    @contextmanager
    def open(self, version_uid):
        yield [RemotePart("", part.memory.data_ptr(), part.previous.data_ptr(), 0) for part in self.encoder.parts]

    def renew(self):
        pass

    def buffer(self, num_bytes):
        self.full_reads += 1
        return SimpleNamespace(memory=torch.empty(num_bytes, dtype=torch.uint8, pin_memory=True))

    def larger(self, buffer, num_bytes):
        return SimpleNamespace(memory=torch.empty(num_bytes, dtype=torch.uint8, pin_memory=True))

    def post(self, ranges):
        return ranges

    def wait(self, posted):
        self.before_wait()
        self.read(posted)

    def read(self, ranges):
        for _, _, address, target in ranges:
            ctypes.memmove(target.data_ptr(), address, target.numel())


def wire_weights(trainer):
    keep = trainer.keep_in_fp32_for_weight_transfer
    return [
        (name, tensor.detach().to(torch.float32 if keep(name) else torch.bfloat16))
        for name, tensor in trainer.state_dict().items()
    ]


def train(trainer, share=0.03):
    """Change about ``share`` of the elements of every tensor but the frozen one, a few of them to 0, and all fp32
    values that are sent."""
    with torch.no_grad():
        for name, tensor in trainer.state_dict().items():
            if name != "frozen":
                changed = torch.rand_like(tensor, dtype=torch.float32) < (1 if name == "scale" and share else share)
                tensor[changed] = torch.randn_like(tensor)[changed] * (torch.rand_like(tensor)[changed] < 0.9)


def assert_same(trainer, engine):
    expected = Engine(engine.rows, engine.cols).cuda()
    expected.load_weights(wire_weights(trainer))
    for (name, live), wanted in zip(engine.named_parameters(), expected.parameters()):
        assert torch.equal(live.view(torch.uint8), wanted.view(torch.uint8)), name


def send(encoder, version, base_version):
    encoder.count()
    fits = all(part.fill <= 1 for part in encoder.parts)
    encoder.write(version, base_version if fits else version)


@pytest.fixture
def connect(monkeypatch):
    def connect(trainer, engine):
        import prime_rl.inference.vllm.worker.sparse_weights as engine_side
        from prime_rl.transports.weights.sender.sparse_encoder import SparseEncoder

        encoder = SparseEncoder(trainer, is_master=True, buffer_fraction=0.1)
        send(encoder, 0, 0)
        monkeypatch.setattr(engine_side, "TrainerMemory", lambda *args: LocalMemory(encoder))
        monkeypatch.setattr(engine_side, "get_tp_group", lambda: SimpleNamespace(world_size=1))
        return encoder, engine_side.SparseWeights(engine, "", torch.device("cuda", 0), "")

    torch.manual_seed(0)
    return connect


@pytest.fixture
def pair(connect):
    """An engine that holds v0, and read all weights for it, as it holds only a part of a tensor."""
    trainer, engine = Trainer().cuda(), Engine().cuda()
    encoder, sparse = connect(trainer, engine)
    sparse.pull("", 0)
    sparse.apply()
    assert_same(trainer, engine)
    sparse.reader._weights_buffers.clear()
    sparse.reader.memory.full_reads = 0
    return trainer, engine, encoder, sparse


@pytest.mark.parametrize("holds", ["checkpoint", "other weights", "part of a tensor"])
def test_an_engine_that_loaded_the_checkpoint_reads_no_weights(connect, holds):
    """Unless a checksum is wrong, or cannot tell because no worker holds all of the tensor."""
    trainer = Trainer().cuda()
    engine = (Engine() if holds == "part of a tensor" else Engine(ROWS, (0, COLS))).cuda()
    engine.load_weights(wire_weights(trainer))
    encoder, sparse = connect(trainer, engine)
    if holds == "other weights":
        engine.sliced.data.view(torch.int16)[7, 7] ^= 1
    send(encoder, 5, 5)
    sparse.pull("", 5)
    sparse.apply()
    assert_same(trainer, engine)
    assert bool(sparse.reader.memory.full_reads) == (holds != "checkpoint")


def test_an_engine_that_would_keep_an_old_weight_is_refused(connect):
    engine = Engine().cuda()
    engine.other_scale = nn.Parameter(torch.zeros(4, device="cuda"))
    with pytest.raises(NotImplementedError, match="1 of the engine's weights: other_scale"):
        connect(Trainer().cuda(), engine)


def test_engine_holds_the_trainers_bits_after_every_step(pair):
    trainer, engine, encoder, sparse = pair
    for version in range(1, 5):
        # Also a step without changes
        train(trainer, share=0 if version == 3 else 0.03)
        send(encoder, version, version - 1)
        sparse.pull("", version)
        sparse.apply()
        assert_same(trainer, engine)
    assert not sparse.reader.memory.full_reads


@pytest.mark.parametrize("reason", ["missed a version", "too many changes", "damaged changes"])
def test_an_engine_that_cannot_use_the_changes_reads_all_weights(pair, reason):
    trainer, engine, encoder, sparse = pair
    if reason == "missed a version":
        train(trainer)
        send(encoder, 1, 0)
    train(trainer, share=0.5 if reason == "too many changes" else 0.03)
    encoder.count()
    assert any(part.fill > 1 for part in encoder.parts) == (reason == "too many changes")
    encoder.write(2, {"missed a version": 1, "too many changes": 2, "damaged changes": 0}[reason])
    if reason == "damaged changes":
        part = max(encoder.parts, key=lambda part: part.num_changes)
        part.memory[part.buffer.header.values_at] ^= 1
    held = [param.clone() for param in engine.parameters()]
    sparse.pull("", 2)
    assert all(torch.equal(param, before) for param, before in zip(engine.parameters(), held))
    sparse.apply()
    assert_same(trainer, engine)
    assert sparse.reader.memory.full_reads
    train(trainer)
    send(encoder, 3, 2)
    sparse.pull("", 3)
    sparse.apply()
    assert_same(trainer, engine)


@pytest.mark.parametrize("torn_reads", [1, 3])
def test_weights_that_change_during_a_read_are_read_again_and_never_served(pair, torn_reads):
    trainer, engine, encoder, sparse = pair
    train(trainer, share=0.5)
    send(encoder, 1, 1)
    sparse.pull("", 1)
    part = next(part for part in encoder.parts if part.layout.pieces[0].name == "other")
    right, is_torn = part.previous.clone(), iter([True] * torn_reads + [False])

    def trainer_writes():
        part.previous.copy_(right)
        part.previous[0] ^= next(is_torn)

    sparse.reader.memory.before_wait = trainer_writes
    if torn_reads == 3:
        with pytest.raises(
            RuntimeError, match="After reading all weights of v1 3 times, 1 weights differ .* such as other"
        ):
            sparse.apply()
        assert sparse.held_version is None
    else:
        sparse.apply()
        assert_same(trainer, engine)


@pytest.mark.parametrize("damage", ["header", "index"])
def test_a_damaged_index_is_noticed_before_the_weights_change(pair, damage):
    trainer, engine, encoder, sparse = pair
    train(trainer)
    send(encoder, 1, 0)
    part = max(encoder.parts, key=lambda part: part.num_changes)
    # In the header, a bit of the number of changes
    part.memory[{"header": 32, "index": part.buffer.header.index_at}[damage]] ^= 1
    held = [param.clone() for param in engine.parameters()]
    with pytest.raises((RuntimeError, ValueError), match="checksum"):
        sparse.pull("", 1)
    assert all(torch.equal(param, before) for param, before in zip(engine.parameters(), held))


@pytest.mark.parametrize("backend", ["FLASHINFER_TRTLLM", "FLASHINFER_CUTLASS", "FLASHINFER_CUTEDSL", "TRITON"])
def test_changes_find_the_experts_that_vllm_rearranged(backend):
    from vllm.model_executor.layers.fused_moe.oracle.unquantized import (
        UnquantizedMoeBackend,
        convert_to_unquantized_kernel_format,
    )

    from prime_rl.inference.vllm.worker.sparse_weights import Write, expert_arrangements

    config = SimpleNamespace(is_act_and_mul=True, activation=None)
    config.intermediate_size_per_partition = config.intermediate_size_per_partition_unpadded = 256
    backend, shapes = UnquantizedMoeBackend[backend], [(512, 384), (384, 256)]
    weights = [torch.randn(3, *shape, dtype=torch.bfloat16, device="cuda") for shape in shapes]
    live = convert_to_unquantized_kernel_format(backend, config, *(weight.clone() for weight in weights))
    arrangements = expert_arrangements(backend, config, shapes, "cuda")
    for weight, kept, arrangement, (_, cols) in zip(weights, live, arrangements, shapes):
        # Rows 10 to 29 and columns 100 to 199 of the last expert
        start = 2 * weight[0].numel() + 10 * cols + 100
        write = arrangement.move(Write(0, 20, 0, 100, 0, start, cols, 1))
        rows = arrangement.places[10:30].long()[:, None]
        columns = torch.arange(100, device="cuda") + write.first_col
        places = write.offset + rows * write.row_stride + columns // write.block * write.block_stride
        assert torch.equal(kept.flatten()[places + columns % write.block], weight[2, 10:30, 100:200])
