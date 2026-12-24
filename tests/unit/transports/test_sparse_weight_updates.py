"""Sparse weight updates between a trainer model and an engine model on one GPU, without ModelExpress in between."""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from torch import nn

pytestmark = pytest.mark.gpu
pytest.importorskip("modelexpress_rl")

from prime_rl.inference.sparse_reader import Refused  # noqa: E402

ROWS, COLS = 300, 512


class Trainer(nn.Module):
    """Trains in fp32 and sends bf16, except ``scale``."""

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(ROWS, COLS))
        self.other = nn.Parameter(torch.randn(ROWS, COLS, dtype=torch.bfloat16))
        self.norm = nn.Parameter(torch.randn(COLS))
        self.scale = nn.Parameter(torch.randn(COLS))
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
        self.scale = nn.Parameter(torch.zeros(COLS))
        self.bias = nn.Parameter(torch.zeros(ROWS))

    def load_weights(self, weights):
        for name, tensor in weights:
            if name == "weight":
                self.sliced.data.copy_(tensor[: self.rows].narrow(1, *self.cols))
            elif name == "other":
                self.packed.data[ROWS // 2 :].copy_(tensor[: ROWS // 2])
                self.packed.data[: ROWS // 2].copy_(tensor[ROWS // 2 :])
            elif name != "frozen":
                getattr(self, name).data.copy_(tensor)


class LocalMemory:
    """Reads the encoder's buffers in place of ``TrainerMemory``."""

    def __init__(self, encoder):
        self.encoder = encoder

    @contextmanager
    def open(self, version_uid):
        yield [part.memory for part in self.encoder.parts]

    def buffer(self, num_bytes, previous=None):
        return SimpleNamespace(memory=torch.empty(num_bytes, dtype=torch.uint8, pin_memory=True))

    def read(self, ranges):
        for memory, offset, target in ranges:
            target.copy_(memory[offset : offset + target.numel()])


def wire_weights(trainer):
    keep = trainer.keep_in_fp32_for_weight_transfer
    return [
        (name, tensor.detach().to(torch.float32 if keep(name) else torch.bfloat16))
        for name, tensor in trainer.state_dict().items()
    ]


def train(trainer, share=0.03):
    """Change about ``share`` of the elements of every tensor but the frozen one, a few of them to 0."""
    with torch.no_grad():
        for name, tensor in trainer.state_dict().items():
            if name != "frozen":
                changed = torch.rand_like(tensor, dtype=torch.float32) < share
                tensor[changed] = torch.randn_like(tensor)[changed] * (torch.rand_like(tensor)[changed] < 0.9)


def assert_same(trainer, engine):
    expected = Engine(engine.rows, engine.cols).cuda()
    expected.load_weights(wire_weights(trainer))
    for (name, live), wanted in zip(engine.named_parameters(), expected.parameters()):
        assert torch.equal(live.view(torch.uint8), wanted.view(torch.uint8)), name


@pytest.fixture
def connect(monkeypatch):
    def connect(trainer, engine):
        import prime_rl.inference.vllm.worker.sparse_weights as engine_side
        from prime_rl.transports.weights.sender.sparse_encoder import SparseEncoder

        encoder = SparseEncoder(trainer, is_master=True, max_changed=0.1)
        encoder.reset()
        # An engine learns the layout from the first version
        assert encoder.encode(0, 0)
        monkeypatch.setattr(engine_side, "TrainerMemory", lambda *args: LocalMemory(encoder))
        monkeypatch.setattr(engine_side, "get_tp_group", lambda: SimpleNamespace(world_size=1))
        return encoder, engine_side.SparseWeights(engine, "", torch.device("cuda", 0), "")

    torch.manual_seed(0)
    return connect


@pytest.fixture
def pair(connect):
    trainer, engine = Trainer().cuda(), Engine().cuda()
    engine.load_weights(wire_weights(trainer))
    return trainer, engine, *connect(trainer, engine)


@pytest.mark.parametrize("holds", ["checkpoint", "other weights", "a part"])
def test_the_first_version_only_compares_the_weights(connect, holds):
    trainer = Trainer().cuda()
    engine = (Engine() if holds == "a part" else Engine(ROWS, (0, COLS))).cuda()
    engine.load_weights(wire_weights(trainer))
    encoder, sparse = connect(trainer, engine)
    if holds == "other weights":
        engine.sliced.data.view(torch.int16)[7, 7] ^= 1
    assert encoder.encode(5, 5)
    if holds == "a part":
        # The checksum covers more than this engine holds
        with pytest.raises(Refused, match="cannot tell"):
            sparse.pull("", 5, None)
        return
    sparse.pull("", 5, None)
    if holds == "other weights":
        with pytest.raises(Refused, match="1 weights differ from the trainer's, such as weight"):
            sparse.apply()
        return
    sparse.apply()
    train(trainer)
    assert encoder.encode(6, 5)
    sparse.pull("", 6, 5)
    sparse.apply()
    assert_same(trainer, engine)


def test_engine_holds_the_trainers_bits_after_every_step(pair):
    trainer, engine, encoder, sparse = pair
    for version in range(1, 5):
        # Also a step without changes
        train(trainer, share=0 if version == 3 else 0.03)
        assert encoder.encode(version, version - 1)
        sparse.pull("", version, version - 1)
        sparse.apply()
        assert_same(trainer, engine)


def test_an_engine_that_missed_a_version_refuses_the_next(pair):
    trainer, _, encoder, sparse = pair
    for version in (1, 2):
        train(trainer)
        assert encoder.encode(version, version - 1)
    with pytest.raises(Refused, match="holds v0"):
        sparse.pull("", 2, 0)


@pytest.mark.parametrize("damage", ["header", "index", "offsets", "values", "cut short"])
def test_damaged_changes_are_noticed_before_the_weights_change(pair, damage):
    trainer, engine, encoder, sparse = pair
    train(trainer)
    assert encoder.encode(1, 0)
    part = max(encoder.parts, key=lambda part: part.num_changes)
    header, before = part.buffer.header, part.memory.clone()
    train(trainer)
    assert encoder.encode(2, 1)
    if damage == "cut short":
        # The second half of the values is still the last version's
        half = header.values_at + part.num_changes
        part.memory[half:] = before[half:]
    else:
        # In the header, a bit of the number of changes
        start = {"header": 32, "index": header.index_at, "offsets": header.offsets_at, "values": header.values_at}
        part.memory[start[damage]] ^= 1
    held = [param.clone() for param in engine.parameters()]
    with pytest.raises((Refused, ValueError), match="checksum"):
        sparse.pull("", 2, 1)
    assert all(torch.equal(param, before) for param, before in zip(engine.parameters(), held))


def test_more_changes_than_fit_are_reported_and_a_reset_starts_over(pair):
    trainer, engine, encoder, sparse = pair
    train(trainer, share=0.5)
    assert not encoder.encode(1, 0)
    engine.load_weights(wire_weights(trainer))
    encoder.reset()
    train(trainer)
    assert encoder.encode(2, 1)
    sparse.pull("", 2, 1)
    sparse.apply()
    assert_same(trainer, engine)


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
