"""Sparse weight updates between a trainer model and an engine model on one GPU, without ModelExpress in between."""

import ctypes
import math
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import partial
from threading import Barrier, get_ident
from types import SimpleNamespace
from unittest.mock import Mock

import grpc
import pytest
import torch
from torch import nn

pytestmark = pytest.mark.gpu
pytest.importorskip("modelexpress_rl")

from prime_rl.inference.sparse_weights import reader as sparse_reader  # noqa: E402
from prime_rl.inference.sparse_weights.reader import RemotePart, TrainerMemory  # noqa: E402
from prime_rl.utils.sparse_weights import FP8_BLOCKS, MXFP8, SCALE_BLOCKS  # noqa: E402

ROWS, COLS = 300, 512
# More fp32 values than any buffer has room for at least
SCALES = 8192


class Trainer(nn.Module):
    """Trains in fp32 and sends bf16, except ``scale`` and ``gain``."""

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(ROWS, COLS))
        self.other = nn.Parameter(torch.randn(ROWS, COLS, dtype=torch.bfloat16))
        self.norm = nn.Parameter(torch.randn(COLS))
        self.scale = nn.Parameter(torch.randn(SCALES))
        self.gain = nn.Parameter(torch.ones(COLS))
        self.frozen = nn.Parameter(torch.randn(4), requires_grad=False)
        self.register_buffer("bias", torch.randn(ROWS))
        self.register_buffer("table", torch.arange(9))

    @staticmethod
    def keep_in_fp32_for_weight_transfer(name):
        return name in ("scale", "gain")


class Engine(nn.Module):
    """Holds only some rows and columns of ``weight``, packs ``other`` in two halves the other way around, and keeps
    ``bias`` in fp32 and in more dimensions, but ``gain`` in bf16 and ``table`` in int32."""

    def __init__(self, rows=100, cols=(100, 200)):
        super().__init__()
        self.rows, self.cols = rows, cols
        self.sliced = nn.Parameter(torch.zeros(rows, cols[1], dtype=torch.bfloat16))
        self.packed = nn.Parameter(torch.zeros(ROWS, COLS, dtype=torch.bfloat16))
        self.norm = nn.Parameter(torch.zeros(COLS, dtype=torch.bfloat16))
        self.scale = nn.Parameter(torch.zeros(SCALES))
        self.gain = nn.Parameter(torch.zeros(COLS, dtype=torch.bfloat16))
        self.frozen = nn.Parameter(torch.zeros(6, dtype=torch.bfloat16))
        self.bias = nn.Parameter(torch.zeros(1, 1, ROWS, 1))
        self.table = nn.Parameter(torch.zeros(9, dtype=torch.int32), requires_grad=False)

    def process_weights_after_loading(self):
        self.shifted_norm = self.norm + 1

    def load_weights(self, weights):
        for name, tensor in weights:
            if name == "weight":
                self.sliced.data.copy_(tensor[: self.rows].narrow(1, *self.cols))
            elif name == "other":
                self.packed.data[ROWS // 2 :].copy_(tensor[: ROWS // 2])
                self.packed.data[: ROWS // 2] = tensor[ROWS // 2 :]
            elif name == "frozen":
                self.frozen.data[:4].copy_(tensor)
                self.frozen.data[4:].fill_(0)
            else:
                param = getattr(self, name)
                param.data.copy_(tensor.to(param.device).view_as(param))


class LocalMemory:
    """Reads the encoder's memory in place of ``TrainerMemory``."""

    def __init__(self, encoder):
        self.encoder = encoder
        self.full_reads = 0
        self.before_wait = lambda: None

    @contextmanager
    def open(self, version_uid):
        yield [RemotePart("", part.memory.data_ptr(), part.previous.data_ptr(), 0) for part in self.encoder.parts]

    def is_from_trainer_of(self, version_uid):
        return True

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
        (name, tensor.detach().to(torch.float32 if keep(name) else torch.bfloat16) if name != "table" else tensor)
        for name, tensor in trainer.state_dict().items()
    ]


def train(trainer, share=0.03):
    """Change about ``share`` of the elements of every tensor but the frozen ones, a few of them to 0, and all fp32
    values that are sent."""
    with torch.no_grad():
        for name, tensor in trainer.state_dict().items():
            if name not in ("frozen", "table"):
                changed = torch.rand_like(tensor, dtype=torch.float32) < (1 if name == "scale" and share else share)
                tensor[changed] = torch.randn_like(tensor)[changed] * (torch.rand_like(tensor)[changed] < 0.9)


def assert_same(trainer, engine):
    expected = Engine(engine.rows, engine.cols).cuda()
    expected.load_weights(wire_weights(trainer))
    assert torch.equal(engine.shifted_norm, expected.norm + 1)
    for (name, live), wanted in zip(engine.named_parameters(), expected.parameters()):
        assert torch.equal(live.view(torch.uint8), wanted.view(torch.uint8)), name


def send(encoder, version, base_version):
    encoder.count()
    fits = all(part.fill <= 1 for part in encoder.parts)
    encoder.write(version, base_version if fits else version)


def set_workers(monkeypatch, count):
    import prime_rl.inference.vllm.worker.sparse_weights as engine_side

    group = SimpleNamespace(size=lambda: count)
    for name in ("get_tp_group", "get_world_group"):
        monkeypatch.setattr(engine_side, name, lambda: SimpleNamespace(device_group=group, cpu_group=group))


def join(encoder, engine):
    from prime_rl.inference.sparse_weights.reader import SparseReader
    from prime_rl.inference.vllm.worker.sparse_weights import sparse_updater

    return sparse_updater(engine, SparseReader(LocalMemory(encoder), ""), torch.device("cuda", 0))


def ask_formats(tensors, *engines):
    """What the engines answer the trainer."""
    from prime_rl.inference.vllm.worker.modelexpress import ModelExpressWeightUpdateWorker

    workers = [
        SimpleNamespace(model_runner=SimpleNamespace(get_model=lambda engine=engine: engine)) for engine in engines
    ]
    answers = [ModelExpressWeightUpdateWorker.weight_formats(worker, tensors) for worker in workers]
    held = set().union(*answers)
    return {name: [answer[name] for answer in answers if name in answer] for name in tensors if name in held}


@pytest.fixture
def connect(monkeypatch):
    def connect(trainer, *engines):
        from prime_rl.transports.weights.sender.sparse_encoder import SparseEncoder

        encoder = SparseEncoder(trainer, True, 0.1, lambda tensors: ask_formats(tensors, *engines))
        send(encoder, 0, 0)
        return encoder, *(join(encoder, engine) for engine in engines)

    set_workers(monkeypatch, 1)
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


@pytest.mark.parametrize("holds", ["checkpoint", "other weights", "part of a tensor", "rounded weights"])
def test_an_engine_that_loaded_the_checkpoint_reads_no_weights(connect, holds):
    """Unless a checksum is wrong, or cannot tell because no worker holds all of the tensor. Then only once."""
    trainer = Trainer().cuda()
    if holds == "rounded weights":
        nn.init.normal_(trainer.gain)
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
    sparse.reader._weights_buffers.clear()
    sparse.reader.memory.full_reads = 0
    train(trainer)
    send(encoder, 6, 5)
    sparse.pull("", 6)
    sparse.apply()
    assert_same(trainer, engine)
    assert not sparse.reader.memory.full_reads


def test_changes_are_the_same_wherever_the_last_version_comes_from(connect, monkeypatch):
    """From a snapshot on the GPU, also if a forward pass changed a buffer before it, or in chunks from host memory."""
    import prime_rl.transports.weights.sender.sparse_encoder as sender_side

    trainer = Trainer().cuda()
    snapshots = connect(trainer, Engine().cuda())[0]
    whole = connect(trainer, Engine().cuda())[0]
    monkeypatch.setattr(sender_side, "CHUNK_BYTES", 1 << 16)
    chunks = connect(trainer, Engine().cuda())[0]
    for version in range(1, 5):
        trainer.bias[version] += 1
        snapshots.snapshot()
        # The first optimizer step shows how much memory there is
        assert all((part.old is not None) == (version > 1) for part in snapshots.parts)
        train(trainer)
        for encoder in (snapshots, whole, chunks):
            send(encoder, version, version - 1)
        for wanted, *parts in zip(whole.parts, snapshots.parts, chunks.parts):
            for part in parts:
                assert torch.equal(part.memory, wanted.memory)
                assert torch.equal(part.previous, wanted.previous)
        assert whole.parts[0].num_changes


def test_an_engine_that_would_keep_an_old_weight_is_refused(connect):
    engine = Engine().cuda()
    engine.other_scale = nn.Parameter(torch.zeros(4, device="cuda"))
    with pytest.raises(NotImplementedError, match="1 of the engine's weights: other_scale"):
        connect(Trainer().cuda(), engine)


def scales(engine, load, weights):
    load(weights)
    engine.scale.data.mul_(2)


def computes(engine, load, weights, seen=set()):
    """The computed tensor may get the address of a placeholder that is gone, and could pass for a copy of it."""
    for name, tensor in weights:
        if name == "gain":
            computed = [tensor.flip(0) for _ in range(100)]
            tensor = next((x for x in computed if x.untyped_storage()._cdata in seen), computed[0])
        seen.add(tensor.untyped_storage()._cdata)
        load([(name, tensor)])


@pytest.mark.parametrize("does_more", [scales, computes])
def test_a_loader_that_does_more_than_copy_runs_after_every_update(connect, does_more):
    trainer, engine, expected = Trainer().cuda(), Engine().cuda(), Engine().cuda()
    for model in (engine, expected):
        model.load_weights = partial(does_more, model, model.load_weights)
        # As with the convolutions of Nemotron-H: a buffer that shares a parameter's memory
        model.register_buffer("packed_view", model.packed.view(1, ROWS, COLS))
    encoder, sparse = connect(trainer, engine)
    for version in range(3):
        if version:
            train(trainer)
            send(encoder, version, version - 1)
        sparse.pull("", version)
        sparse.apply()
        expected.load_weights(wire_weights(trainer))
        for (name, live), wanted in zip(engine.named_parameters(), expected.parameters()):
            assert torch.equal(live.view(torch.uint8), wanted.view(torch.uint8)), name
        if version == 0:
            # It does not have the values from before the loader computed its own
            assert sparse.reader.memory.full_reads
            sparse.reader.memory.full_reads = 0
    assert not sparse.reader.memory.full_reads


def test_a_table_in_host_memory_takes_updates(connect):
    """Its loader may first copy the checkpoint's tensor to host memory, as with the n-gram tables of Qwen3.8."""
    trainer, engine = Trainer().cuda(), Engine().cuda()
    engine.packed.data = engine.packed.data.cpu().pin_memory()
    load = engine.load_weights

    def staged(weights):
        for name, tensor in weights:
            yield name, torch.empty_like(tensor, device="cpu").copy_(tensor) if name == "other" else tensor

    engine.load_weights = lambda weights: load(staged(weights))
    encoder, sparse = connect(trainer, engine)
    for version in range(3):
        if version:
            train(trainer)
            send(encoder, version, version - 1)
        sparse.pull("", version)
        sparse.apply()
        engine.packed.data, table = engine.packed.data.cuda(), engine.packed.data
        assert_same(trainer, engine)
        engine.packed.data = table
    assert not any(name.startswith("checkpoint.") for name in sparse.weights.param_names)


def test_a_loader_that_computes_large_weights_is_refused(connect, monkeypatch):
    monkeypatch.setattr("prime_rl.inference.vllm.worker.sparse_weights.MAX_COMPUTED_BYTES", 100)
    engine = Engine().cuda()
    engine.load_weights = partial(computes, engine, engine.load_weights)
    with pytest.raises(NotImplementedError, match="more than copy blocks of gain into gain"):
        connect(Trainer().cuda(), engine)


EXPERTS, OUTPUTS, INPUTS = 6, 96, 192


class ExpertTrainer(nn.Module):
    """Keeps apart what its checkpoint has in one tensor: one after the other, or in turns by row or by column."""

    def __init__(self):
        super().__init__()
        for name in ("joined", "rows", "columns"):
            for part in ("gate", "up"):
                weight = torch.randn(EXPERTS, OUTPUTS, INPUTS, dtype=torch.bfloat16)
                self.register_parameter(f"{name}_{part}", nn.Parameter(weight))
        self.down = nn.Parameter(torch.randn(EXPERTS, INPUTS, OUTPUTS, dtype=torch.bfloat16))


def to_checkpoint(_, tensors):
    def pair(name):
        return tensors[f"{name}_gate"], tensors[f"{name}_up"]

    return {
        "joined": torch.cat(pair("joined"), 1),
        "rows": torch.stack(pair("rows"), 2).flatten(1, 2),
        "columns": torch.stack([weight.mT for weight in pair("columns")], -1).flatten(-2),
        "down": tensors["down"].mT,
    }


class ExpertEngine(nn.Module):
    """Holds some of the experts, always as gate, then up, and copies them one by one."""

    def __init__(self, order=(4, 1, 3, 2)):
        super().__init__()
        self.order = order
        for name in ("joined", "rows", "columns"):
            weight = torch.zeros(len(order), 2 * OUTPUTS, INPUTS, dtype=torch.bfloat16)
            self.register_parameter(name, nn.Parameter(weight))
        self.down = nn.Parameter(torch.zeros(len(order), INPUTS, OUTPUTS, dtype=torch.bfloat16))

    def load_weights(self, weights):
        for name, tensor in weights:
            for at, expert in enumerate(self.order):
                source, target = tensor[expert], getattr(self, name).data[at]
                if name in ("columns", "down"):
                    source = source.mT.contiguous()
                if name == "rows":
                    target[:OUTPUTS].copy_(source[0::2])
                    target[OUTPUTS:].copy_(source[1::2])
                elif name == "columns":
                    target[:OUTPUTS].copy_(source[0::2])
                    target[OUTPUTS:].copy_(source[1::2])
                else:
                    target.copy_(source)


def test_experts_that_the_checkpoint_fuses_or_transposes(connect, monkeypatch):
    import prime_rl.transports.weights.sender.sparse_encoder as encoder_side

    monkeypatch.setattr(encoder_side, "convert_state_dict_to_hf", to_checkpoint)
    trainer, engine, expected = ExpertTrainer().cuda(), ExpertEngine().cuda(), ExpertEngine().cuda()
    encoder, sparse = connect(trainer, engine)
    for version in range(3):
        if version:
            train(trainer)
            send(encoder, version, version - 1)
        sparse.pull("", version)
        sparse.apply()
        expected.load_weights(to_checkpoint(None, trainer.state_dict()).items())
        for (name, live), wanted in zip(engine.named_parameters(), expected.parameters()):
            assert torch.equal(live.view(torch.uint8), wanted.view(torch.uint8)), name
        if version == 0:
            sparse.reader.memory.full_reads = 0
    assert not sparse.reader.memory.full_reads


def test_fused_weights_go_out_in_mxfp8_as_vllm_rounds_them(monkeypatch):
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import mxfp8_e4m3_quantize

    import prime_rl.transports.weights.sender.sparse_encoder as encoder_side

    monkeypatch.setattr(encoder_side, "convert_state_dict_to_hf", to_checkpoint)
    trainer = ExpertTrainer().cuda()
    encoder = encoder_side.SparseEncoder(trainer, True, 0.1, lambda tensors: dict.fromkeys(tensors, ["mxfp8"]))
    for version in range(2):
        train(trainer)
        send(encoder, version, max(version - 1, 0))
        sent = {
            piece.name: part.previous[int(at) * part.itemsize :][: piece.count * part.itemsize]
            for part in encoder.parts
            for piece, at in zip(part.layout.pieces, part.places)
        }
        for name, weight in to_checkpoint(None, trainer.state_dict()).items():
            values, scales = mxfp8_e4m3_quantize(weight.flatten(0, 1).contiguous())
            values = without_signs_of_zeros(values.contiguous())
            for kind, wanted in (("mxfp8", values), ("mxfp8_scale", scales)):
                assert torch.equal(sent[f"{name}:{kind}"].cuda(), wanted.contiguous().view(torch.uint8).flatten()), name


def link(monkeypatch, group):
    """Make the workers one engine, each in a thread of its own."""
    barrier, sent = Barrier(2, timeout=30), []

    def all_reduce(values, group):
        sent.append(values.clone())
        barrier.wait()
        values.copy_(sum(sent[-2:]))
        barrier.wait()

    for sparse in group:
        sparse.engine.group = SimpleNamespace(size=lambda: 2)
    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)


@pytest.mark.parametrize("wrong_writes", [0, 1, 4])
def test_workers_that_hold_other_experts_of_one_tensor_compare_it_together(connect, monkeypatch, wrong_writes):
    import prime_rl.transports.weights.sender.sparse_encoder as encoder_side

    monkeypatch.setattr(encoder_side, "convert_state_dict_to_hf", to_checkpoint)
    trainer, engines = ExpertTrainer().cuda(), [ExpertEngine(order).cuda() for order in ((0, 1, 2), (3, 4, 5))]
    for engine in engines:
        engine.load_weights(to_checkpoint(None, trainer.state_dict()).items())
    encoder, first = connect(trainer, engines[0])
    group = [first, join(encoder, engines[1])]
    link(monkeypatch, group)
    # The first two write no changes, and all weights for the copy of ``columns`` that this engine starts without
    write, is_wrong = first.weights.write, iter([False] + [True] * wrong_writes + [False])

    def write_wrong(pages):
        write(pages)
        engines[0].down.data[0, 0, 0] += next(is_wrong)

    monkeypatch.setattr(first.weights, "write", write_wrong)

    def update(sparse):
        sparse.pull("", 0)
        sparse.apply()

    with ThreadPoolExecutor(2) as threads:
        updates = [threads.submit(update, sparse) for sparse in group]
    if wrong_writes == 4:
        for done in updates:
            with pytest.raises(RuntimeError, match="3 times, 1 weights of the engine differ .* such as down"):
                done.result()
        return
    for done, engine in zip(updates, engines):
        done.result()
        assert torch.equal(engine.down, trainer.down[list(engine.order)])
    assert not list(is_wrong)


@pytest.mark.parametrize("fails", ["request", "write", "post-load hook"])
def test_a_failure_of_one_worker_fails_the_update_on_all(connect, monkeypatch, fails):
    """No worker of a tensor-parallel group may wait for one that raised."""
    from prime_rl.inference.vllm.worker.modelexpress import ModelExpressWeightUpdateWorker

    trainer, engines = Trainer().cuda(), [Engine(ROWS, (0, COLS)).cuda() for _ in range(2)]
    group = [connect(trainer, engine)[1] for engine in engines]
    owner, name = {
        "request": (group[0].reader.memory, "is_from_trainer_of"),
        "write": (group[0].weights, "write"),
        "post-load hook": (engines[0], "process_weights_after_loading"),
    }[fails]
    setattr(owner, name, Mock(side_effect=ConnectionError("no answer")))
    set_workers(monkeypatch, 2)
    link(monkeypatch, group)
    for sparse in group:
        sparse.shards.group = sparse.engine.group

    def update(sparse):
        worker = SimpleNamespace(device=sparse.device, _sparse=sparse)
        ModelExpressWeightUpdateWorker.start_sparse_pull(worker, "", "", 0)
        sparse._pull.result()
        ModelExpressWeightUpdateWorker.apply_sparse_weights(worker)

    with ThreadPoolExecutor(2) as threads:
        failed, other = [threads.submit(update, sparse) for sparse in group]
    assert isinstance(failed.exception(), ConnectionError)
    with pytest.raises(RuntimeError, match="Another worker of the engine failed"):
        other.result()


def test_a_slow_read_keeps_its_lease_and_its_error(monkeypatch):
    monkeypatch.setattr(sparse_reader, "LEASE_S", 1)
    service = Mock()
    service.GetWeightVersion.return_value.version.model_name = "model"
    service.RegisterVersionLease.return_value.lease.lease_id = "lease"
    service.DeleteVersionLease.side_effect = grpc.RpcError("the server is gone")
    shards = [SimpleNamespace(logical_shard_id=name) for name in ("b", "a")]
    service.ListWeightVersionShards.return_value.shards = shards
    memory = object.__new__(TrainerMemory)
    memory._service, memory._worker_id = service, "engine"
    memory._buffers_of = lambda shard: {shard.logical_shard_id: None}

    with pytest.raises(ValueError, match="the read failed"), memory.buffers("version") as buffers:
        assert list(buffers) == ["a", "b"]
        time.sleep(0.7)
        assert service.RegisterVersionLease.call_count >= 3
        raise ValueError("the read failed")
    service.DeleteVersionLease.assert_called_once()


def test_updates_that_grow_reuse_gpu_memory():
    from prime_rl.inference.sparse_weights.updater import gpu_memory

    torch.cuda.empty_cache()
    before = torch.cuda.memory_reserved()
    for num_mb in range(33, 64):
        assert gpu_memory(num_mb << 20, torch.device("cuda", 0)).numel() == num_mb << 20
    assert torch.cuda.memory_reserved() - before <= 64 << 20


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


def test_an_engine_that_missed_versions_catches_up_from_the_log(pair):
    trainer, engine, encoder, sparse = pair
    for version in range(1, 8):
        train(trainer)
        send(encoder, version, version - 1)
        if version in (1, 3, 5, 7):
            sparse.pull("", version)
            sparse.apply()
            assert_same(trainer, engine)
    assert not sparse.reader.memory.full_reads


def test_a_copy_of_an_engine_that_was_updated_meanwhile_catches_up_from_the_log(connect):
    """It has weights of several versions then, and does not know which."""
    trainer, source, copy = Trainer().cuda(), *(Engine(ROWS, (0, COLS)).cuda() for _ in range(2))
    source.load_weights(wire_weights(trainer))
    encoder, sparse = connect(trainer, source)
    sparse.pull("", 0)
    sparse.apply()
    with torch.no_grad():
        for version, (param, live) in enumerate(zip(copy.parameters(), source.parameters()), start=1):
            param.copy_(live)
            if version < 4:
                train(trainer)
                send(encoder, version, version - 1)
                sparse.pull("", version)
                sparse.apply()
    joined = join(encoder, copy)
    joined.pull("", 3)
    joined.apply()
    assert_same(trainer, copy)
    assert not joined.reader.memory.full_reads


@pytest.mark.parametrize("reason", ["fell behind the log", "too many changes", "damaged changes"])
def test_an_engine_that_cannot_use_the_changes_reads_all_weights(pair, reason):
    trainer, engine, encoder, sparse = pair
    if reason == "fell behind the log":
        for version in range(-5, 2):
            train(trainer)
            send(encoder, version + 10, version + 9)
    train(trainer, share=0.5 if reason == "too many changes" else 0.03)
    encoder.count()
    assert any(part.fill > 1 for part in encoder.parts) == (reason == "too many changes")
    encoder.write(12, {"fell behind the log": 11, "too many changes": 12, "damaged changes": 0}[reason])
    if reason == "damaged changes":
        part = max(encoder.parts, key=lambda part: part.num_changes)
        header = part.buffer.header
        part.memory[header.changes_at(header.updates[-1])[1]] ^= 1
    held = [param.clone() for param in engine.parameters()]
    sparse.pull("", 12)
    assert all(torch.equal(param, before) for param, before in zip(engine.parameters(), held))
    sparse.apply()
    assert_same(trainer, engine)
    assert sparse.reader.memory.full_reads
    train(trainer)
    send(encoder, 13, 12)
    sparse.pull("", 13)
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
    # In the header, a bit of the number of updates
    part.memory[{"header": 72, "index": part.buffer.header.updates[-1].index_at}[damage]] ^= 1
    held = [param.clone() for param in engine.parameters()]
    with pytest.raises((RuntimeError, ValueError), match="checksum"):
        sparse.pull("", 1)
    assert all(torch.equal(param, before) for param, before in zip(engine.parameters(), held))


KERNELS = {
    **{f"bf16 {name}": name for name in ("FLASHINFER_TRTLLM", "FLASHINFER_CUTLASS", "FLASHINFER_CUTEDSL", "TRITON")},
    "mxfp8 experts": "TrtLlmFp8ExpertsModular",
    "fp8_128x128 experts": "TrtLlmFp8ExpertsModular",
    "fp8_128x128 experts for Hopper": "FlashInferExperts",
    **{f"mxfp8 {name}": f"FlashInfer{name}Mxfp8LinearKernel" for name in ("Cutedsl", "Cutlass", "Trtllm")},
}


@pytest.mark.parametrize("kernel", KERNELS)
def test_changes_find_the_weights_that_vllm_rearranged(kernel):
    import vllm.model_executor.kernels.linear.mxfp8.flashinfer as linear_kernels
    from vllm.model_executor.layers.fused_moe.experts.flashinfer_cutlass_moe import FlashInferExperts
    from vllm.model_executor.layers.fused_moe.experts.trtllm_fp8_moe import TrtLlmFp8ExpertsModular
    from vllm.model_executor.layers.fused_moe.oracle.unquantized import UnquantizedMoeBackend

    from prime_rl.inference.sparse_weights.held import Write
    from prime_rl.inference.vllm.worker import sparse_weights as engine_side

    name, count, shapes, kind = KERNELS[kernel], 3, [(512, 384), (384, 256)], kernel.partition(" ")[0]
    config = SimpleNamespace(is_act_and_mul=True, intermediate_size_per_partition=256, hidden_dim=384)
    if kernel.startswith("bf16"):
        kind, config.activation = "", None
        transform = partial(engine_side.bf16_experts, UnquantizedMoeBackend[name], config)
    elif "experts" in kernel:
        layer = SimpleNamespace(moe_config=config, activation=SimpleNamespace(is_gated=True))
        layer.weight_block_size = list(SCALE_BLOCKS[kind])
        experts = {cls.__name__: cls for cls in (TrtLlmFp8ExpertsModular, FlashInferExperts)}[name]
        transform = partial(engine_side.fp8_experts, experts, layer)
    else:
        # 300 rows, which the kernels pad
        count, shapes = 1, [(300, 512)]
        linear_kernel = object.__new__(getattr(linear_kernels, name))
        transform = partial(engine_side.fp8_linear, linear_kernel, kind)

    arrangements = engine_side.find_arrangements(transform, shapes, kind, "cuda")
    weights = [torch.randn(count, *shape, dtype=torch.bfloat16, device="cuda") for shape in shapes]
    if kind:
        height, width = SCALE_BLOCKS[kind]
        weights = [torch.randint(1, 127, x.shape, dtype=torch.uint8, device="cuda") for x in weights]
        scales = [x[:, ::height, ::width].contiguous() for x in weights]
        weights = [x.view(torch.float8_e4m3fn) for x in weights] + [x.float() if height > 1 else x for x in scales]
    kernel_weights = transform(*(weight.clone() for weight in weights))
    for weight, kept, arrangement, (rows, cols) in zip(weights, kernel_weights, arrangements, shapes * 2):
        # The first 128 columns of a tensor of 44 rows, which are rows 128 to 171 and columns 128 to 255 here
        height, width = arrangement.shared
        start = ((count - 1) * rows + 128) * cols + 128
        write = arrangement.move(Write(0, 44, 0, 128, "", start, cols, 1), (44, 256))
        columns = torch.arange(write.cols, device="cuda") + write.first_col
        places = write.offset + write.row_offsets[: write.rows, None] + columns // write.block * write.block_stride
        # The kernel's order in memory
        kept = (kept if kept.is_contiguous() else kept.mT).flatten()
        wanted = weight[-1, 128 // height : 128 // height + write.rows, 128 // width : 256 // width]
        assert torch.equal(kept[places + columns % write.block], wanted)


class QuantizedEngine(nn.Module):
    """Keeps some columns of ``weight`` as a linear layer that vLLM quantized. The kernel for MXFP8 wants the rows
    padded and in blocks of columns."""

    def __init__(self, kind, cols, weights):
        from vllm.model_executor.kernels.linear.mxfp8.flashinfer import FlashInferTrtllmMxfp8LinearKernel
        from vllm.model_executor.kernels.linear.scaled_mm.flashinfer import FlashInferFp8BlockScaledMMKernel
        from vllm.model_executor.layers.quantization.online.fp8 import Fp8PerBlockOnlineLinearMethod
        from vllm.model_executor.layers.quantization.online.mxfp8 import Mxfp8OnlineLinearMethod
        from vllm.model_executor.layers.quantization.utils.mxfp8_utils import mxfp8_e4m3_quantize
        from vllm.model_executor.model_loader.reload.layerwise import record_metadata_for_reloading
        from vllm.utils.deep_gemm import per_block_cast_to_fp8

        super().__init__()
        self.cols, self.layer = cols, nn.Module()
        self.layer.weight = nn.Parameter(torch.zeros(ROWS, cols[1], dtype=torch.bfloat16), requires_grad=False)
        self.layer.weight.weight_loader = lambda param, tensor: param.data.copy_(tensor.narrow(1, *cols))
        if kind == MXFP8:
            method, kernel_type, quantize = (
                Mxfp8OnlineLinearMethod,
                FlashInferTrtllmMxfp8LinearKernel,
                mxfp8_e4m3_quantize,
            )
        else:
            method, kernel_type = Fp8PerBlockOnlineLinearMethod, FlashInferFp8BlockScaledMMKernel
            quantize = per_block_cast_to_fp8
        self.layer.quant_method, kernel = object.__new__(method), object.__new__(kernel_type)
        setattr(self.layer.quant_method, "kernel" if kind == MXFP8 else "fp8_linear", kernel)
        record_metadata_for_reloading(self)
        self.cuda().load_weights(weights)
        for name, tensor in zip(("", "_scale" if kind == MXFP8 else "_scale_inv"), quantize(self.layer.weight.data)):
            setattr(self.layer, f"weight{name}", nn.Parameter(tensor, requires_grad=False))
        kernel.process_weights_after_loading(self.layer)

    def load_weights(self, weights):
        for name, tensor in weights:
            if name == "weight":
                self.layer.weight.weight_loader(self.layer.weight, tensor)


def without_signs_of_zeros(tensor):
    """The bytes of values in MXFP8 as the trainer sends them."""
    bits = tensor.view(torch.uint8)
    return torch.where(bits == 0x80, 0, bits)


def assert_same_as_loaded(trainer, engine, kind, cols):
    wanted = QuantizedEngine(kind, cols, wire_weights(trainer))
    for (name, live), tensor in zip(engine.named_parameters(), wanted.parameters()):
        is_mxfp8 = kind == MXFP8 and tensor.dtype == torch.float8_e4m3fn
        bits = without_signs_of_zeros(tensor) if is_mxfp8 else tensor.view(torch.uint8)
        assert torch.equal(live.view(torch.uint8), bits), name


@pytest.mark.parametrize("cols", [(0, COLS), (128, 256)], ids=["whole", "columns"])
@pytest.mark.parametrize("kind", [MXFP8, FP8_BLOCKS])
def test_engines_in_bf16_and_quantized_ones_take_the_same_updates(connect, kind, cols):
    """The trainer rounds as vLLM rounds the weights that it loads, also in blocks of fewer than 128 rows."""
    trainer = Trainer().cuda()
    with torch.no_grad():
        # Blocks of every magnitude, and one of zeros
        trainer.weight.mul_(2.0 ** torch.randint(-20, 20, (ROWS, COLS // 32), device="cuda").repeat_interleave(32, 1))
        trainer.weight[3, 160:192] = -0.0
    engine, other = QuantizedEngine(kind, cols, wire_weights(trainer)), Engine().cuda()
    encoder, sparse, in_bf16 = connect(trainer, engine, other)
    for version in range(8):
        if version:
            encoder.snapshot()
            train(trainer, share=0.002)
            send(encoder, version, version - 1)
        # They miss some of them
        if version not in (3, 4, 6):
            for updater in (sparse, in_bf16):
                updater.pull("", version)
                updater.apply()
            assert_same(trainer, other)
            assert_same_as_loaded(trainer, engine, kind, cols)
        if version == 0:
            # No checksum covers a part of a tensor
            assert bool(sparse.reader.memory.full_reads) == (cols[1] < COLS)
            sparse.reader.memory.full_reads = 0
            sparse.reader._weights_buffers.clear()
    assert not sparse.reader.memory.full_reads


def test_trainer_ranks_agree_on_the_scale_of_a_block_that_they_share(monkeypatch):
    """Two threads are the ranks. Each has 150 of the 300 rows, so both have rows of the second block."""
    from prime_rl.transports.weights.sender import sparse_encoder

    ranks, given, barrier = {}, [None, None], Barrier(2, timeout=60)

    def on_both(function):
        def run(rank):
            ranks[get_ident()] = rank
            return function(rank)

        with ThreadPoolExecutor(2) as threads:
            return list(threads.map(run, range(2)))

    def all_gather_object(target, value):
        given[ranks[get_ident()]] = value
        barrier.wait()
        target[:] = given
        barrier.wait()

    def all_reduce(tensor, op):
        both = [None, None]
        all_gather_object(both, tensor.clone())
        tensor.copy_(torch.maximum(*both))

    def local_tensor(value):
        half = -(-len(value) // 2)
        return value.detach()[ranks[get_ident()] * half :][:half]

    def local_shard(key, value, is_master):
        first_row = ranks[get_ident()] * -(-len(value) // 2)
        return local_tensor(value), first_row * math.prod(value.shape[1:])

    calls = {"is_initialized": lambda: True, "get_world_size": lambda: 2, "ReduceOp": torch.distributed.ReduceOp}
    fake = SimpleNamespace(**calls, all_gather_object=all_gather_object, all_reduce=all_reduce)
    monkeypatch.setattr(sparse_encoder, "dist", fake)
    monkeypatch.setattr(sparse_encoder, "local_shard", local_shard)
    monkeypatch.setattr(sparse_encoder, "master_tensor", local_tensor)
    set_workers(monkeypatch, 1)
    torch.manual_seed(0)
    trainer = Trainer().cuda()
    engine = QuantizedEngine(FP8_BLOCKS, (0, COLS), wire_weights(trainer))
    formats = {"weight": [FP8_BLOCKS]}
    encoders = on_both(lambda rank: sparse_encoder.SparseEncoder(trainer, rank == 0, 0.1, lambda tensors: formats))
    on_both(lambda rank: send(encoders[rank], 0, 0))
    sparse = join(SimpleNamespace(parts=[part for encoder in encoders for part in encoder.parts]), engine)
    for version in range(4):
        if version:
            train(trainer, share=0.002)
            on_both(lambda rank: send(encoders[rank], version, version - 1))
        sparse.pull("", version)
        sparse.apply()
        assert_same_as_loaded(trainer, engine, FP8_BLOCKS, (0, COLS))
    assert not sparse.reader.memory.full_reads


def test_weights_that_the_checkpoint_joins_share_the_scales_of_blocks(connect, monkeypatch):
    """One rank has all three, which meet inside of blocks."""
    from prime_rl.transports.weights.sender import sparse_encoder

    monkeypatch.setattr(sparse_encoder, "convert_state_dict_to_hf", lambda _, x: {"weight": torch.cat([*x.values()])})
    trainer = nn.ParameterList(torch.randn(rows, COLS, dtype=torch.bfloat16) * rows for rows in (40, 200, 60)).cuda()

    def loaded():
        return QuantizedEngine(FP8_BLOCKS, (0, COLS), [("weight", torch.cat([*trainer]).detach())])

    engine = loaded()
    encoder, sparse = connect(trainer, engine)
    for version in range(4):
        if version:
            train(trainer, share=0.002)
            send(encoder, version, version - 1)
        sparse.pull("", version)
        sparse.apply()
        for (name, live), wanted in zip(engine.named_parameters(), loaded().parameters()):
            assert torch.equal(live.view(torch.uint8), wanted.view(torch.uint8)), name
    assert not sparse.reader.memory.full_reads


def test_an_mxfp8_value_that_stays_zero_is_not_sent_when_its_sign_flips(connect):
    trainer = Trainer().cuda()
    # Below the smallest value that a block with a 1 has
    tiny = torch.arange(COLS, device="cuda") % 32 > 0

    def step():
        with torch.no_grad():
            trainer.weight[:, tiny] = 1e-9 * torch.randn(ROWS, int(tiny.sum()), device="cuda")
            trainer.weight[:, ~tiny] = 1

    step()
    engine = QuantizedEngine(MXFP8, (0, COLS), wire_weights(trainer))
    encoder, sparse = connect(trainer, engine)
    sparse.pull("", 0)
    sparse.apply()
    assert not sparse.reader.memory.full_reads
    step()
    send(encoder, 1, 0)
    assert not any(part.num_changes for part in encoder.parts if part.layout.dtype in ("F8_E4M3", "U8"))


def test_a_weight_that_an_engine_does_not_hold_goes_out_only_in_the_format_of_the_others(connect):
    """As with the ranks of a data parallel engine, which hold different experts."""
    trainer, holds_other = Trainer().cuda(), nn.Module()
    holds_other.other = nn.Parameter(torch.zeros(ROWS, COLS, dtype=torch.bfloat16, device="cuda"))
    holds_other.load_weights = lambda weights: [
        holds_other.other.data.copy_(x) for name, x in weights if name == "other"
    ]
    encoder, *_ = connect(trainer, QuantizedEngine(MXFP8, (0, COLS), wire_weights(trainer)), holds_other)
    names = {piece.name for part in encoder.parts for piece in part.layout.pieces}
    assert {"weight:mxfp8", "weight:mxfp8_scale", "other", "norm"} <= names and "weight" not in names


def test_a_loader_that_computes_what_vllm_quantized_since_is_refused(connect):
    """vLLM would ignore it if the loader ran again."""
    trainer = Trainer().cuda()
    engine = QuantizedEngine(MXFP8, (0, COLS), wire_weights(trainer))
    load = engine.load_weights
    engine.load_weights = lambda weights: load((name, tensor * 2) for name, tensor in weights)
    with pytest.raises(NotImplementedError, match="into layer.weight, in a layer that vLLM quantizes"):
        connect(trainer, engine)


def test_an_engine_that_joins_in_a_format_that_the_trainer_does_not_send_is_refused(connect):
    trainer = Trainer().cuda()
    encoder, _ = connect(trainer, Engine().cuda())
    with pytest.raises(NotImplementedError, match="format of this engine, such as weight:mxfp8"):
        join(encoder, QuantizedEngine(MXFP8, (0, COLS), wire_weights(trainer)))


def test_what_vllm_derives_from_a_weight_is_not_missed():
    """GLM-5.3-Flash has its layers under two names."""
    from prime_rl.inference.vllm.worker.sparse_weights import never_written

    attention, model = nn.Module(), nn.Module()
    attention.kv_b_proj = nn.Linear(4, 4, bias=False)
    attention.W_UK_T = nn.Parameter(torch.zeros(4, 4))
    attention.other = nn.Parameter(torch.zeros(4))
    model.layers = model._active_layers = nn.ModuleList([attention])
    missed = never_written(model, {"layers.0.kv_b_proj.weight"})
    assert missed == {"layers.0.other", "_active_layers.0.other"}
