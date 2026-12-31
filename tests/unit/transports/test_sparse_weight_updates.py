"""Sparse weight updates between a trainer model and an engine model on one GPU, without ModelExpress in between."""

import ctypes
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import partial
from threading import Barrier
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


@pytest.fixture
def connect(monkeypatch):
    def connect(trainer, engine):
        from prime_rl.transports.weights.sender.sparse_encoder import SparseEncoder

        encoder = SparseEncoder(trainer, is_master=True, buffer_fraction=0.1)
        send(encoder, 0, 0)
        return encoder, join(encoder, engine)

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


EXPERTS, OUTPUTS, INPUTS = 6, 40, 192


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


@pytest.mark.parametrize("backend", ["FLASHINFER_TRTLLM", "FLASHINFER_CUTLASS", "FLASHINFER_CUTEDSL", "TRITON"])
def test_changes_find_the_experts_that_vllm_rearranged(backend):
    from vllm.model_executor.layers.fused_moe.oracle.unquantized import (
        UnquantizedMoeBackend,
        convert_to_unquantized_kernel_format,
    )

    from prime_rl.inference.sparse_weights.held import Write
    from prime_rl.inference.vllm.worker.sparse_weights import expert_arrangements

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
