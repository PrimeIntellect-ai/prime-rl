"""Keep the framework adapter on ModelExpress's public client surface."""

import ast
import sys
import time
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize(
    "relative_path",
    [
        "src/prime_rl/transports/weights/sender/modelexpress.py",
        "src/prime_rl/transports/weights/receiver/modelexpress.py",
        "src/prime_rl/inference/vllm/worker/modelexpress.py",
    ],
)
def test_modelexpress_adapter_uses_only_public_clients(relative_path):
    source = ast.parse((ROOT / relative_path).read_text())
    client_methods = {
        "_trainer": {"bind_tensors", "publish_version", "release_version", "close"},
        "_control": {
            "create_trainer_mesh",
            "create_weight_version",
            "get_weight_version",
            "delete_weight_version",
            "delete_trainer_mesh",
            "close",
        },
        "_generator": {"stage_weight", "apply_weight", "close"},
    }
    for node in ast.walk(source):
        if isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if module.startswith("modelexpress"):
                assert module == "modelexpress_rl"
                assert all(not name.name.startswith("_") for name in node.names)
            assert not module.startswith(("grpc", "nixl"))
        if isinstance(node, ast.Import):
            assert all(not name.name.startswith(("modelexpress", "grpc", "nixl")) for name in node.names)
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Attribute):
            owner = node.value
            if isinstance(owner.value, ast.Name) and owner.value.id == "self" and owner.attr in client_methods:
                assert not node.attr.startswith("_")
                if isinstance(node.ctx, ast.Load) and node.attr in client_methods[owner.attr]:
                    continue
                assert (owner.attr, node.attr) == ("_trainer", "worker_id")

    if relative_path == "src/prime_rl/transports/weights/sender/modelexpress.py":
        mesh = next(
            node
            for node in ast.walk(source)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "create_trainer_mesh"
        )
        key = next(item.value for item in mesh.keywords if item.arg == "idempotency_key")
        expression = compile(ast.Expression(key), "<mesh idempotency key>", "eval")
        namespace = {
            "uuid": uuid,
            "self": SimpleNamespace(model_name="model-a"),
            "workers": {"rank-0": None, "rank-1": None},
        }
        expected = eval(expression, namespace)
        namespace["workers"] = {"rank-1": None, "rank-0": None}
        assert eval(expression, namespace) == expected
        namespace["workers"] = {"restarted-rank-0": None, "rank-1": None}
        assert eval(expression, namespace) != expected
        namespace["workers"] = {"rank-0": None, "rank-1": None}
        namespace["self"].model_name = "model-b"
        assert eval(expression, namespace) != expected


@pytest.mark.parametrize("fail_install", [False, True])
def test_modelexpress_worker_uses_stage_apply_release(fail_install):
    from prime_rl.inference.vllm.worker.modelexpress import ModelExpressWeightUpdateWorker

    calls = []
    staged = SimpleNamespace(release=lambda: calls.append("release"))

    def stage_weight(*, version):
        assert version.version_id == "version-a"
        calls.append("stage")
        return staged

    def apply_weight(handle):
        assert handle is staged
        calls.append("apply")
        if fail_install:
            raise RuntimeError("installation failed")

    worker = ModelExpressWeightUpdateWorker()
    worker._generator = SimpleNamespace(stage_weight=stage_weight, apply_weight=apply_weight)
    if fail_install:
        with pytest.raises(RuntimeError, match="installation failed"):
            worker.update_weights_from_modelexpress(version_uid="version-a")
    else:
        result = worker.update_weights_from_modelexpress(version_uid="version-a")
        assert result is None
    assert calls == ["stage", "apply", "release"]


def test_modelexpress_worker_initializes_once_per_worker_id(monkeypatch):
    import torch

    import prime_rl.inference.vllm.worker.modelexpress as worker_module

    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(uuid="gpu-a"))
    monkeypatch.setattr(worker_module, "os", SimpleNamespace(getpid=lambda: 100))
    nonces = iter(["nonce-1", "nonce-2"])
    monkeypatch.setattr(worker_module, "uuid", SimpleNamespace(uuid4=lambda: SimpleNamespace(hex=next(nonces))))
    closed = []
    running = SimpleNamespace(worker_id="session-7:gpu-a:100:nonce-1", close=lambda: closed.append(True))
    worker = worker_module.ModelExpressWeightUpdateWorker()
    worker.device = torch.device("cuda", 0)
    worker._generator = running

    # The same worker id keeps the running client without touching the engine.
    worker.init_broadcaster("trainer", 8001, 60, "session-7")
    assert worker._generator is running and not closed

    # A new worker id closes the running client before initializing another one from the engine.
    worker.model_runner = SimpleNamespace()
    with pytest.raises(AttributeError, match="model_config"):
        worker.init_broadcaster("trainer", 8001, 60, "session-8")
    assert closed == [True]


@pytest.mark.parametrize(
    "workers",
    [
        # One server running four data-parallel engines: every engine's worker has rank 0.
        [("gpu-0", 10, 0, 0), ("gpu-1", 11, 0, 1), ("gpu-2", 12, 0, 2), ("gpu-3", 13, 0, 3)],
        # Two external-LB servers of TP=2, each seeing only its own two GPUs as devices 0 and 1.
        [("gpu-0", 10, 0, 0), ("gpu-1", 11, 1, 1), ("gpu-2", 20, 0, 0), ("gpu-3", 21, 1, 1)],
        # Prefill and decode deployments on two nodes: each starts at rank 0 on device 0, in its own container.
        [("gpu-0", 10, 0, 0), ("gpu-8", 10, 0, 0)],
        # Two engines sharing one GPU.
        [("gpu-0", 10, 0, 0), ("gpu-0", 20, 0, 0)],
        # Two containers sharing one GPU: their PID namespaces give both workers the same pid.
        [("gpu-0", 10, 0, 0), ("gpu-0", 10, 0, 0)],
    ],
    ids=["dp4", "external-lb-tp2", "pd", "shared-gpu", "shared-gpu-across-containers"],
)
def test_modelexpress_worker_ids_are_unique_without_layout_knowledge(monkeypatch, workers):
    """Each worker registers with MX under its own id, which also names its version lease and NIXL agent. Every
    engine receives the same initialization, so the id comes from the worker's own GPU and process."""
    import torch
    import transformers
    from torch import nn

    import prime_rl.inference.vllm.worker.modelexpress as worker_module
    import prime_rl.trainer.models as models

    registered = []
    registered_models = []
    config_paths = []

    class FakeGeneratorClient:
        @staticmethod
        def initialize(config):
            registered.append(config.worker_id)
            registered_models.append(config.model_name)
            return SimpleNamespace(close=lambda: None)

    def fake_from_pretrained(path, **kwargs):
        config_paths.append(path)
        return None

    monkeypatch.setattr(worker_module, "ModelExpressGeneratorClient", FakeGeneratorClient)
    monkeypatch.setattr(worker_module, "VllmGeneratorContext", lambda **kwargs: kwargs)
    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", fake_from_pretrained)
    monkeypatch.setattr(
        models, "get_custom_causal_lm_cls", lambda config: SimpleNamespace(conversion_chain=lambda config: None)
    )
    monkeypatch.setattr(worker_module.atexit, "register", lambda *args: None)

    for gpu_uuid, pid, rank, device_index in workers:
        monkeypatch.setattr(
            torch.cuda, "get_device_properties", lambda device, uuid=gpu_uuid: SimpleNamespace(uuid=uuid)
        )
        monkeypatch.setattr(worker_module, "os", SimpleNamespace(getpid=lambda pid=pid: pid))
        worker = worker_module.ModelExpressWeightUpdateWorker()
        worker.rank = rank
        worker.device = torch.device("cuda", device_index)
        worker.vllm_config = None
        worker.model_runner = SimpleNamespace(
            model_config=SimpleNamespace(
                model="model-a", served_model_name="s3://bucket/step_10", trust_remote_code=False
            ),
            get_model=nn.Module,
        )
        worker.init_broadcaster("host", 8001, 60, "session")

    assert [worker_id.rsplit(":", 1)[0] for worker_id in registered] == [
        f"session:{gpu_uuid}:{pid}" for gpu_uuid, pid, _, _ in workers
    ]
    assert len(set(registered)) == len(workers)
    assert config_paths == ["model-a"] * len(workers)
    assert registered_models == ["s3://bucket/step_10"] * len(workers)


def test_modelexpress_sender_publishes_current_values_of_state_dict_copies(tmp_path, monkeypatch):
    """MX stages each version from the dict bound at the first update. A state-dict entry that is a copy of its
    parameter, as a fused qkv split along its FSDP-sharded dimension is, must still carry each update's values, and
    the copies must not stay allocated between updates."""
    import gc
    import weakref

    import torch
    from torch import nn

    import prime_rl.transports.weights.sender.modelexpress as sender_module
    from prime_rl.configs.blocks.weight_broadcast import ModelExpressWeightBroadcastConfig

    class PackedModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.packed = nn.Parameter(torch.zeros(4))
            self.plain = nn.Parameter(torch.zeros(2))
            self.register_state_dict_post_hook(PackedModel.split_into_copies)

        @staticmethod
        def split_into_copies(module, state_dict, prefix, local_metadata):
            packed = state_dict.pop(f"{prefix}packed")
            state_dict[f"{prefix}q"], state_dict[f"{prefix}k"] = packed.clone().split(2)

    published = []

    class FakeTrainer:
        worker_id = "trainer-0"

        def bind_tensors(self, tensors):
            self.bound = tensors
            return SimpleNamespace(logical_shard_id="shard-0", metadata_endpoint="host:5655")

        def publish_version(self, *, version):
            published.append({name: tensor.clone() for name, tensor in self.bound.items()})
            self.copies = [weakref.ref(self.bound[name]) for name in ("q", "k")]
            (tmp_path / f"step_{len(published)}" / ".installed").write_text(version.version_id)

        def release_version(self, *, version):
            pass

        def close(self):
            pass

    versions = iter(range(100))
    control = SimpleNamespace(
        create_trainer_mesh=lambda **kwargs: SimpleNamespace(mesh_id="mesh-0"),
        create_weight_version=lambda **kwargs: SimpleNamespace(version_id=f"version-{next(versions)}"),
        delete_trainer_mesh=lambda mesh_id: None,
        close=lambda: None,
    )
    monkeypatch.setattr(sender_module.ModelExpressTrainerClient, "initialize", lambda config: FakeTrainer())
    monkeypatch.setattr(sender_module.ModelExpressControlClient, "connect", lambda **kwargs: control)
    monkeypatch.setattr(sender_module, "wait_for_port", lambda host, port: None)
    monkeypatch.setattr(sender_module, "ModelExpressTrainerConfig", lambda **kwargs: kwargs)
    monkeypatch.setattr(sender_module, "FSDPTrainerContext", lambda **kwargs: kwargs)
    monkeypatch.setattr(sender_module, "all_gather_bytes", lambda payload: [payload])
    monkeypatch.setattr(sender_module, "broadcast_bytes", lambda payload: payload)
    monkeypatch.setattr(sender_module.dist, "barrier", lambda: None)
    monkeypatch.setattr(sender_module.atexit, "register", lambda *args: None)
    monkeypatch.delenv("MX_METADATA_PORT", raising=False)
    monkeypatch.delenv("MX_WORKER_GRPC_PORT", raising=False)

    sender = sender_module.ModelExpressWeightSender(
        tmp_path, ModelExpressWeightBroadcastConfig(timeout=5), model_name="model-a"
    )
    sender.world = SimpleNamespace(is_master=True, local_rank=0)

    model = PackedModel()
    for step in (1, 2, 3):
        with torch.no_grad():
            model.packed.copy_(torch.arange(4.0) + step)
            model.plain.fill_(step)
        (tmp_path / f"step_{step}").mkdir()
        sender._broadcast(model, step, tmp_path / f"step_{step}")
        gc.collect()
        assert all(copy() is None for copy in sender._trainer.copies)

    for step, tensors in enumerate(published, start=1):
        assert torch.equal(tensors["q"], torch.tensor([0.0, 1.0]) + step)
        assert torch.equal(tensors["k"], torch.tensor([2.0, 3.0]) + step)
        assert torch.equal(tensors["plain"], torch.full((2,), float(step)))


def test_modelexpress_worker_forwards_generator_buffer_config():
    source = ast.parse((ROOT / "src/prime_rl/inference/vllm/worker/modelexpress.py").read_text())
    config = next(
        node
        for node in ast.walk(source)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "ModelExpressGeneratorConfig"
    )
    keywords = {item.arg: item.value for item in config.keywords}
    for name in ("staging_buffer_bytes", "staging_buffers_count"):
        assert isinstance(keywords[name], ast.Name)
        assert keywords[name].id == name


@pytest.mark.parametrize(("free_gib", "buffers"), [(14, 2), (9, 2), (8.5, 1), (2, 1)])
def test_an_inference_gpu_stages_through_the_buffers_that_fit(free_gib, buffers):
    from prime_rl.inference.vllm.worker.modelexpress import fitting_staging_buffers

    assert fitting_staging_buffers(2, 4 * 1024**3, int(free_gib * 1024**3)) == buffers


@pytest.mark.parametrize("elastic", [False, True])
@pytest.mark.parametrize("outcome", ["success", "timeout", "wrong_uid", "read_error"])
def test_modelexpress_installation_outcome_reaches_non_master_without_shared_storage(tmp_path, outcome, elastic):
    from prime_rl.utils.pathing import marker_exists

    source = ast.parse((ROOT / "src/prime_rl/transports/weights/sender/modelexpress.py").read_text())
    sender = next(
        node for node in source.body if isinstance(node, ast.ClassDef) and node.name == "ModelExpressWeightSender"
    )
    broadcast = next(node for node in sender.body if isinstance(node, ast.FunctionDef) and node.name == "_broadcast")
    publication = next(
        index
        for index, node in enumerate(broadcast.body)
        if isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Attribute)
        and node.value.func.attr == "publish_version"
    )
    # Execute the real acknowledgment block without importing the GPU runtime.
    module = ast.parse("def acknowledge(self, step_dir, version): pass")
    module.body[0].body = broadcast.body[publication + 1 :]
    messages = []
    calls = []
    rank = 0

    def broadcast_bytes(value):
        if rank == 0:
            messages.append(value)
            return value
        return messages[0]

    namespace = {
        "time": time,
        "broadcast_bytes": broadcast_bytes,
        "dist": SimpleNamespace(
            barrier=lambda: calls.append((rank, "barrier")),
        ),
        "INSTALLED_MARKER": ".installed",
        "marker_exists": marker_exists,
    }
    exec(compile(ast.fix_missing_locations(module), "<installation acknowledgment>", "exec"), namespace)
    installed = tmp_path / ".installed"
    if outcome == "read_error":
        installed.mkdir()
    elif outcome != "timeout":
        installed.write_text("version-a" if outcome == "success" else "version-b")
    error_type = {"timeout": TimeoutError, "wrong_uid": RuntimeError, "read_error": IsADirectoryError}
    errors = []
    for rank in (0, 1):
        sender = SimpleNamespace(
            world=SimpleNamespace(is_master=rank == 0),
            config=SimpleNamespace(elastic=elastic),
            _retained=None,
            timeout=0,
            _trainer=SimpleNamespace(release_version=lambda **kwargs: calls.append((rank, "release"))),
            _tensors={},
        )
        step_dir = tmp_path if rank == 0 else tmp_path / "non_master_local_fs"
        version = SimpleNamespace(version_id="version-a")
        if outcome == "success":
            namespace["acknowledge"](sender, step_dir, version)
            assert sender._retained is (version if elastic else None)
        else:
            expected_error = error_type[outcome] if rank == 0 else RuntimeError
            with pytest.raises(expected_error) as exc:
                namespace["acknowledge"](sender, step_dir, version)
            assert sender._retained is None
            errors.append(str(exc.value))
    assert len(messages) == 1
    expected_actions = ["barrier"] if elastic else ["release", "barrier"]
    assert calls == ([(rank, action) for rank in (0, 1) for action in expected_actions] if outcome == "success" else [])
    if errors:
        assert errors[1] == "Inference weight installation failed on trainer rank zero"


def test_padded_attention_sink_is_replayed_like_a_cold_load(monkeypatch):
    """DeepSeek-V4 with TP 4: 16 local sinks in a tensor of 64. The padding is -inf after a cold load and an update."""
    import torch
    import vllm.distributed
    from modelexpress_rl.refit.reshard.geometry import build_lazy_weights, capture_weights
    from modelexpress_rl.refit.reshard.types import run_epilogue
    from vllm.model_executor.model_loader import weight_utils

    from prime_rl.inference.patches import monkey_patch_attention_sink_padding

    monkeypatch.setattr(weight_utils, "load_attention_sink", weight_utils.load_attention_sink)
    monkeypatch.setattr(vllm.distributed, "get_tensor_model_parallel_world_size", lambda: 4)
    monkeypatch.setattr(vllm.distributed, "get_tensor_model_parallel_rank", lambda: 1)
    monkey_patch_attention_sink_padding()

    checkpoint = torch.arange(64, dtype=torch.float32)
    cold = weight_utils.make_attention_sink(64, torch.float32)
    cold.weight_loader(cold, checkpoint)
    assert torch.equal(cold[:16], checkpoint[16:32]) and torch.isneginf(cold[16:]).all()

    model = torch.nn.Module()
    model.sink = torch.nn.Parameter(torch.empty(64, device="meta"), requires_grad=False)
    model.sink.weight_loader = cold.weight_loader
    model.load_weights = lambda weights: [model.sink.weight_loader(model.sink, weight) for _, weight in weights]
    (copy,) = capture_weights(model, build_lazy_weights([("sink", torch.float32, (64,))]), source_replay=True).copies
    live = torch.zeros(64)
    live[:16] = checkpoint[16:32]
    assert torch.equal(run_epilogue(live, copy.epilogue), cold)


@pytest.mark.parametrize("rank", [0, 1])
def test_only_the_first_replica_writes_a_shared_ngram_table(monkeypatch, rank):
    """Data-parallel replicas map one Qwen3.8 n-gram table, and vLLM loads it on the first replica only."""
    import torch
    from modelexpress_rl.refit.reshard.geometry import build_lazy_weights, capture_weights
    from vllm.models.qwen4_exp.common import ngram_embedding

    from prime_rl.inference.vllm.qwen38_weight_loading import patch_shared_ple_capture

    shared_cls = ngram_embedding.Qwen4ExpPLESharedHostEmbedding
    monkeypatch.setattr(shared_cls, "weight_loader", shared_cls.weight_loader)
    monkeypatch.setattr(
        shared_cls,
        "_copy_embedding_shard_",
        lambda self, param, weight, *, checkpoint_start: param[checkpoint_start:][: len(weight)].copy_(weight),
    )
    barriers = []
    monkeypatch.setattr(torch.distributed, "barrier", lambda group=None: barriers.append(group))
    patch_shared_ple_capture()

    table = shared_cls.__new__(shared_cls)
    torch.nn.Module.__init__(table)
    table._shared_group = SimpleNamespace(rank_in_group=rank, cpu_group="replicas")
    table.weight = torch.nn.Parameter(torch.empty(8, 2, device="meta"), requires_grad=False)
    table.weight.shared_host_file = object()
    table.load_weights = lambda weights: [
        table.weight_loader(table.weight, weight, checkpoint_start=4 * index)
        for index, (_, weight) in enumerate(weights)
    ]
    shards = [(f"shard_{index}", torch.float32, (4, 2)) for index in range(2)]

    def captured():
        return [
            copy.param_name for copy in capture_weights(table, build_lazy_weights(shards), source_replay=True).copies
        ]

    assert captured() == ["weight", "weight"] * (rank == 0)
    # Replicas that could not share the table each hold their own
    del table.weight.shared_host_file
    assert captured() == ["weight", "weight"]
    assert not barriers

    # A load from disk keeps vLLM's behavior
    table.weight = torch.nn.Parameter(torch.zeros(8, 2), requires_grad=False)
    table.weight.shared_host_file = object()
    table.load_weights([(name, torch.ones(shape)) for name, _, shape in shards])
    assert table.weight.sum() == (16 if rank == 0 else 0) and barriers == ["replicas", "replicas"]


def test_host_ngram_table_stays_live_during_an_update():
    import torch
    from vllm.model_executor.model_loader.reload.layerwise import (
        initialize_layerwise_reload,
        record_metadata_for_reloading,
    )
    from vllm.models.qwen4_exp.common.ngram_embedding import Qwen4ExpPLEDeviceEmbedding, Qwen4ExpPLEPinnedHostEmbedding

    from prime_rl.inference.vllm.qwen38_weight_loading import install_host_tables_in_place

    model = torch.nn.Module()
    for name, table_cls, leaves in (
        ("host", Qwen4ExpPLEPinnedHostEmbedding, ["weight"]),
        ("quantized", Qwen4ExpPLEPinnedHostEmbedding, ["weight", "weight_scale"]),
        ("device", Qwen4ExpPLEDeviceEmbedding, ["weight"]),
    ):
        table = table_cls.__new__(table_cls)
        torch.nn.Module.__init__(table)
        for leaf in leaves:
            table.register_parameter(leaf, torch.nn.Parameter(torch.ones(2)))
        model.add_module(name, table)
    live = model.host.weight
    record_metadata_for_reloading(model)
    install_host_tables_in_place(model)
    initialize_layerwise_reload(model)
    assert model.host.weight is live
    assert model.quantized.weight.is_meta and model.device.weight.is_meta


@pytest.mark.parametrize(
    "table",
    [
        "vllm.models.deepseek_v41.common.engram.ParallelEngramEmbedding",
        "vllm.models.qwen4_exp.common.ngram_embedding.Qwen4ExpPLESharedHostEmbedding",
    ],
)
@pytest.mark.parametrize(
    ("written", "kept"),
    [
        (["proj.weight"], ["proj.weight"]),
        (["proj.weight", "embed.weight"], ["proj.weight", "embed.weight", "embed.weight_scale_inv"]),
    ],
    ids=["frozen", "partly-written"],
)
def test_untouched_ngram_tables_leave_the_captured_layout(monkeypatch, table, written, kept):
    import torch
    from modelexpress_rl.inference.engines.vllm.install_plan import _InstallExecution
    from modelexpress_rl.inference.engines.vllm.installer import _VllmInstaller
    from vllm.utils.import_utils import resolve_obj_by_qualname

    from prime_rl.inference.vllm.untrained_weights import patch_untrained_weight_capture

    model = torch.nn.Module()
    model.proj = torch.nn.Linear(2, 2, bias=False)
    table_cls = resolve_obj_by_qualname(table)
    model.embed = table_cls.__new__(table_cls)
    torch.nn.Module.__init__(model.embed)
    model.embed.weight = torch.nn.Parameter(torch.zeros(2))
    model.embed.weight_scale_inv = torch.nn.Parameter(torch.zeros(2))
    copies = SimpleNamespace(copies=[SimpleNamespace(param_name=name) for name in written])
    captures = []

    def capture(self, manifest):
        slots = self._runtime_alias_slots([], {})
        captures.append(slots)
        return copies, {name: object() for name, _ in model.named_parameters() if name not in slots}

    monkeypatch.setattr(_VllmInstaller, "capture", capture)
    monkeypatch.setattr(_VllmInstaller, "_runtime_alias_slots", staticmethod(lambda aliases, info: frozenset()))
    monkeypatch.setattr(_InstallExecution, "_begin_source_owner", _InstallExecution._begin_source_owner)
    patch_untrained_weight_capture()

    installer = _VllmInstaller.__new__(_VllmInstaller)
    installer._model = model
    for _ in range(2):
        result, parameter_layout = installer.capture(None)
        assert result is copies and list(parameter_layout) == kept
    # Only the first update plans twice, and only if it leaves weights out
    assert len(captures) == (3 if len(kept) == 1 else 2)


def test_partly_written_layer_keeps_its_untrained_weights(monkeypatch):
    import torch
    from modelexpress_rl.inference.engines.vllm.install_plan import _InstallExecution
    from modelexpress_rl.inference.engines.vllm.installer import _VllmInstaller
    from vllm.model_executor.model_loader.reload import layerwise

    from prime_rl.inference.vllm import untrained_weights

    model = torch.nn.Module()
    model.gate = torch.nn.Linear(2, 2)
    model.gate.bias_vl = torch.nn.Parameter(torch.ones(2))
    model.proj = torch.nn.Linear(2, 2)
    live = {layer: dict(layer._parameters) for layer in (model.gate, model.proj)}
    searches = []

    def materialize(self, owner):
        for name, parameter in live[owner.layer].items():
            setattr(owner.layer, name, torch.nn.Parameter(torch.full_like(parameter, torch.nan)))

    monkeypatch.setattr(
        untrained_weights, "untrained_groups", lambda model: searches.append(model) or [{"gate.bias_vl"}]
    )
    monkeypatch.setattr(_VllmInstaller, "capture", lambda self, manifest: None)
    monkeypatch.setattr(_VllmInstaller, "_runtime_alias_slots", _VllmInstaller._runtime_alias_slots)
    monkeypatch.setattr(_InstallExecution, "_begin_source_owner", materialize)
    for layer, tensors in live.items():
        monkeypatch.setitem(layerwise.LAYERWISE_INFO, layer, SimpleNamespace(kernel_tensors=(tensors, {})))
    untrained_weights.patch_untrained_weight_capture()

    runtime = SimpleNamespace(runtime_alias_slots=frozenset({"gate.bias_vl"}))
    execution = SimpleNamespace(_model=model, _captured=SimpleNamespace(engine=SimpleNamespace(runtime=runtime)))
    _InstallExecution._begin_source_owner(execution, SimpleNamespace(path="proj", layer=model.proj))
    assert not searches and model.proj.weight.isnan().all()
    for _ in range(2):
        _InstallExecution._begin_source_owner(execution, SimpleNamespace(path="gate", layer=model.gate))
    assert len(searches) == 1
    assert model.gate.bias_vl is not live[model.gate]["bias_vl"] and model.gate.bias_vl.eq(1).all()
    assert model.gate.weight.isnan().all() and model.gate.bias.isnan().all()


def test_trainer_computes_each_shard_layout_once(monkeypatch, tmp_path):
    import torch
    from modelexpress_rl.train.engines.fsdp import publisher
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import DTensor
    from torch.distributed.tensor.placement_types import Shard, _StridedShard

    from prime_rl.transports.weights.sender.shard_layouts import remember_shard_layouts

    calls = []
    compute = publisher.compute_local_shape_and_global_offset
    monkeypatch.setattr(
        publisher, "compute_local_shape_and_global_offset", lambda *args: calls.append(args) or compute(*args)
    )
    torch.distributed.init_process_group("gloo", init_method=f"file://{tmp_path}/store", rank=0, world_size=1)
    try:
        mesh = init_device_mesh("cpu", (1, 1))
        remember_shard_layouts()
        remember_shard_layouts()
        for _ in range(3):
            # Every broadcast publishes new tensors
            for rows in (4, 6):
                placements = [_StridedShard(0, split_factor=1), Shard(0)]
                table = DTensor.from_local(torch.ones(rows, 2), mesh, placements)
                layout = publisher.compute_local_shape_and_global_offset(
                    table.shape, table.device_mesh, table.placements
                )
                assert layout == ((rows, 2), (0, 0))
    finally:
        torch.distributed.destroy_process_group()
    assert len(calls) == 2


@pytest.mark.parametrize("has_network", [False, True])
def test_ucx_starts_without_peer_failure_detection_only_without_a_network(monkeypatch, tmp_path, has_network):
    from nixl_cu13._api import nixl_agent

    from prime_rl.utils import nixl

    # ``uv sync --extra gpu`` installs no ``nixl`` package.
    monkeypatch.setitem(sys.modules, "nixl", None)
    monkeypatch.delitem(sys.modules, "nixl._api", raising=False)

    calls = []
    monkeypatch.setattr(nixl_agent, "create_backend", lambda self, backend, initParams=None: calls.append(initParams))
    monkeypatch.setattr(nixl, "SYSFS_NET", tmp_path if has_network else tmp_path / "missing")
    nixl.allow_transfers_without_network()
    nixl_agent.create_backend(None, "UCX", {"num_threads": "2"})
    nixl_agent.create_backend(None, "POSIX")
    mode = {} if has_network else {"ucx_error_handling_mode": "none"}
    assert calls == [{"num_threads": "2", **mode}, None if has_network else {}]


def test_deepseek_v41_vision_weights_may_stay_out_of_an_update():
    import torch
    from vllm.models.deepseek_v41.nvidia.vl_model import DeepseekV41ForCausalLM

    from prime_rl.inference.vllm.untrained_weights import untrained_groups

    model = DeepseekV41ForCausalLM.__new__(DeepseekV41ForCausalLM)
    torch.nn.Module.__init__(model)
    model.image_start = torch.nn.Parameter(torch.zeros(2))
    model.vision = torch.nn.Linear(2, 2, bias=False)
    model.language_model = torch.nn.Module()
    model.language_model.gate = torch.nn.Linear(2, 2)
    model.language_model.gate.bias_vl = torch.nn.Parameter(torch.zeros(2))
    # vLLM's router holds the bias too
    model.language_model.router = torch.nn.Module()
    model.language_model.router.bias_vl = model.language_model.gate.bias_vl
    bias = {"language_model.gate.bias_vl", "language_model.router.bias_vl"}
    assert untrained_groups(model) == [{"image_start", "vision.weight", *bias}]


def test_parameters_without_storage_are_dropped():
    import torch
    from vllm.model_executor.model_loader.reload.layerwise import (
        initialize_layerwise_reload,
        record_metadata_for_reloading,
    )

    from prime_rl.inference.vllm.untrained_weights import drop_unbuilt_parameters

    model = torch.nn.Module()
    model.language_model = torch.nn.Linear(2, 2)
    model.image_start = torch.nn.Parameter(torch.empty(2, device="meta"))
    record_metadata_for_reloading(model)
    drop_unbuilt_parameters(model)
    names = {"language_model.weight", "language_model.bias"}
    assert {name for name, _ in model.named_parameters()} == names
    initialize_layerwise_reload(model)
    assert {name for name, _ in model.named_parameters()} == names
