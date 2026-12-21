import asyncio
import pickle
import queue
import subprocess
import sys
from datetime import timedelta
from io import StringIO
from pathlib import Path

import obstore
import pytest
from fastapi.testclient import TestClient
from obstore.store import LocalStore
from torch.distributed.checkpoint.filesystem import _StorageInfo
from torch.distributed.checkpoint.metadata import Metadata, MetadataIndex

from prime_rl.control.app import create_app
from prime_rl.control.controller import Controller
from prime_rl.trainer.ckpt_sync import (
    CheckpointSync,
    _checkpoint_store,
    _run_commands,
)
from prime_rl.trainer.sync_replies import SyncReplies
from prime_rl.utils.ckpt_store import get_remote_steps
from prime_rl.utils.pathing import get_step_path

# Two ranks' DCP shards and dataloader states, and the mapping. DCP writes .metadata last
CHECKPOINT_FILES = {
    "__0_0.distcp": b"rank 0 shard",
    "__1_0.distcp": b"rank 1 shard",
    "dataloader/rank_0.pt": b"rank 0 dataloader",
    "dataloader/rank_1.pt": b"rank 1 dataloader",
    "mapping.json": b"{}",
}
METADATA = pickle.dumps(
    Metadata(
        state_dict_metadata={},
        storage_data={MetadataIndex(f"w{rank}"): _StorageInfo(f"__{rank}_0.distcp", 0, 1) for rank in range(2)},
    )
)
# The ModelFiles next to the trainer checkpoint
MODEL_FILES = {"config.json": b"{}"}


@pytest.fixture
def remote(tmp_path: Path) -> LocalStore:
    (tmp_path / "remote").mkdir()
    return LocalStore(tmp_path / "remote")


def make_sync(remote: LocalStore, ckpt_dir: Path, node_rank: int = 0, num_nodes: int = 1) -> CheckpointSync:
    return CheckpointSync(remote, ckpt_dir, node_rank=node_rank, num_nodes=num_nodes, ranks_per_node=2 // num_nodes)


def read_step(ckpt_dir: Path, step: int) -> dict[str, bytes]:
    path = get_step_path(ckpt_dir, step)
    return {file.relative_to(path).as_posix(): file.read_bytes() for file in path.rglob("*") if file.is_file()}


def write_step(ckpt_dir: Path, step: int) -> None:
    files = {**{f"trainer/{name}": data for name, data in CHECKPOINT_FILES.items()}, **MODEL_FILES}
    for name, data in {**files, "trainer/.metadata": METADATA}.items():
        file = get_step_path(ckpt_dir, step) / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(data)


def test_named_tokenizer_templates_survive_remote_checkpoint_roundtrip(tmp_path, remote):
    from tokenizers import Tokenizer, models
    from transformers import AutoTokenizer, PreTrainedTokenizerFast

    from prime_rl.utils.ckpt_store import download_model_files

    ckpt_dir = tmp_path / "run"
    write_step(ckpt_dir, 7)
    step_dir = get_step_path(ckpt_dir, 7)
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]")), unk_token="[UNK]"
    )
    tokenizer.chat_template = {"default": "DEFAULT", "tool_use": "TOOLS"}
    tokenizer.save_pretrained(step_dir)
    assert (step_dir / "additional_chat_templates/tool_use.jinja").read_text() == "TOOLS"
    (step_dir / "tool_use.jinja").write_text("ROOT")
    make_sync(remote, ckpt_dir).upload(7)
    assert bytes(obstore.get(remote, "step_7/additional_chat_templates/tool_use.jinja").bytes()) == b"TOOLS"
    assert bytes(obstore.get(remote, "step_7/tool_use.jinja").bytes()) == b"ROOT"

    fetched = tmp_path / "fetched"
    assert download_model_files(remote, "step_7", fetched)
    assert (fetched / "tool_use.jinja").read_text() == "ROOT"
    restored = AutoTokenizer.from_pretrained(fetched)
    assert restored.chat_template == tokenizer.chat_template
    messages = [{"role": "user", "content": "hello"}]
    tools = [{"type": "function", "function": {"name": "f", "parameters": {}}}]
    for kwargs, expected in [({}, "DEFAULT"), ({"tools": tools}, "TOOLS")]:
        assert tokenizer.apply_chat_template(messages, tokenize=False, **kwargs) == expected
        assert restored.apply_chat_template(messages, tokenize=False, **kwargs) == expected


def test_checkpoint_store_allows_slow_parts_with_bounded_retries() -> None:
    store = _checkpoint_store("s3://bucket/run")

    assert (store.client_options["timeout"], store.retry_config["retry_timeout"]) == ("60s", timedelta(minutes=4))


def test_failure_waits_for_sibling_writes(tmp_path, remote, monkeypatch):
    sync = make_sync(remote, tmp_path)
    finished = []

    async def put(file):
        if file.name == "first":
            raise TimeoutError
        await asyncio.sleep(0)
        finished.append(file.name)

    monkeypatch.setattr(sync, "_put_file", put)
    with pytest.raises(TimeoutError):
        asyncio.run(sync._put([tmp_path / "first", tmp_path / "second"]))
    assert finished == ["second"]


def test_failed_upload_waits_for_all_nodes_before_handoff(tmp_path, remote):
    from torch.distributed import HashStore

    local = tmp_path / "run"
    write_step(local, 120)
    store = HashStore()
    master = SyncReplies(0, 3, store)
    controller = Controller(requires_step=False, released_uploads=master.released)
    client = TestClient(create_app(controller, local, remote=remote))

    def phase():
        return client.get("/v1/checkpoints").json()["checkpoints"][0]["phase"]

    master.consume(["failed 120"], controller.progress.report_transfer)
    SyncReplies(1, 3, store).consume(["finished 120"], controller.progress.report_transfer)
    assert phase() == "uploading"
    SyncReplies(2, 3, store).consume(["failed 120"], controller.progress.report_transfer)
    assert phase() == "failed"
    obstore.put(remote, "step_120/trainer/.metadata", b"committed")
    assert phase() == "ready"


def test_sync_replies_route_progress_without_consuming_acknowledgements():
    replies = SyncReplies(0, 1, None)
    progress = []
    replies.consume(['transfer {"step":120}', "flushed", "failed 120"], progress.append)
    assert progress == [{"step": 120}, None]
    assert replies.answers.get_nowait() == "flushed"
    assert replies.answers.get_nowait() == ""
    assert replies.released() == {120}


@pytest.mark.parametrize("failures", [1, 2])
def test_worker_retries_only_the_failed_file_and_processes_later_steps(
    tmp_path: Path, remote: LocalStore, monkeypatch: pytest.MonkeyPatch, failures: int
) -> None:
    local = tmp_path / "run"
    for step in (100, 120, 140):
        write_step(local, step)
    sync = make_sync(remote, local)
    sync.upload(100)
    put = obstore.put_async
    attempts = []
    target = "step_120/trainer/__1_0.distcp"

    async def put_file(store, key, file, **kwargs):
        attempts.append(key)
        if key == target and attempts.count(key) <= failures:
            raise obstore.exceptions.GenericError("part timed out")
        if key.startswith("step_140/") and failures == 2:
            assert get_remote_steps(remote)[1] == {100}
            assert (get_step_path(local, 120) / "trainer" / ".metadata").exists()
        return await put(store, key, file, **kwargs)

    monkeypatch.setattr(obstore, "put_async", put_file)
    commands = queue.Queue()
    for line in ("upload 120", "delete-remote 100", "flush", "upload 140", "flush", "exit"):
        commands.put(line)
    answers = StringIO()

    _run_commands(sync, commands, answers)

    assert attempts.count(target) == 2
    assert attempts.count("step_120/config.json") == 1
    assert get_remote_steps(remote)[1] == ({120, 140} if failures == 1 else {140})
    assert answers.getvalue().splitlines() == ["flushed" if failures == 1 else "upload failed 120", "flushed"]


def test_stalled_peer_does_not_block_later_uploads(
    tmp_path: Path, remote: LocalStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    local = tmp_path / "run"
    write_step(local, 3)
    write_step(local, 4)
    monkeypatch.setattr("prime_rl.trainer.ckpt_sync.UPLOAD_STALL_SECONDS", 0)
    make_sync(remote, local, node_rank=1, num_nodes=2).upload(4)
    commands = queue.Queue()
    for line in ("upload 3", "upload 4", "exit"):
        commands.put(line)

    _run_commands(make_sync(remote, local, num_nodes=2), commands, StringIO())

    assert get_remote_steps(remote)[1] == {4}


def test_pull_on_every_node_then_commit_restores_the_step(tmp_path: Path, remote: LocalStore) -> None:
    write_step(tmp_path / "run", 3)
    make_sync(remote, tmp_path / "run").upload(3)
    nodes = [make_sync(remote, tmp_path / "fresh", node_rank=n, num_nodes=2) for n in range(2)]

    answers = [node.pull(3) for node in nodes]
    pulled = read_step(tmp_path / "fresh", 3)
    answers.append(nodes[0].commit(3))

    assert (answers, "trainer/.metadata" in pulled, read_step(tmp_path / "fresh", 3)) == (
        ["pulled 3", "pulled 3", "committed 3"],
        False,
        read_step(tmp_path / "run", 3),
    )


def test_sync_process_survives_missing_shard(tmp_path: Path, remote: LocalStore) -> None:
    local = tmp_path / "run"
    write_step(local, 120)
    write_step(local, 140)
    (get_step_path(local, 120) / "trainer" / "__1_0.distcp").unlink()
    args = [sys.executable, "-m", "prime_rl.trainer.ckpt_sync", f"file://{tmp_path}/remote", str(local)]

    result = subprocess.run(
        [*args, "--node-rank=0", "--num-nodes=1", "--ranks-per-node=2", "--report-progress"],
        input="upload 120\nflush\nupload 140\nflush\nexit\n",
        capture_output=True,
        text=True,
        check=True,
    )

    replies = SyncReplies(0, 1, None)
    progress = []
    replies.consume(result.stdout.splitlines(), progress.append)
    assert replies.released() == {120}
    assert replies.answers.get_nowait() == "upload failed 120"
    assert replies.answers.get_nowait() == "flushed"
    assert any(sample and sample["step"] == 140 for sample in progress)
    assert get_remote_steps(remote)[1] == {140}
    assert not list(local.rglob(".sync_progress.json"))


def test_step_commits_only_once_every_node_uploaded(tmp_path: Path, remote: LocalStore) -> None:
    write_step(tmp_path / "run", 3)
    nodes = [make_sync(remote, tmp_path / "run", node_rank=n, num_nodes=2) for n in range(2)]

    nodes[1].upload(3)
    committed_after_node_1 = get_remote_steps(remote)[1]
    nodes[0].upload(3)

    assert (committed_after_node_1, get_remote_steps(remote)[1]) == (set(), {3})


def test_upload_skips_shards_its_metadata_does_not_list(tmp_path: Path, remote: LocalStore) -> None:
    # Left by a cut-off save of the step with four ranks: no node of this world uploads it, so node 0 must not wait
    write_step(tmp_path / "run", 3)
    (get_step_path(tmp_path / "run", 3) / "trainer/__3_0.distcp").write_bytes(b"stale shard")

    make_sync(remote, tmp_path / "run").upload(3)

    assert sorted(meta["path"] for meta in obstore.list(remote).collect()) == sorted(
        f"step_3/{name}" for name in read_step(tmp_path / "run", 3) if name != "trainer/__3_0.distcp"
    )


def test_delete_commands_remove_a_step_from_remote_or_disk(tmp_path: Path, remote: LocalStore) -> None:
    sync = make_sync(remote, tmp_path / "run")
    for step in (1, 2):
        write_step(tmp_path / "run", step)
        sync.upload(step)

    sync.delete_remote(1)
    sync.delete_local(2)

    assert (get_remote_steps(remote), [p.name for p in (tmp_path / "run").iterdir()]) == (({2}, {2}), ["step_1"])


def test_weights_first_upload_commits_weights_metadata_before_optimizer_shards(
    tmp_path: Path, remote: LocalStore
) -> None:
    from unittest.mock import patch

    step_dir = get_step_path(tmp_path / "run", 5)
    trainer_dir = step_dir / "trainer"
    trainer_dir.mkdir(parents=True)
    (step_dir / "config.json").write_bytes(b"{}")
    (trainer_dir / "mapping.json").write_bytes(b'{"prefix":"app.model.","tensors":{}}')
    (trainer_dir / "__0_0.distcp").write_bytes(b"model-shard-0")
    (trainer_dir / "__1_0.distcp").write_bytes(b"model-shard-1")
    (trainer_dir / "__0_1.distcp").write_bytes(b"optim-shard-0")
    (trainer_dir / "__1_1.distcp").write_bytes(b"optim-shard-1")
    meta = pickle.dumps(
        Metadata(
            state_dict_metadata={},
            storage_data={
                MetadataIndex("app.model.layers.0.weight"): _StorageInfo("__0_0.distcp", 0, 13),
                MetadataIndex("app.model.layers.1.weight"): _StorageInfo("__1_0.distcp", 0, 13),
                MetadataIndex("app.optimizer.state.0"): _StorageInfo("__0_1.distcp", 0, 13),
                MetadataIndex("app.optimizer.state.1"): _StorageInfo("__1_1.distcp", 0, 13),
            },
        )
    )
    (trainer_dir / ".metadata").write_bytes(meta)

    seen_events: list[str] = []
    orig_put_async = obstore.put_async
    orig_put = obstore.put

    async def tracked_put_async(store, path, file, **kwargs):
        seen_events.append(path)
        return await orig_put_async(store, path, file, **kwargs)

    def tracked_put(store, path, file, **kwargs):
        seen_events.append(path)
        return orig_put(store, path, file, **kwargs)

    sync = CheckpointSync(remote, tmp_path / "run", node_rank=0, num_nodes=1, ranks_per_node=2)
    with (
        patch.object(obstore, "put_async", side_effect=tracked_put_async),
        patch.object(obstore, "put", side_effect=tracked_put),
    ):
        sync.upload(5)

    assert seen_events.index("step_5/trainer/.metadata.uploading") < seen_events.index("step_5/trainer/__0_0.distcp")
    assert seen_events.index("step_5/trainer/__0_0.distcp") < seen_events.index("step_5/trainer/weights.metadata")
    assert seen_events.index("step_5/trainer/__1_0.distcp") < seen_events.index("step_5/trainer/weights.metadata")
    assert seen_events.index("step_5/trainer/weights.metadata") < seen_events.index("step_5/trainer/__0_1.distcp")
    assert seen_events.index("step_5/trainer/__1_1.distcp") < seen_events.index("step_5/trainer/.metadata")

    final_keys = {m["path"] for m in obstore.list(remote, prefix="step_5/").collect()}
    assert "step_5/trainer/.metadata" in final_keys
    assert "step_5/trainer/weights.metadata" not in final_keys
    assert "step_5/trainer/.metadata.uploading" not in final_keys


def test_delete_remote_step_1_does_not_touch_step_10(tmp_path: Path, remote: LocalStore) -> None:
    sync = make_sync(remote, tmp_path / "run")
    for step in (1, 10):
        write_step(tmp_path / "run", step)
        sync.upload(step)

    sync.delete_remote(1)

    assert get_remote_steps(remote) == ({10}, {10})


def test_trainer_pull_skips_orchestrator_and_remove_uncommitted_preserves_orchestrator(
    tmp_path: Path, remote: LocalStore
) -> None:
    write_step(tmp_path / "run", 3)
    make_sync(remote, tmp_path / "run").upload(3)
    obstore.put(remote, "step_3/orchestrator/progress.pt", b"orch-3")
    obstore.put(remote, "step_4/orchestrator/progress.pt", b"orch-4")
    obstore.put(remote, "step_4/trainer/__0_0.distcp", b"partial-trainer")

    sync = make_sync(remote, tmp_path / "fresh")
    sync.remove_uncommitted()
    sync.pull(3)
    sync.commit(3)

    assert not (tmp_path / "fresh" / "step_3" / "orchestrator").exists()
    remaining = {meta["path"] for meta in obstore.list(remote, prefix="step_4/").collect()}
    assert remaining == {"step_4/orchestrator/progress.pt"}
    # Orchestrator-only remote steps must not show up in trainer step listings (e.g. /v1/checkpoints).
    assert get_remote_steps(remote) == ({3}, {3})


def test_remote_steps_ignore_keys_outside_step_dirs(tmp_path: Path, remote: LocalStore) -> None:
    write_step(tmp_path / "run", 3)
    make_sync(remote, tmp_path / "run").upload(3)
    obstore.put(remote, "README.md", b"checkpoints")

    assert get_remote_steps(remote) == ({3}, {3})


def test_remove_uncommitted_drops_steps_without_metadata(tmp_path: Path, remote: LocalStore) -> None:
    write_step(tmp_path / "run", 3)
    make_sync(remote, tmp_path / "run").upload(3)
    obstore.delete(remote, "step_3/trainer/.metadata")

    make_sync(remote, tmp_path / "run").remove_uncommitted()

    assert obstore.list(remote).collect() == []


@pytest.mark.parametrize(
    ("commands", "expected_stdout", "expected_exit_code", "expected_steps"),
    [
        ("upload 3\npull 3\nexit\n", "pulled 3\n", 0, {3}),
        ("upload 3\nflush\nexit\n", "flushed\n", 0, {3}),
        # deletions run after the upload queued before them
        ("upload 3\ndelete-remote 3\nexit\n", "", 0, set()),
        # step 4 is not on disk, so its .metadata cannot be uploaded
        ("upload 4\nexit\n", "", 1, set()),
        # the trainer died: stdin closed before exit
        ("upload 3\n", "", 1, None),
    ],
)
def test_process_answers_commands_and_exits(
    tmp_path: Path,
    remote: LocalStore,
    commands: str,
    expected_stdout: str,
    expected_exit_code: int,
    expected_steps: set[int] | None,
) -> None:
    write_step(tmp_path / "run", 3)
    args = [sys.executable, "-m", "prime_rl.trainer.ckpt_sync", f"file://{tmp_path}/remote", str(tmp_path / "run")]

    result = subprocess.run(
        [*args, "--node-rank=0", "--num-nodes=1", "--ranks-per-node=2"],
        input=commands,
        capture_output=True,
        text=True,
    )

    assert (result.stdout, result.returncode) == (expected_stdout, expected_exit_code), result.stderr
    if expected_steps is not None:
        assert get_remote_steps(remote)[1] == expected_steps
