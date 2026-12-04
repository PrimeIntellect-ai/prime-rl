import types
from pathlib import Path

import pytest

from prime_rl.configs.entrypoints.eval import EvalConfig
from prime_rl.configs.entrypoints.inference import InferenceConfig
from prime_rl.entrypoints.attempt import start_attempt, write_bundle
from prime_rl.entrypoints.node_agent import ADMIN_TOKEN_VAR, Launch, admin_token
from prime_rl.utils.pathing import RUN_ID_FILE, check_run_dir, get_launcher_dir, prepare_run


def run_config(tmp_path: Path, *, clean: bool = False):
    return types.SimpleNamespace(run_dir=tmp_path / "run", output_dir=tmp_path, clean=clean, resume=None)


def used(run_dir: Path) -> Path:
    (run_dir / "checkpoints" / "step_1").mkdir(parents=True)
    return run_dir / "checkpoints" / "step_1"


def test_a_used_run_dir_fails_at_submit_unless_the_run_cleans_it(tmp_path):
    config = run_config(tmp_path)
    used(config.run_dir)
    with pytest.raises(FileExistsError):
        check_run_dir(config)
    check_run_dir(run_config(tmp_path, clean=True))
    assert (config.run_dir / "checkpoints").exists()


def test_a_clean_run_empties_its_run_dir_once_per_submission_and_keeps_its_launch_files(tmp_path, monkeypatch):
    config = run_config(tmp_path, clean=True)
    bundle = get_launcher_dir(config.run_dir) / "bundles"
    bundle.mkdir(parents=True)
    step = used(config.run_dir)

    monkeypatch.setenv("PRL_RUN_ID", "run-1")
    prepare_run(config)
    assert not step.exists() and bundle.exists()
    assert (get_launcher_dir(config.run_dir) / RUN_ID_FILE).read_text() == "run-1"

    # A restarted attempt of the same submission keeps what the first attempt wrote.
    used(config.run_dir)
    prepare_run(config)
    assert step.exists()

    monkeypatch.setenv("PRL_RUN_ID", "run-2")
    prepare_run(config)
    assert not step.exists()


def test_a_run_without_clean_refuses_a_used_run_dir_on_its_first_attempt_only(tmp_path, monkeypatch):
    config = run_config(tmp_path)
    monkeypatch.setenv("PRL_RUN_ID", "run-1")
    prepare_run(config)
    used(config.run_dir)
    prepare_run(config)
    monkeypatch.setenv("PRL_RUN_ID", "run-2")
    with pytest.raises(FileExistsError):
        prepare_run(config)


def test_a_run_on_several_nodes_needs_its_token_from_the_launcher():
    launch = Launch.model_validate(
        {
            "version": 1,
            "init": {"command": ["true"], "config": "rl.json"},
            "components": {
                "engine": {
                    "role": "engine",
                    "command": ["engine"],
                    "kind": "service",
                    "admin_token": {"checks": "TOKEN"},
                }
            },
        }
    )
    assert admin_token(launch, {"TOKEN": "secret"}, 2) == "secret"
    assert admin_token(launch, {ADMIN_TOKEN_VAR: "secret"}, 2) == "secret"
    assert admin_token(launch, {}, 1)
    with pytest.raises(ValueError, match="needs its admin token"):
        admin_token(launch, {}, 2)


def test_each_submission_launches_from_a_bundle_of_its_own(tmp_path, monkeypatch):
    config = InferenceConfig(output_dir=tmp_path)
    monkeypatch.setenv("PRL_RUN_ID", "run-1")
    first = write_bundle(config, tmp_path)
    monkeypatch.setenv("PRL_RUN_ID", "run-2")
    second = write_bundle(config, tmp_path)
    assert first != second and (first / "launch.json").is_file() and (second / "launch.json").is_file()


def test_the_init_step_of_an_eval_prepares_its_run_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("PRL_RUN_ID", "run-1")
    config = EvalConfig.model_validate(
        {"source": [{"env": {"taskset": {"id": "reverse-text"}}}], "output_dir": tmp_path}
    )
    config_dir, _ = start_attempt(config, write_bundle(config, config.run_dir))
    assert (config_dir / "launch.json").is_file()
    assert (get_launcher_dir(config.run_dir) / RUN_ID_FILE).read_text() == "run-1"
