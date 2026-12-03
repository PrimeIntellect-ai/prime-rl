import json
import os
import signal
import socket
import sys
import threading
import time
from pathlib import Path

from prime_rl.configs.modelexpress_server import ModelExpressServerConfig
from prime_rl.entrypoints.modelexpress_server import serve_modelexpress
from prime_rl.utils.config import cli
from prime_rl.utils.process import wait_for_port


def test_modelexpress_server_config_reads_trainer_json(tmp_path: Path):
    trainer_json = tmp_path / "trainer.json"
    trainer_json.write_text(
        json.dumps(
            {
                "output_dir": "/volume/run",
                "weight_broadcast": {"type": "modelexpress", "port": 9000},
            }
        )
    )
    cfg = cli(
        ModelExpressServerConfig,
        args=["@", trainer_json.as_posix(), "--log-dir", (tmp_path / "state").as_posix()],
    )
    assert cfg.resolved_port == 9000
    assert cfg.log_dir == tmp_path / "state"
    assert ModelExpressServerConfig().resolved_port == 8001


def test_wait_for_port_returns_once_listening():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
        srv.bind(("127.0.0.1", 0))
        port = srv.getsockname()[1]
        srv.listen(1)
        wait_for_port("127.0.0.1", port, timeout=5)


def test_serve_modelexpress_exits_0_on_sigterm_and_1_on_child_exit(tmp_path: Path, monkeypatch):
    def _fake_start(processes, port, log_dir, base_env):
        processes.start("valkey", [sys.executable, "-c", "import time; time.sleep(60)"], base_env, log_dir / "v.log")
        processes.start(
            "modelexpress", [sys.executable, "-c", "import time; time.sleep(60)"], base_env, log_dir / "m.log"
        )

    monkeypatch.setattr("prime_rl.entrypoints.modelexpress_server.start_modelexpress", _fake_start)
    cfg = ModelExpressServerConfig(log_dir=tmp_path / "term")

    def _send_term():
        time.sleep(0.2)
        os.kill(os.getpid(), signal.SIGTERM)

    t = threading.Thread(target=_send_term, daemon=True)
    t.start()
    assert serve_modelexpress(cfg) == 0
    t.join()

    def _fake_crash(processes, port, log_dir, base_env):
        processes.start("valkey", [sys.executable, "-c", "import time; time.sleep(60)"], base_env, log_dir / "v.log")
        processes.start("modelexpress", [sys.executable, "-c", "import sys; sys.exit(0)"], base_env, log_dir / "m.log")

    monkeypatch.setattr("prime_rl.entrypoints.modelexpress_server.start_modelexpress", _fake_crash)
    assert serve_modelexpress(ModelExpressServerConfig(log_dir=tmp_path / "crash")) == 1
