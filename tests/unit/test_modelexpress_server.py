import os
import signal
import socket
import sys
import threading
import time
from pathlib import Path

from prime_rl.configs.components.modelexpress_server import ModelExpressServerConfig
from prime_rl.entrypoints.modelexpress_server import serve_modelexpress
from prime_rl.utils.process import wait_for_port


def test_wait_for_port_returns_once_listening():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
        srv.bind(("127.0.0.1", 0))
        port = srv.getsockname()[1]
        srv.listen(1)
        wait_for_port("127.0.0.1", port, timeout=5)


def test_serve_modelexpress_exits_143_on_sigterm_and_1_on_child_exit(tmp_path: Path, monkeypatch):
    def _fake_start(processes, port, log_dir, base_env):
        processes.start("valkey", [sys.executable, "-c", "import time; time.sleep(60)"], base_env, log_dir / "v.log")
        processes.start(
            "modelexpress", [sys.executable, "-c", "import time; time.sleep(60)"], base_env, log_dir / "m.log"
        )

    monkeypatch.setattr("prime_rl.entrypoints.modelexpress_server.start_modelexpress", _fake_start)
    cfg = ModelExpressServerConfig(port=8001, log_dir=tmp_path / "term")

    def _send_term():
        time.sleep(0.2)
        os.kill(os.getpid(), signal.SIGTERM)

    t = threading.Thread(target=_send_term, daemon=True)
    t.start()
    assert serve_modelexpress(cfg) == 128 + signal.SIGTERM
    t.join()

    def _fake_crash(processes, port, log_dir, base_env):
        processes.start("valkey", [sys.executable, "-c", "import time; time.sleep(60)"], base_env, log_dir / "v.log")
        processes.start("modelexpress", [sys.executable, "-c", "import sys; sys.exit(0)"], base_env, log_dir / "m.log")

    monkeypatch.setattr("prime_rl.entrypoints.modelexpress_server.start_modelexpress", _fake_crash)
    assert serve_modelexpress(ModelExpressServerConfig(port=8001, log_dir=tmp_path / "crash")) == 1
