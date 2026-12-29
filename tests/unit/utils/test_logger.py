import json
import subprocess
import sys


def test_json_logger_drains_fatal_error_on_exit():
    code = """
from prime_rl.utils.logger import setup_logger
from prime_rl.utils.utils import clean_exit

@clean_exit
def run():
    raise RuntimeError("worker failed")

setup_logger(json_logging=True)
run()
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=10)
    assert result.returncode == 1, result.stderr
    assert result.stdout, "Missing fatal log on stdout"
    entry = json.loads(result.stdout)
    assert entry["level"] == "ERROR"
    assert "Traceback (most recent call last)" in entry["exception"]
    assert "RuntimeError: worker failed" in entry["exception"]
