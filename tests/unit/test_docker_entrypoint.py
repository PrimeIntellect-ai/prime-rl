import os
import subprocess
from pathlib import Path

import pytest

ENTRYPOINT = Path(__file__).parents[2] / "scripts" / "docker-entrypoint.sh"

# Fails the first $FAILURES calls of the subcommand $FLAKY, as while the pod has no DNS.
GIT = """#!/bin/bash
if [ "$1" = init ]; then mkdir -p "${@: -1}"; exit; fi
if [[ " $* " == *" $FLAKY "* ]]; then
    echo x >> "$CALLS"
    [ "$(wc -l < "$CALLS")" -gt "$FAILURES" ] || { echo "Could not resolve host: github.com" >&2; exit 128; }
fi
"""


@pytest.mark.parametrize("flaky", ["fetch", "submodule update"])
@pytest.mark.parametrize(("failures", "calls", "starts"), [(0, 1, True), (4, 5, True), (5, 5, False)])
def test_source_overlay_retries_the_network(tmp_path, flaky, failures, calls, starts):
    for name, script in {"git": GIT, "uv": "#!/bin/bash\n", "sleep": "#!/bin/bash\n"}.items():
        (tmp_path / name).write_text(script)
        (tmp_path / name).chmod(0o755)
    env = {
        "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
        "PRIME_RL_REF": f"test/{tmp_path.name}",
        "FLAKY": flaky,
        "FAILURES": str(failures),
        "CALLS": str(tmp_path / "calls"),
    }
    result = subprocess.run(["bash", ENTRYPOINT, "echo", "role started"], env=env, capture_output=True, text=True)

    assert (tmp_path / "calls").read_text().count("x") == calls, result.stderr
    assert ("role started" in result.stdout) == starts
    assert (result.returncode == 0) == starts
