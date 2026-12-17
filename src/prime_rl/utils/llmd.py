import os
from pathlib import Path

# scripts/install_llmd.sh installs epp, envoy and pd-sidecar here.
LLMD_BIN_DIR = Path(__file__).resolve().parents[3] / "third_party" / "llmd" / "bin"
LLMD_POOL = "prime-rl"


def llmd_env() -> dict[str, str]:
    """The current environment, with the llm-d binaries on ``PATH``."""
    return {**os.environ, "PATH": f"{LLMD_BIN_DIR}{os.pathsep}{os.environ.get('PATH', '')}"}
