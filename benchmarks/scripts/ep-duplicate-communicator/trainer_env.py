"""Print the trainer's launch environment for a resolved trainer.json as shell exports, as the launcher sets it."""

import argparse
import json
import shlex
from pathlib import Path

from prime_rl.utils.process import DEFAULT_COMMON_ENV_VARS, DEFAULT_TRAINER_ENV_VARS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="resolved trainer.json")
    args = parser.parse_args()
    env = DEFAULT_COMMON_ENV_VARS | DEFAULT_TRAINER_ENV_VARS | json.loads(args.config.read_text())["env_vars"]
    print("\n".join(f"export {key}={shlex.quote(str(value))}" for key, value in env.items()))


if __name__ == "__main__":
    main()
