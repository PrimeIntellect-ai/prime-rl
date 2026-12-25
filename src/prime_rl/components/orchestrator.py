"""Lightweight launcher for the orchestrator.

Defers heavy ML imports (verifiers, transformers, pandas, prime_rl.trainer.*)
until after ``cli()`` parses CLI args, so ``orchestrator --help`` short-circuits
in ``cli()`` and returns in ~0.5 s instead of ~9 s.

The actual orchestrator implementation lives in
``prime_rl.orchestrator.orchestrator``, which is also runnable as
``python -m prime_rl.orchestrator.orchestrator``.
"""

import asyncio

from prime_rl.configs.components.orchestrator import OrchestratorConfig
from prime_rl.utils.config import check_mode, cli
from prime_rl.utils.startup import start_component


def main():
    check_mode("orchestrator")
    config = cli(OrchestratorConfig)
    start_component("Orchestrator", config)
    from prime_rl.orchestrator.orchestrator import run_orchestrator

    asyncio.run(run_orchestrator(config))


if __name__ == "__main__":
    main()
