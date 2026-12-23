"""Lightweight launcher for the online evals of an ``sft`` run.

``prime_rl.eval.online`` imports torch, vLLM and transformers, which read some of their environment at import. The
process sets up its environment (``start_component``) before it imports them.
"""

from prime_rl.configs.components.online_eval import SFTOnlineEvalConfig
from prime_rl.utils.config import cli
from prime_rl.utils.startup import start_component


def main():
    config = cli(SFTOnlineEvalConfig)
    start_component("OnlineEvals", config)
    from prime_rl.eval.online import run

    run(config)


if __name__ == "__main__":
    main()
