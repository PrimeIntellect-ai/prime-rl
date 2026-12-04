"""Lightweight launcher for the RL trainer.

Defers heavy ML imports (torch, transformers, torchtitan, prime_rl.trainer.*)
until after ``cli()`` parses CLI args, so ``trainer --help`` short-circuits in ``cli()`` and returns in ~0.5 s instead of ~10 s.

The actual training implementation lives in ``prime_rl.trainer.rl.train``,
which is also runnable as ``python -m prime_rl.trainer.rl.train`` (used by
the ``rl`` launcher under torchrun).
"""

from prime_rl.configs.components.trainer import TrainerConfig
from prime_rl.utils.config import check_mode, cli
from prime_rl.utils.process import set_proc_title


def main():
    set_proc_title("Trainer")
    check_mode("trainer")
    config = cli(TrainerConfig)
    from prime_rl.trainer.rl.train import train

    train(config)


if __name__ == "__main__":
    main()
