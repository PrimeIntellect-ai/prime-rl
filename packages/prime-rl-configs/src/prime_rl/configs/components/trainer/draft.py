from pathlib import Path

from pydantic import Field

from prime_rl.configs.base import BaseConfig


class DraftConfig(BaseConfig):
    """Train a DFlash drafter (z-lab's layout, as vLLM serves it) next to the policy, on the policy's hidden states.
    The drafter shares the policy's embedding and LM head, which it does not train, and has its own AdamW, learning
    rate and gradient clipping."""

    path: Path
    """The served drafter: a directory with z-lab's ``config.json`` and ``model.safetensors``. Training starts from
    these weights. ``config.json`` gives the architecture and ``dflash_config.target_layer_ids``, the policy layers
    whose outputs the drafter reads (id i is the output of decoder layer i), and is copied unchanged into every
    published drafter, so it passes vLLM's draft swap check."""

    lr: float = Field(gt=0)
    """Peak learning rate of the drafter. The scheduler scales it as it scales ``optim.lr``."""

    num_anchors: int = Field(ge=1)
    """Blocks drafted per micro batch, at anchors sampled among the tokens whose next token is in the loss mask."""

    gamma: float = Field(gt=0)
    """Decay of the loss over a block: proposal k weighs exp(-(k - 1) / gamma)."""

    chunk_size: int = Field(ge=1)
    """Blocks per chunk of the cross-entropy of each block slot through the LM head, which materializes one chunk's
    logits at a time."""

    publish_interval: int = Field(ge=1)
    """Publish the drafter to ``draft/step_N`` in the run directory every this many steps, and at the last step.
    The orchestrator, with ``speculative_decoding.follow_trainer``, serves the newest one."""
