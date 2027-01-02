"""HF<->PrimeRL weight conversion for the Nemotron Shortcut text model.

* The checkpoint stores each expert projection stacked over the experts, in PrimeRL's layout, so MoE layers only rename.
* The shared expert sits on the decoder layer, not in the MoE: the two read different states.
* GDP's ``A_log`` and ``dt_bias`` sit on a decay submodule (``mixer.decay.A_log``), which stays in FP32.
* The vision tower and its projector are left to inference. The MTP head is dropped.
"""

from torch import Tensor

from prime_rl.trainer.models.conversion_ops import ConvOp, Drop, Passthrough, PrefixRename, Rename
from prime_rl.trainer.models.nemotron4.configuration_nemotron4 import (
    GDP_LAYER_TYPES,
    SHORTCUT_MOE_LAYER_TYPES,
    Nemotron4Config,
    Nemotron4TextConfig,
)


def conversion_chain(config: Nemotron4Config | Nemotron4TextConfig) -> list[ConvOp]:
    text_config = getattr(config, "text_config", config)
    model_prefix = "model.language_model" if hasattr(config, "text_config") else "model"
    ops: list[ConvOp] = [
        Passthrough("model.vision_tower.", is_prefix=True),
        Passthrough("model.multi_modal_projector.", is_prefix=True),
        Passthrough("model.video_patch_conv.", is_prefix=True),
        Drop(f"{model_prefix}.mtp.", is_prefix=True),
    ]
    for layer_idx, layer_type in enumerate(text_config.layer_types):
        prefix = f"{model_prefix}.layers.{layer_idx}"
        if layer_type in GDP_LAYER_TYPES:
            for tensor in ("A_log", "dt_bias"):
                ops.append(Rename(f"{prefix}.mixer.{tensor}", f"{prefix}.mixer.decay.{tensor}"))
        if layer_type in SHORTCUT_MOE_LAYER_TYPES:
            ops.extend(
                [
                    Rename(f"{prefix}.moe.gate.weight", f"{prefix}.mlp.router.gate.weight"),
                    Rename(f"{prefix}.moe.gate.e_score_correction_bias", f"{prefix}.mlp.router.selection_bias"),
                    Rename(f"{prefix}.moe.experts.up_proj", f"{prefix}.mlp.experts.up_proj"),
                    Rename(f"{prefix}.moe.experts.down_proj", f"{prefix}.mlp.experts.down_proj"),
                    PrefixRename(f"{prefix}.moe.shared_experts.", f"{prefix}.shared_expert."),
                    PrefixRename(f"{prefix}.moe.fc1_latent_proj.", f"{prefix}.mlp.fc1_latent_proj."),
                    PrefixRename(f"{prefix}.moe.fc2_norm.", f"{prefix}.mlp.fc2_norm."),
                    PrefixRename(f"{prefix}.moe.fc2_latent_proj.", f"{prefix}.mlp.fc2_latent_proj."),
                ]
            )
    return ops


def is_hf_state_dict(state_dict: dict[str, Tensor]) -> bool:
    return any(".moe.gate." in name or name.endswith("mixer.A_log") for name in state_dict)


def is_prime_state_dict(state_dict: dict[str, Tensor]) -> bool:
    return any(".mlp.router." in name or name.endswith("mixer.decay.A_log") for name in state_dict)


__all__ = ["conversion_chain", "is_hf_state_dict", "is_prime_state_dict"]
