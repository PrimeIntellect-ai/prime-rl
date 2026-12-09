import itertools

import torch
import torch.distributed as dist
from torch import Tensor, nn

from prime_rl.trainer.models.base import PreTrainedModelPrimeRL, TextModelOutput, count_active_params
from prime_rl.trainer.models.layers.attn import ATTN_IMPL2CLASS, AttentionConfig
from prime_rl.trainer.models.layers.fla_ops import prepare_chunk_indices
from prime_rl.trainer.models.layers.lm_head import PrimeLmOutput, TokenSupport, VanillaOutputLinear
from prime_rl.trainer.models.layers.mlp import FeedForward
from prime_rl.trainer.models.layers.moe import GroupedExperts, MoE, TokenChoiceTopKRouter
from prime_rl.trainer.models.layers.norms import RMSNorm, RMSNormConfig
from prime_rl.trainer.models.nemotron_h.configuration_nemotron_h import NemotronHConfig, NemotronHOmniConfig
from prime_rl.trainer.models.nemotron_h.converting_nemotron_h import (
    conversion_chain,
    is_hf_state_dict,
    is_prime_state_dict,
)
from prime_rl.trainer.models.nemotron_h.mamba import NemotronHMamba2
from prime_rl.trainer.models.nemotron_h.vision import (
    NemotronHOmniVisionModel,
    RadioBlock,
    RadioClsToken,
    RadioPatchGenerator,
    RadioSpec,
    materialize_nemotron_omni_images,
)
from prime_rl.transports.batch import MMRefs
from prime_rl.utils.cp import shard_for_cp
from prime_rl.utils.sequence import get_cu_seqlens_from_seq_lens


class NemotronHMoE(MoE):
    def __init__(
        self,
        *,
        hidden_size: int,
        latent_size: int,
        projection_bias: bool,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.fc1_latent_proj = nn.Linear(hidden_size, latent_size, bias=projection_bias)
        self.fc2_latent_proj = nn.Linear(latent_size, hidden_size, bias=projection_bias)

    def prepare_expert_input(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.fc1_latent_proj(hidden_states)

    def prepare_expert_output(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.fc2_latent_proj(hidden_states)


class NemotronHDecoderLayer(nn.Module):
    def __init__(self, config: NemotronHConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_type = config.layer_types[layer_idx]
        self.norm = RMSNorm(RMSNormConfig(hidden_size=config.hidden_size, eps=config.layer_norm_epsilon))

        if self.layer_type == "linear_attention":
            self.mamba = NemotronHMamba2(config)
        elif self.layer_type == "full_attention":
            self.self_attn = ATTN_IMPL2CLASS[config._attn_implementation](
                AttentionConfig(
                    hidden_size=config.hidden_size,
                    head_dim=config.head_dim,
                    num_attention_heads=config.num_attention_heads,
                    num_key_value_heads=config.num_key_value_heads,
                    is_causal=True,
                    attention_bias=config.attention_bias,
                    output_bias=config.attention_bias,
                    use_qk_norm=False,
                    rms_norm_eps=config.layer_norm_epsilon,
                )
            )
        elif self.layer_type == "moe":
            router = TokenChoiceTopKRouter(
                dim=config.hidden_size,
                num_experts=config.n_routed_experts,
                top_k=config.num_experts_per_tok,
                score_func="sigmoid",
                route_norm=config.norm_topk_prob,
                route_scale=config.routed_scaling_factor,
                selection_bias=True,
                topk_sorted=False,
            )
            expert_size = config.moe_latent_size or config.hidden_size
            experts = GroupedExperts(
                dim=expert_size,
                hidden_dim=config.moe_intermediate_size,
                num_experts=config.n_routed_experts,
                expert_type="non_gated",
                activation=config.mlp_hidden_act,
                bias=config.mlp_bias,
            )
            experts.init_weights(config.initializer_range)
            shared_expert = FeedForward(
                dim=config.hidden_size,
                hidden_dim=config.moe_shared_expert_intermediate_size,
                expert_type="non_gated",
                activation=config.mlp_hidden_act,
                bias=config.mlp_bias,
            )
            moe_kwargs = {
                "router": router,
                "experts": experts,
                "shared_expert": shared_expert,
                "score_before_experts": False,
                "load_balance_coeff": config.load_balance_coeff,
            }
            if config.moe_latent_size is None:
                self.mlp = MoE(**moe_kwargs)
            else:
                self.mlp = NemotronHMoE(
                    hidden_size=config.hidden_size,
                    latent_size=config.moe_latent_size,
                    projection_bias=config.mlp_bias,
                    **moe_kwargs,
                )

    @property
    def is_token_local(self) -> bool:
        """Every op in the block is independent per position, so each token's output depends on that token alone
        (see ``TokenChunkedCheckpointWrapper``). True for the MoE layers, which are norm, MoE and residual only."""
        return self.layer_type == "moe"

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        chunk_indices: torch.Tensor,
        max_seqlen: int,
        routed_experts: torch.Tensor | None = None,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.norm(hidden_states)

        if self.layer_type == "linear_attention":
            hidden_states = self.mamba(hidden_states, cu_seqlens, chunk_indices)
        elif self.layer_type == "full_attention":
            hidden_states, _ = self.self_attn(
                hidden_states=hidden_states,
                cu_seqlens=cu_seqlens,
                max_seqlen=max_seqlen,
            )
        else:
            hidden_states = self.mlp(hidden_states, routed_experts=routed_experts)
        return residual + hidden_states


class NemotronHPreTrainedModel(PreTrainedModelPrimeRL):
    config: NemotronHConfig | NemotronHOmniConfig

    @classmethod
    def keep_in_fp32_for_weight_transfer(cls, name: str) -> bool:
        return name.endswith(("mamba.A_log", "mamba.D", "mlp.router.selection_bias"))

    @classmethod
    def is_hf_state_dict(cls, state_dict: dict[str, Tensor]) -> bool:
        return is_hf_state_dict(state_dict)

    @classmethod
    def is_prime_state_dict(cls, state_dict: dict[str, Tensor]) -> bool:
        return is_prime_state_dict(state_dict)

    @classmethod
    def conversion_chain(cls, config: NemotronHConfig | NemotronHOmniConfig):
        return conversion_chain(config)

    def _init_weights(self, module: nn.Module) -> None:
        super()._init_weights(module)
        if isinstance(module, NemotronHMamba2):
            module.reset_parameters()
        elif isinstance(module, RadioPatchGenerator):
            nn.init.normal_(module.pos_embed, std=0.02)
        elif isinstance(module, RadioClsToken):
            nn.init.normal_(module.token, std=0.02)
        elif isinstance(module, RadioBlock):
            nn.init.ones_(module.ls1)
            nn.init.ones_(module.ls2)

    @classmethod
    def convert_adapter_to_hf(cls, state_dict: dict[str, Tensor]) -> dict[str, Tensor]:
        import re

        for name in list(state_dict):
            hf_name = re.sub(r"(\.layers\.\d+)\.(?:self_attn|mlp|mamba)\.", r"\1.mixer.", name)
            if hf_name != name:
                state_dict[hf_name] = state_dict.pop(name)
        return state_dict


class NemotronHModel(NemotronHPreTrainedModel):
    def __init__(self, config: NemotronHConfig, omni_config: NemotronHOmniConfig | None = None) -> None:
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            NemotronHDecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)
        )
        self.norm = RMSNorm(RMSNormConfig(hidden_size=config.hidden_size, eps=config.layer_norm_epsilon))
        if omni_config is not None:
            # The frozen RADIO tower and its projector, built only for an omni config with vision on (`model.visual`
            # is where the trainer looks for the encoder). It lives here, not on the causal LM, because the injected
            # prime LM head forward calls this module directly. Text-only models have no `visual` attribute.
            self.visual = NemotronHOmniVisionModel(omni_config)

    def embed_images(
        self,
        input_ids: torch.LongTensor,
        pixel_values: torch.Tensor | None,
        image_grid_hw: torch.Tensor | None,
        image_positions: torch.Tensor | None,
    ) -> torch.Tensor:
        """Token embeddings with each image's embeddings at its ``<image>`` positions. Every rank runs the vision
        tower for every micro batch, a dummy image for text-only ones, so the encoder's FSDP collectives match."""
        visual = self.visual
        inputs_embeds = self.embed_tokens(input_ids)
        has_images = pixel_values is not None and pixel_values.shape[0] > 0
        if not has_images:
            pixel_values, image_grid_hw = visual.dummy_inputs(inputs_embeds.device)
        trainable = torch.is_grad_enabled() and any(param.requires_grad for param in visual.parameters())
        if has_images and not trainable and self.cp_context.cp_enabled:
            # Every CP rank holds the whole multimodal micro batch: each encodes a share of its images.
            image_embeds = self._encode_images_across_cp(visual, pixel_values, image_grid_hw).to(inputs_embeds.dtype)
        else:
            with torch.set_grad_enabled(trainable):
                image_embeds = visual(pixel_values, image_grid_hw).to(inputs_embeds.dtype)
        if not has_images:
            return inputs_embeds + image_embeds.sum() * 0.0 if trainable else inputs_embeds
        if image_positions.numel() != image_embeds.shape[0]:
            raise ValueError(f"{image_positions.numel()} image positions for {image_embeds.shape[0]} image embeddings")
        torch._assert_async((input_ids[0, image_positions] == visual.spec.image_token_id).all())
        return inputs_embeds.index_put((torch.zeros_like(image_positions), image_positions), image_embeds)

    @torch.no_grad()
    def _encode_images_across_cp(
        self, visual: NemotronHOmniVisionModel, pixel_values: torch.Tensor, image_grid_hw: torch.Tensor
    ) -> torch.Tensor:
        """The frozen tower's embeddings of all images, each CP rank encoding a patch-balanced share and all-gathering
        the rest. Every rank calls the tower once (a dummy image when it has no share), so its collectives match."""
        rank, world_size, group = self.cp_context.cp_rank, self.cp_context.cp_world_size, self.cp_context.cp_group
        grids = image_grid_hw.tolist()
        patches = [rows * cols for rows, cols in grids]
        tokens = [count // visual.spec.shuffle**2 for count in patches]
        starts = [0, *itertools.accumulate(patches)]
        owner, load = [0] * len(grids), [0] * world_size
        for index in sorted(range(len(grids)), key=lambda i: -patches[i]):
            owner[index] = min(range(world_size), key=load.__getitem__)
            load[owner[index]] += patches[index]
        owned = [[index for index in range(len(grids)) if owner[index] == r] for r in range(world_size)]
        mine = owned[rank]
        if mine:
            local = visual(torch.cat([pixel_values[starts[i] : starts[i + 1]] for i in mine]), [grids[i] for i in mine])
        else:
            local = visual(*visual.dummy_inputs(pixel_values.device))[:0]
        sizes = [sum(tokens[i] for i in owned[r]) for r in range(world_size)]
        padded = local.new_zeros(max(sizes), local.shape[-1])
        padded[: local.shape[0]] = local
        gathered = local.new_empty(world_size * padded.shape[0], local.shape[-1])
        dist.all_gather_into_tensor(gathered, padded, group=group)
        gathered = gathered.view(world_size, padded.shape[0], -1)
        embeds: list[torch.Tensor | None] = [None] * len(grids)
        for r in range(world_size):
            offset = 0
            for index in owned[r]:
                embeds[index] = gathered[r, offset : offset + tokens[index]]
                offset += tokens[index]
        return torch.cat(embeds)

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        position_ids: torch.LongTensor | None = None,
        routed_experts: torch.LongTensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        pixel_values: torch.Tensor | None = None,
        image_grid_hw: torch.Tensor | None = None,
        image_positions: torch.Tensor | None = None,
        mm_token_type_ids: torch.LongTensor | None = None,
        *,
        seq_lens: torch.LongTensor,
        seq_lens_are_pre_shard: bool = False,
    ) -> TextModelOutput:
        if getattr(self, "visual", None) is not None and inputs_embeds is None:
            inputs_embeds = self.embed_images(input_ids, pixel_values, image_grid_hw, image_positions)
            # The trainer leaves a multimodal micro batch unsharded under context parallelism (image positions index
            # the full row), so its embeddings and routing replay are sharded here; a text-only one arrives sharded.
            if pixel_values is not None and self.cp_context.cp_enabled:
                rank, world_size = self.cp_context.cp_rank, self.cp_context.cp_world_size
                inputs_embeds = shard_for_cp(inputs_embeds, cp_rank=rank, cp_world_size=world_size)
                if routed_experts is not None:
                    routed_experts = shard_for_cp(routed_experts, cp_rank=rank, cp_world_size=world_size)
                seq_lens_are_pre_shard = True
        elif pixel_values is not None:
            raise ValueError("Image inputs need the vision tower ([model.vlm])")
        hidden_states = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds

        cu_seqlens, max_seqlen = get_cu_seqlens_from_seq_lens(
            seq_lens.to(device=hidden_states.device),
            total_tokens=None if seq_lens_are_pre_shard else hidden_states.shape[1],
        )
        torch._dynamo.mark_dynamic(cu_seqlens, 0)
        chunk_indices = prepare_chunk_indices(cu_seqlens)

        for layer_idx, decoder_layer in enumerate(self.layers):
            layer_routed_experts = routed_experts[:, :, layer_idx].contiguous() if routed_experts is not None else None
            hidden_states = decoder_layer(
                hidden_states=hidden_states,
                cu_seqlens=cu_seqlens,
                chunk_indices=chunk_indices,
                max_seqlen=max_seqlen,
                routed_experts=layer_routed_experts,
            )
        return TextModelOutput(last_hidden_state=self.norm(hidden_states))


def is_omni_vision_config(config: NemotronHConfig | NemotronHOmniConfig) -> bool:
    """An omni config builds the vision path only when the trainer asks for it (``[model.vlm]`` sets
    ``language_model_only = False`` on the loaded config); otherwise the model is the text-only one."""
    return config.model_type == "nemotron_h_omni" and not getattr(config, "language_model_only", True)


class NemotronHForCausalLM(NemotronHPreTrainedModel):
    def __init__(self, config: NemotronHConfig | NemotronHOmniConfig) -> None:
        super().__init__(config)
        text_config = getattr(config, "text_config", config)
        self.is_vlm = is_omni_vision_config(config)
        self.model = NemotronHModel(text_config, omni_config=config if self.is_vlm else None)
        self.lm_head = VanillaOutputLinear(text_config.hidden_size, text_config.vocab_size)
        self.supports_packed_multimodal_training = self.is_vlm

    def unit_weights_absent_from(self, snapshot_keys) -> list[str]:
        """RADIO's LayerScale gains when the snapshot lacks them, as the HF checkpoint does (they are 1): the loader
        sets these to 1 instead of reading them. A snapshot the trainer saved holds them and loads them as usual."""
        is_gain = lambda key: key.endswith((".ls1", ".ls2"))  # noqa: E731
        if not self.is_vlm or any(is_gain(key) for key in snapshot_keys):
            return []
        return [key for key in self.state_dict() if key.startswith("model.visual.") and is_gain(key)]

    def materialize_images(self, refs: MMRefs, processor=None) -> dict[str, torch.Tensor]:
        """Decode a micro batch's image refs exactly as vLLM preprocessed them at rollout time."""
        return materialize_nemotron_omni_images(refs, RadioSpec(self.config))

    def num_active_params(self) -> int:
        # The vision encoder runs per image, not per text token.
        if not self.is_vlm:
            return super().num_active_params()
        return super().num_active_params() - count_active_params(self, self.model.visual.parameters())

    def forward(
        self,
        input_ids: torch.LongTensor,
        position_ids: torch.LongTensor | None = None,
        labels: torch.LongTensor | None = None,
        temperature: torch.Tensor | None = None,
        support: TokenSupport | None = None,
        routed_experts: torch.LongTensor | None = None,
        pixel_values: torch.Tensor | None = None,
        image_grid_hw: torch.Tensor | None = None,
        image_positions: torch.Tensor | None = None,
        mm_token_type_ids: torch.LongTensor | None = None,
        *,
        seq_lens: torch.LongTensor,
        seq_lens_are_pre_shard: bool = False,
    ) -> PrimeLmOutput:
        outputs = self.model(
            input_ids=input_ids,
            routed_experts=routed_experts,
            pixel_values=pixel_values,
            image_grid_hw=image_grid_hw,
            image_positions=image_positions,
            seq_lens=seq_lens,
            seq_lens_are_pre_shard=seq_lens_are_pre_shard,
        )
        return self.lm_head(
            outputs.last_hidden_state,
            labels,
            temperature=temperature,
            support=support,
        )

    def init_buffers_post_meta(self) -> None:
        for module in self.modules():
            if isinstance(module, MoE):
                module.tokens_per_expert.zero_()
                module.routing_confidence_sum.zero_()


__all__ = [
    "NemotronHDecoderLayer",
    "is_omni_vision_config",
    "NemotronHForCausalLM",
    "NemotronHMoE",
    "NemotronHModel",
    "NemotronHPreTrainedModel",
]
