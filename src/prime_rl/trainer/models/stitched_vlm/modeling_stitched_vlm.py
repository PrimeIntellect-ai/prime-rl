"""Any PrimeRL text model with a frozen donor vision tower and a fresh projector.

``StitchedVLM.from_config`` builds the text model registered for ``config.text_config`` as a subclass of its own
class, then adds the tower and the projector to its inner model, whose forward puts the image features into the
token embeddings before running the text model. Everything else is the text model's own: its parameter names (so
text checkpoints and conversions apply as is), tied embeddings, buffers and context-parallel support. The vision
parameters are ``model.visual.*`` (Kimi-K3's ``vision_tower.*``) and ``model.multi_modal_projector.*``.
"""

import functools
import itertools
import math

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor, nn
from torch.profiler import record_function

from prime_rl.trainer.models import get_custom_causal_lm_cls
from prime_rl.trainer.models.base import PreTrainedModelPrimeRL, count_active_params
from prime_rl.trainer.models.conversion_ops import apply_hf_to_prime, apply_prime_to_hf
from prime_rl.trainer.models.moonvit import MoonViT
from prime_rl.trainer.models.stitched_vlm.configuration_stitched_vlm import StitchedVLMConfig
from prime_rl.utils.cp import shard_for_cp, shard_position_ids_for_cp

# Names of the stitched vision keys, to check that a text model's weight conversion leaves them alone.
VISION_KEYS = ("model.visual.encoder.blocks.0.wqkv.weight", "model.multi_modal_projector.linear_1.weight")


def balanced_owners(sizes: list[int], ranks: int) -> list[int]:
    """The rank of every item, largest first to the least loaded rank (the same on every rank)."""
    load, owners = [0] * ranks, [0] * len(sizes)
    for item in sorted(range(len(sizes)), key=lambda i: -sizes[i]):
        rank = min(range(ranks), key=lambda r: load[r])
        owners[item], load[rank] = rank, load[rank] + sizes[item]
    return owners


class VisionProjector(nn.Module):
    """Merge-window vision features -> decoder embeddings, plus the learned image delimiters."""

    def __init__(self, config: StitchedVLMConfig):
        super().__init__()
        hidden_size = config.text_config.hidden_size
        self.linear_1 = nn.Linear(config.vision_config.merged_size, config.projector_hidden_size, bias=False)
        self.linear_2 = nn.Linear(config.projector_hidden_size, hidden_size, bias=False)
        self.post_norm = nn.RMSNorm(hidden_size, eps=config.projector_norm_eps)
        if config.learned_image_delimiters:
            self.image_start = nn.Parameter(torch.empty(hidden_size))
            self.image_end = nn.Parameter(torch.empty(hidden_size))
        else:
            self.image_start = self.image_end = None

    def forward(self, features: Tensor) -> Tensor:
        return self.post_norm(self.linear_2(F.gelu(self.linear_1(features))))

    @torch.no_grad()
    def reset_parameters(self, embedding_rms: float = 0.02) -> None:
        """Kaiming-normal linears; output and delimiters at ``embedding_rms``, the token embeddings' scale."""
        for linear in (self.linear_1, self.linear_2):
            nn.init.trunc_normal_(linear.weight, std=math.sqrt(2 / linear.in_features))
        self.post_norm.weight.fill_(embedding_rms)
        if self.image_start is not None:
            nn.init.normal_(self.image_start, std=embedding_rms)
            nn.init.normal_(self.image_end, std=embedding_rms)


class StitchedInnerModel:
    """Mixed into the text model's inner model: image features replace the image tokens' embeddings."""

    visual: MoonViT
    multi_modal_projector: VisionProjector
    image_token_ids: tuple[int, int, int]

    def encode_images(self, pixel_values: Tensor, image_grid_thw: Tensor) -> Tensor:
        """The frozen tower's features of every image, in order. The ranks of a context-parallel group hold the same
        row: each encodes a share of its images (balanced by patches) and they gather the features, so a row's images
        are encoded once rather than on every rank. This reads the images' sizes on the host, once per micro-batch."""
        cp = self.cp_context
        if not cp.cp_enabled:
            return self.visual(pixel_values, image_grid_thw)
        patches = image_grid_thw.prod(-1).tolist()
        tokens = [count // self.visual.config.merge_kernel_size**2 for count in patches]
        owners = balanced_owners(patches, cp.cp_world_size)
        starts = [0, *itertools.accumulate(patches)]
        mine = [image for image, owner in enumerate(owners) if owner == cp.cp_rank]
        width = self.visual.config.hidden_size * self.visual.config.merge_kernel_size**2
        if mine:
            own = self.visual(
                torch.cat([pixel_values[starts[image] : starts[image + 1]] for image in mine]),
                image_grid_thw[mine],
            )
        else:
            own = pixel_values.new_empty((0, width), dtype=next(self.visual.parameters()).dtype)
        per_rank = [sum(t for t, owner in zip(tokens, owners) if owner == rank) for rank in range(cp.cp_world_size)]
        padded = F.pad(own, (0, 0, 0, max(per_rank) - own.shape[0]))
        gathered = padded.new_empty((cp.cp_world_size * padded.shape[0], width))
        dist.all_gather_into_tensor(gathered, padded, group=cp.cp_group)
        filled = [rank * padded.shape[0] for rank in range(cp.cp_world_size)]
        pieces = []
        for count, owner in zip(tokens, owners):
            pieces.append(gathered[filled[owner] : filled[owner] + count])
            filled[owner] += count
        return torch.cat(pieces)

    def embed_images(
        self,
        input_ids: Tensor,
        inputs_embeds: Tensor,
        pixel_values: Tensor | None,
        image_grid_thw: Tensor | None,
        mm_token_type_ids: Tensor | None = None,
    ) -> Tensor:
        """Put the image features at the image tokens, found by ``mm_token_type_ids`` (1 = image) when given, so that
        image token ids in plain text stay text; otherwise by id."""
        projector = self.multi_modal_projector
        if pixel_values is None:
            # Every rank runs the projector so that FSDP reduces its gradients on all of them.
            dummy = projector(inputs_embeds.new_zeros(1, projector.linear_1.in_features)).sum()
            if projector.image_start is not None:
                dummy = dummy + projector.image_start.sum() + projector.image_end.sum()
            return inputs_embeds + 0.0 * dummy

        with torch.no_grad(), record_function("vlm/vision_tower"):
            features = self.encode_images(pixel_values, image_grid_thw)
        with record_function("vlm/projector"):
            image_embeds = projector(features)
        with record_function("vlm/infill"):
            return self._infill(input_ids, inputs_embeds, image_embeds, image_grid_thw, mm_token_type_ids)

    def _infill(
        self,
        input_ids: Tensor,
        inputs_embeds: Tensor,
        image_embeds: Tensor,
        image_grid_thw: Tensor,
        mm_token_type_ids: Tensor | None,
    ) -> Tensor:
        projector = self.multi_modal_projector
        image_token, start_token, end_token = self.image_token_ids
        ids = input_ids.flatten()
        num_tokens, num_images = image_embeds.shape[0], image_grid_thw.shape[0]
        is_image = ids == image_token if mm_token_type_ids is None else mm_token_type_ids.flatten() == 1
        torch._assert_async(is_image.sum() == num_tokens, "image tokens differ from image features")
        slots = torch.nonzero_static(is_image, size=num_tokens).squeeze(1)
        positions, values = [slots], [image_embeds]
        if projector.image_start is not None:
            # Each image's run of slots sits between its delimiters.
            per_image = image_grid_thw.prod(-1) // self.visual.config.merge_kernel_size**2
            last = per_image.cumsum(0) - 1
            starts, ends = slots[last - per_image + 1] - 1, slots[last] + 1
            torch._assert_async((ids[starts] == start_token).all(), "an image does not follow its start token")
            torch._assert_async((ids[ends] == end_token).all(), "an image is not followed by its end token")
            positions += [starts, ends]
            values += [projector.image_start.expand(num_images, -1), projector.image_end.expand(num_images, -1)]
        flat = inputs_embeds.flatten(0, -2)
        flat = flat.index_copy(0, torch.cat(positions), torch.cat(values).to(flat.dtype))
        return flat.view_as(inputs_embeds)

    def forward(
        self,
        input_ids: Tensor | None = None,
        position_ids: Tensor | None = None,
        inputs_embeds: Tensor | None = None,
        pixel_values: Tensor | None = None,
        image_grid_thw: Tensor | None = None,
        mm_token_type_ids: Tensor | None = None,
        *,
        seq_lens: Tensor,
        seq_lens_are_pre_shard: bool = False,
        **kwargs,
    ):
        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)
            inputs_embeds = self.embed_images(input_ids, inputs_embeds, pixel_values, image_grid_thw, mm_token_type_ids)
            if pixel_values is not None and self.cp_context.cp_enabled:
                # The trainer leaves rows with images unsharded, so the images are placed on the whole row first.
                rank, world_size = self.cp_context.cp_rank, self.cp_context.cp_world_size
                inputs_embeds = shard_for_cp(inputs_embeds, cp_rank=rank, cp_world_size=world_size)
                position_ids = shard_position_ids_for_cp(position_ids, cp_rank=rank, cp_world_size=world_size)
                seq_lens_are_pre_shard = True
        return super().forward(
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            seq_lens=seq_lens,
            seq_lens_are_pre_shard=seq_lens_are_pre_shard,
            **kwargs,
        )


class StitchedCausalLM:
    """Mixed into the text model's causal LM class; see the module docstring."""

    replicate_vision_encoder = True

    def __init__(self, config: StitchedVLMConfig):
        text_config = config.text_config
        text_config._attn_implementation = config._attn_implementation
        super().__init__(text_config)
        inner = self.model
        inner.__class__ = _stitched_inner_cls(type(inner))
        # The tower is frozen and replicated outside FSDP, so it is kept in bf16 rather than in FSDP's master dtype.
        inner.visual = MoonViT(config.vision_config, attn_impl=text_config._attn_implementation).to(torch.bfloat16)
        inner.multi_modal_projector = VisionProjector(config)
        inner.image_token_ids = (config.image_token_id, config.image_start_token_id, config.image_end_token_id)
        self.stitched_config = config
        if torch.empty(0).device.type != "meta":
            inner.multi_modal_projector.reset_parameters()

    def non_token_parameters(self) -> list[nn.Parameter]:
        """The tower runs per image patch and the projector per image token, not per token."""
        return [*self.model.visual.parameters(), *self.model.multi_modal_projector.parameters()]

    def num_active_params(self) -> int:
        return super().num_active_params() - count_active_params(self, self.non_token_parameters())

    def multimodal_flops(self, mm_kwargs: dict[str, Tensor]) -> int:
        """Training FLOPs of a micro-batch's images: the frozen tower's forward (its weights, and attention within
        each image) and the projector per image token (with its weight gradients when it trains)."""
        vision = self.model.visual.config
        patches = mm_kwargs["image_grid_thw"].prod(-1).double()
        tower = sum(param.numel() for param in self.model.visual.parameters())
        attention = 4 * vision.num_hidden_layers * vision.num_attention_heads * vision.head_dim
        projector_params = list(self.model.multi_modal_projector.parameters())
        per_projector_param = 6 if any(param.requires_grad for param in projector_params) else 2
        tokens = patches.sum() / vision.merge_kernel_size**2
        flops = 2 * tower * patches.sum() + attention * (patches**2).sum()
        flops += per_projector_param * sum(param.numel() for param in projector_params) * tokens
        return int(flops)


@functools.cache
def _stitched_inner_cls(text_inner_cls: type) -> type:
    return type(f"Stitched{text_inner_cls.__name__}", (StitchedInnerModel, text_inner_cls), {})


@functools.cache
def _stitched_causal_lm_cls(text_cls: type) -> type:
    return type(f"Stitched{text_cls.__name__}", (StitchedCausalLM, text_cls), {})


class StitchedVLM:
    """Registry entry for ``stitched_vlm`` configs: builds the stitched subclass of the text model's class."""

    requires_frozen_engram_tables = False

    @staticmethod
    def text_cls(config: StitchedVLMConfig) -> type[PreTrainedModelPrimeRL]:
        text_cls = get_custom_causal_lm_cls(config.text_config)
        # The text model's weight conversion (e.g. of MoE experts) runs on the whole checkpoint: the vision keys must
        # pass through it unchanged, both ways.
        chain = text_cls.conversion_chain(config.text_config)
        vision_keys = {key: torch.empty(0) for key in VISION_KEYS}
        for convert in (apply_hf_to_prime, apply_prime_to_hf):
            if set(convert(dict(vision_keys), chain)) != set(vision_keys):
                raise NotImplementedError(f"{text_cls.__name__}'s weight conversion renames the vision keys")
        return text_cls

    @classmethod
    def from_config(cls, config: StitchedVLMConfig, *, attn_implementation: str | None = None, dtype=None):
        return _stitched_causal_lm_cls(cls.text_cls(config)).from_config(
            config, attn_implementation=attn_implementation, dtype=dtype
        )

    @classmethod
    def cp_blocker(cls, config: StitchedVLMConfig, cp: int) -> str | None:
        return cls.text_cls(config).cp_blocker(config.text_config, cp)
