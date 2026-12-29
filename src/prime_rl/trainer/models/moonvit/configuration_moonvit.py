from transformers.configuration_utils import PretrainedConfig


class MoonViTConfig(PretrainedConfig):
    """Kimi-K3's MoonViT-V2 vision tower (``vision_config`` of ``moonshotai/Kimi-K3``), images only.

    The processor fields bound how far an image is shrunk: at most ``max_patches`` 14-pixel patches in total and
    ``max_patches_per_side`` per side. Each 2x2 window of patches becomes one decoder position."""

    model_type = "moonvit"
    base_config_key = "vision_config"

    def __init__(
        self,
        hidden_size: int = 1024,
        intermediate_size: int = 4096,
        num_hidden_layers: int = 27,
        num_attention_heads: int = 12,
        head_dim: int = 128,
        patch_size: int = 14,
        merge_kernel_size: int = 2,
        pos_emb_size: int = 64,
        rope_theta: float = 10000.0,
        max_patches: int = 65536,
        max_patches_per_side: int = 512,
        **kwargs,
    ):
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.head_dim = head_dim
        self.patch_size = patch_size
        self.merge_kernel_size = merge_kernel_size
        self.pos_emb_size = pos_emb_size
        self.rope_theta = rope_theta
        self.max_patches = max_patches
        self.max_patches_per_side = max_patches_per_side
        super().__init__(**kwargs)

    @property
    def merged_size(self) -> int:
        """Width of one decoder position's vision features: the 2x2 window's patch features concatenated."""
        return self.hidden_size * self.merge_kernel_size**2
