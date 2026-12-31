"""DFlash and DSpark drafters for Qwen4Exp (Qwen4 MoE, Qwen3.8 Flash Next) on vLLM 0.35.

vLLM 0.35 rejects every speculative method for Qwen4Exp but its native MTP and n-gram proposers, and its decoder does
not expose the auxiliary hidden states that DFlash and DSpark drafters read. This backports vllm-project/vllm#72364 for
the `hc_mix` source (`aux_hidden_state = "hc_mix"` in the draft config or the target's `hf_overrides`): a tapped layer's
auxiliary state is the block input that its attention hyper-connection mixes from the residual streams, and the layer
after the last one taps the final mixer's output. The decoder computes these anyway, so tapping them costs no compute.
"""

# TODO(vLLM bump past vllm-project/vllm#72364): remove this module, upstream Qwen4Exp taps auxiliary states itself.

import functools

from vllm.utils.math_utils import round_up

AUX_SPEC_METHODS = frozenset({"dflash", "dspark", "extract_hidden_states"})


def aux_hidden_state_source(speculative_config) -> str | None:
    """The auxiliary hidden state source a drafter of ``speculative_config`` reads, or None if it reads none."""
    if speculative_config is None or speculative_config.method not in AUX_SPEC_METHODS:
        return None
    draft_model_config = speculative_config.draft_model_config
    source = getattr(draft_model_config.hf_config, "aux_hidden_state", None) if draft_model_config else None
    if source != "hc_mix":
        raise ValueError(
            f"Qwen4Exp drafters need aux_hidden_state = 'hc_mix' in the draft config or the target's hf_overrides "
            f"(got {source!r}): only the mixed block input is supported on vLLM 0.35."
        )
    return source


def _tap(module, names: tuple[str, ...], decoder) -> None:
    """Record output 1 of ``module``'s ``names`` methods (the mixed block input, or the final mixer's sampled stream)
    while ``decoder`` collects auxiliary states."""
    for name in names:
        original = getattr(module, name)

        @functools.wraps(original)
        def tapped(*args, _original=original, **kwargs):
            out = _original(*args, **kwargs)
            if decoder._prime_rl_aux is not None:
                decoder._prime_rl_aux.append(out[1])
            return out

        setattr(module, name, tapped)


def ring_capacity(compress_ratio: int, num_speculative_tokens: int, block_size: int) -> int:
    """Slots of the QSA raw-key ring: whole groups covering the open group and every speculative row, and a divisor of
    the attention block size (the ring joins the LCM that sets the scheduler block size). vLLM rounds the span up to
    the next whole group only, which does not divide the block once drafts are long (12 slots, 1216-token block)."""
    span = round_up(compress_ratio + num_speculative_tokens, compress_ratio)
    return next(c for c in range(span, block_size + 1, compress_ratio) if block_size % c == 0)


def patch_qwen4_aux_hidden_states() -> None:
    from vllm.config import speculative as speculative_config
    from vllm.distributed import get_pp_group
    from vllm.model_executor.models import config as model_configs
    from vllm.model_executor.models.interfaces import EagleModelMixin, SupportsEagle3
    from vllm.models.qwen4_exp.common import qsa_indexer
    from vllm.models.qwen4_exp.nvidia import model as qwen4
    from vllm.v1.kv_cache_interface import AttentionSpec

    decoder_cls = qwen4.Qwen4ExpModel
    if EagleModelMixin in decoder_cls.__mro__:
        return

    # Accept the drafters that read auxiliary states; the other checks of the config stay.
    config_cls = model_configs.Qwen4ExpForConditionalGenerationConfig
    original_verify = config_cls.verify_and_update_config

    def verify_and_update_config(vllm_config) -> None:
        spec = vllm_config.speculative_config
        if spec is None or spec.method not in AUX_SPEC_METHODS:
            return original_verify(vllm_config)
        vllm_config.speculative_config = None
        original_verify(vllm_config)
        vllm_config.speculative_config = spec

    config_cls.verify_and_update_config = staticmethod(verify_and_update_config)

    def get_kv_cache_config(self, vllm_config):
        block_size = self.cache_config.block_size
        capacity = ring_capacity(self.compress_ratio, vllm_config.num_speculative_tokens, block_size)
        spec = AttentionSpec(
            block_size=capacity, num_kv_heads=1, head_size=self.head_size, head_size_v=0, dtype=self.dtype
        )
        return qsa_indexer.CircularBufferManager.layer_config(spec)

    qsa_indexer.QSARawKeyCache.get_kv_cache_config = get_kv_cache_config

    # The target's hf_overrides reach the draft config only for listed keys.
    speculative_config._ROPE_HF_OVERRIDE_KEYS = speculative_config._ROPE_HF_OVERRIDE_KEYS | {"aux_hidden_state"}

    decoder_cls.__bases__ = (EagleModelMixin, *decoder_cls.__bases__)
    decoder_cls._prime_rl_aux = None
    original_init = decoder_cls.__init__
    original_forward = decoder_cls.forward

    @functools.wraps(original_init)
    def __init__(self, *, vllm_config, prefix: str = "") -> None:
        original_init(self, vllm_config=vllm_config, prefix=prefix)
        self._prime_rl_aux_source = aux_hidden_state_source(vllm_config.speculative_config)

    def _set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:
        EagleModelMixin._set_aux_hidden_state_layers(self, layers)
        if self._prime_rl_aux_source != "hc_mix":
            raise ValueError("Qwen4Exp taps auxiliary hidden states only for drafters that read 'hc_mix'")
        if self.use_hc_sequence_parallel or get_pp_group().world_size > 1:
            raise NotImplementedError("Qwen4Exp auxiliary hidden states without HC sequence or pipeline parallelism")
        for layer_idx in self.aux_hidden_state_layers:
            if layer_idx < len(self.layers):
                _tap(self.layers[layer_idx].attn_hyper_connection, ("mix", "combine_and_mix"), self)
            elif layer_idx == len(self.layers):
                _tap(self.hyper_connection_mixer, ("mix", "combine_and_mix"), self)
            else:
                raise ValueError(f"Auxiliary layer {layer_idx} is past the decoder's {len(self.layers)} layers")

    @functools.wraps(original_forward)
    def forward(self, *args, **kwargs):
        if not self.aux_hidden_state_layers:
            return original_forward(self, *args, **kwargs)
        self._prime_rl_aux = aux_hidden_states = []
        hidden_states = original_forward(self, *args, **kwargs)
        self._prime_rl_aux = None
        return hidden_states, aux_hidden_states

    decoder_cls.__init__ = __init__
    decoder_cls._set_aux_hidden_state_layers = _set_aux_hidden_state_layers
    decoder_cls.forward = forward
    for model_cls in (qwen4.Qwen4ExpForCausalLM, qwen4.Qwen4ExpForConditionalGeneration):
        if SupportsEagle3 not in model_cls.__mro__:
            model_cls.__bases__ = (*model_cls.__bases__, SupportsEagle3)
