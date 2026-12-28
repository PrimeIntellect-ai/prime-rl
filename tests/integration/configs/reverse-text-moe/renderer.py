"""Renderer for ``samsja/mini-glm-moe``, which has the GLM-4 chat template. Covers plain chats without tools."""

from typing import Literal

from renderers.base import ParsedResponse
from renderers.configs import BaseRendererConfig
from renderers.stream import TokenRenderer, TokenStream


class GLM4RendererConfig(BaseRendererConfig):
    name: Literal["glm-4"] = "glm-4"


class GLM4Renderer(TokenRenderer):
    config_class = GLM4RendererConfig

    def __init__(self, tokenizer, config: GLM4RendererConfig | None = None):
        self._tokenizer = tokenizer
        self.config = config or GLM4RendererConfig()
        self._bos = [self._token_id("[gMASK]"), self._token_id("<sop>")]
        self._roles = {role: self._token_id(f"<|{role}|>") for role in ("system", "user", "assistant")}

    def render(self, messages, *, tools=None, add_generation_prompt=False):
        if tools:
            raise NotImplementedError("GLM4Renderer does not support tools")
        out = TokenStream(self._tokenizer)
        out.ids(self._bos)
        for index, message in enumerate(messages):
            sampled = message["role"] == "assistant"
            out.special(self._roles[message["role"]], index)
            out.text(f"\n{message['content']}", index, is_sampled=sampled, is_content=True)
        if add_generation_prompt:
            out.special(self._roles["assistant"])
        return out.rendered(messages)

    def bridge_to_next_turn(
        self, previous_prompt_ids, previous_completion_ids, new_messages, *, tools=None, previous_tool_call_ids=None
    ):
        return None

    def parse_response(self, token_ids, *, tools=None, prompt_ids=None):
        stops = set(self.get_stop_token_ids())
        text = self._tokenizer.decode([token for token in token_ids if token not in stops])
        return ParsedResponse(content=text.strip(), reasoning_content=None, tool_calls=[])

    def get_stop_token_ids(self):
        return [self._token_id(token) for token in ("<|user|>", "<|observation|>", "<|endoftext|>")]
