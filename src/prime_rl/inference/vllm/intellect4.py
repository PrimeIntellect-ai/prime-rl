"""vLLM chat rendering and token-based parsing for INTELLECT-4 online eval and inference."""

from __future__ import annotations

import json
from functools import lru_cache

from renderers import Intellect4Renderer, Intellect4RendererConfig
from renderers.base import ToolCallParseStatus
from vllm.entrypoints.generate.base.protocol import DeltaFunctionCall, DeltaMessage, DeltaToolCall, FunctionCall
from vllm.exceptions import VLLMValidationError
from vllm.parser.abstract_parser import Parser
from vllm.parser.parser_manager import ParserManager
from vllm.renderers.chat_utils import make_tool_call_id, parse_chat_messages
from vllm.renderers.hf import HfRenderer
from vllm.renderers.inputs.preprocess import parse_dec_only_prompt
from vllm.tool_parsers import ToolParser, ToolParserManager
from vllm.utils.async_utils import make_async

PARSER_NAME = "intellect4"


@lru_cache(maxsize=16, typed=True)
def _renderer(tokenizer, depth=Intellect4RendererConfig().depth) -> Intellect4Renderer:
    return Intellect4Renderer(tokenizer, Intellect4RendererConfig(depth=depth))


class Intellect4ServingRenderer(HfRenderer):
    def __init__(self, config, tokenizer):
        super().__init__(config, tokenizer)
        self._render_messages_async = make_async(self.render_messages, executor=self._executor)

    def render_messages(self, messages, params):
        # "openai" keeps content parts as a list, which the renderer joins the way it does in SFT.
        conversation, mm_data, _ = parse_chat_messages(messages, self.model_config, content_format="openai")
        if mm_data is not None:
            raise VLLMValidationError("The INTELLECT-4 renderer serves text-only messages.")
        kwargs = params.chat_template_kwargs or {}
        try:
            tokenizer = self.get_tokenizer()
            renderer = _renderer(tokenizer, kwargs["depth"]) if "depth" in kwargs else _renderer(tokenizer)
        except (TypeError, ValueError) as error:
            raise VLLMValidationError(f"Invalid depth: {error}", parameter="depth") from error
        try:
            prompt_ids = renderer.render_ids(conversation, tools=kwargs.get("tools"))
        except (ValueError, TypeError, KeyError) as error:
            raise VLLMValidationError(str(error)) from error
        return conversation, parse_dec_only_prompt(prompt_ids)

    async def render_messages_async(self, messages, params):
        return await self._render_messages_async(messages, params)


@ToolParserManager.register_module(PARSER_NAME)
class Intellect4ToolParser(ToolParser):
    """Names the ``intellect4`` tool parser. ``Intellect4Parser`` does the parsing: the chat routes
    return tool calls only when the parser has a tool parser class."""


class _TextStream:
    """Incremental decoding of a growing run of text tokens, as vLLM's detokenizer does it: each
    token decodes with a few tokens of context, and a partly decoded character waits for the
    token that completes it."""

    def __init__(self, renderer):
        self.renderer = renderer
        self.ids: list[int] = []
        self.prefix_offset = 0
        self.read_offset = 0

    def add(self, token: int) -> str:
        self.ids.append(token)
        prefix = self.renderer._decode(self.ids[self.prefix_offset : self.read_offset])
        text = self.renderer._decode(self.ids[self.prefix_offset :])
        if len(text) <= len(prefix) or text.endswith(chr(0xFFFD)):
            return ""
        self.prefix_offset, self.read_offset = self.read_offset, len(self.ids)
        return text[len(prefix) :]


class Intellect4Parser(Parser):
    tool_parser_cls = Intellect4ToolParser

    def __init__(self, tokenizer, tools=None, *args, **kwargs):
        super().__init__(tokenizer, tools, *args, **kwargs)
        self.tools = [tool.model_dump(exclude_none=True) for tool in tools] if tools else None
        self.renderer = _renderer(tokenizer)
        # Streaming state: the scanned token ids, the open block and where it starts, the text
        # run being decoded, and what was sent.
        self.token_ids: list[int] = []
        self.block: int | None = None
        self.block_start = 0
        self.reasoning = _TextStream(self.renderer)
        # None until the open block's <｜content｜> field opens, False once it closes.
        self.content: _TextStream | None | bool = None
        self.sent = {"reasoning": "", "content": ""}
        self.sent_calls = 0
        self.stopped = False

    def is_reasoning_end(self, input_ids: list[int]) -> bool:
        return False

    def parse(self, model_output, request, enable_auto_tools=False, model_output_token_ids=()):
        reasoning, content, calls = self._parse(list(model_output_token_ids))
        return reasoning or None, content or (None if calls else ""), calls

    def parse_delta(self, delta_text, delta_token_ids, request, prompt_token_ids=None, *, finished):
        delta: dict[str, str] = {"reasoning": "", "content": ""}
        calls: list[FunctionCall] = []
        for token in delta_token_ids:
            self._scan(token, delta, calls)
        if finished:
            # The full parse also covers what the scan leaves open at the end, such as a block
            # that never closes.
            reasoning, content, all_calls = self._parse(self.token_ids)
            for field, text in (("reasoning", reasoning), ("content", content)):
                sent = self.sent[field] + delta[field]
                if text.startswith(sent):
                    delta[field] += text[len(sent) :]
            calls = all_calls[self.sent_calls :]
        tool_calls = [
            DeltaToolCall(
                index=self.sent_calls + offset,
                id=make_tool_call_id(),
                type="function",
                function=DeltaFunctionCall(name=call.name, arguments=call.arguments),
            )
            for offset, call in enumerate(calls)
        ]
        self.sent_calls += len(calls)
        for field in delta:
            self.sent[field] += delta[field]
        if not (delta["reasoning"] or delta["content"] or tool_calls):
            return None
        return DeltaMessage(
            reasoning=delta["reasoning"] or None, content=delta["content"] or None, tool_calls=tool_calls
        )

    def _scan(self, token: int, delta: dict[str, str], calls: list[FunctionCall]) -> None:
        """Stream one token: untagged text is reasoning, the ``<｜content｜>`` field of a
        ``<｜user｜>`` block is content, and a ``<｜tool｜>`` block is a call once it closes."""
        renderer = self.renderer
        self.token_ids.append(token)
        if self.stopped:
            return
        if token in (renderer._return, renderer._eos):
            self.stopped = True
        elif self.block is None:
            if token in (renderer._open["user"], renderer._open["tool"]):
                self.block, self.block_start = token, len(self.token_ids) - 1
            else:
                delta["reasoning"] += self.reasoning.add(token)
        elif token == renderer._close["user"] and self.block == renderer._open["user"]:
            self.block, self.content = None, None
        elif token == renderer._close["tool"] and self.block == renderer._open["tool"]:
            self.block = None
            calls.extend(self._parse(self.token_ids[self.block_start :])[2])
        elif self.block == renderer._open["user"]:
            if token == renderer._open["content"] and self.content is None:
                self.content = _TextStream(renderer)
            elif token == renderer._close["content"]:
                self.content = False
            elif self.content:
                delta["content"] += self.content.add(token)

    def _parse(self, token_ids: list[int]) -> tuple[str, str, list[FunctionCall]]:
        """Reasoning, content, and the tool calls that parsed. A tool call parses once it closes."""
        parsed = self.renderer.parse_response(token_ids, tools=self.tools)
        calls = [
            FunctionCall(name=call.name, arguments=json.dumps(call.arguments, ensure_ascii=False))
            for call in parsed.tool_calls
            if call.status == ToolCallParseStatus.OK
        ]
        return parsed.reasoning_content or "", parsed.content or "", calls


# vLLM composes its own parser from a tool parser and a reasoning parser, which parse text.
# Tags are special tokens, so the intellect4 parser reads token ids instead.
_compose_parser = ParserManager._compose_parser.__func__


@classmethod
def _get_intellect4_parser(cls, tool_parser_name=None, *args, **kwargs):
    if tool_parser_name == PARSER_NAME:
        return Intellect4Parser
    return _compose_parser(cls, tool_parser_name, *args, **kwargs)


ParserManager._compose_parser = _get_intellect4_parser
