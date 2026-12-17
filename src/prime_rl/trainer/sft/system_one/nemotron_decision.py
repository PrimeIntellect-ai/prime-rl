# Ported from vLLM v0.36.0rc0 (Apache-2.0, Copyright contributors to the vLLM project), with vLLM's names:
# - vllm/entrypoints/openai/decisions/strategies.py: _nemotron_dumps (lines 1500-1501), NemotronDecisionPrompt (1504-1837):
#   the checks and fields of its __init__, _state_end_token, _plain, _plain_string, checkpoint_question, _contents,
#   _checked, _render and _closed_state_token_ids; NemotronDecisionStrategy (1846-2078): render_state, the max_questions
#   limit, and read's prompts, codes and temperature. vLLM's DecisionLimits is not labelled, so only the checkpoint's
#   codes bound a question's options.
# - transformers 5.23.0 transformers/decision/template_utils.py (Apache-2.0, Copyright 2026 The HuggingFace Team):
#   label_token_ids (lines 207-217), which vLLM imports, and the fields of Question that vLLM fills.
# - vllm/model_executor/models/nemotron_packed_layout.py: the default of attention_layout and state_end_token_id.
# The checkpoint's default layout (state_sees_own_question) only: one read per question. Left out: the packed read of
# state_sees_no_questions, which vLLM serves when a request or the config asks for it; a checkpoint without a
# state-end token, which vLLM renders on another path; and what only a server uses: the /v1/decisions questions, the
# server's step and context limits, the sampling parameters, and reusing the state's tokens across prompts, which gives
# each prompt's own tokens. A record writes absent instructions as "", and drops a noul side whose description is null:
# the prompt writes the instructions "" as null, as vLLM writes absent ones, and that side's default meaning, where
# vLLM writes null.
"""Nemotron 3.5 Decision's System One strategy: vLLM's ``NemotronDecisionStrategy`` prompts, read from the LM head."""

import json
import re
from typing import Any

from torch import Tensor, nn
from transformers import PretrainedConfig
from transformers.tokenization_utils import PreTrainedTokenizer

from prime_rl.trainer.model import read_model_file
from prime_rl.trainer.models.nemotron_decision.modeling_nemotron_decision import DECISION_CONFIG, DECISION_TEMPLATE
from prime_rl.trainer.sft.system_one import record
from prime_rl.trainer.sft.system_one.clef_flash import StructuredDecisionError
from prime_rl.trainer.sft.system_one.data import ReadQuestion, RenderedRequest, SystemOneStrategy
from prime_rl.trainer.sft.system_one.lm_head import lm_head_logits
from prime_rl.utils.logger import get_logger

NOUL_OPTIONS = ["false", "true"]
NOUL_MEANINGS = {"false": "No, the condition does not hold.", "true": "Yes, the condition holds."}
# A read returns the logprobs of at most this many codes (vllm/sampling_params.py)
MAX_LOGPROB_TOKEN_IDS = 256
ATTENTION_LAYOUT, OWN_QUESTION = "decision_attention_layout", "state_sees_own_question"
STATE_END_ERROR = (
    "The state-end token has to close the state once in every prompt, so decision_template.jinja must not write it"
)
# A JSON string, and an escape inside one
_STRING = re.compile(r'"([^"\\]*(?:\\.[^"\\]*)*)"', re.S)
_ESCAPE = re.compile(r"\\(?:u[0-9a-fA-F]{4}|.)", re.S)


def _nemotron_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def label_token_ids(tokenizer: PreTrainedTokenizer, labels: list[str]) -> list[int]:
    """The ids of ``labels``, which must be distinct single known tokens."""
    ids = tokenizer(list(labels), add_special_tokens=False)["input_ids"]
    label_ids = [token_ids[0] for token_ids in ids if len(token_ids) == 1 and token_ids[0] != tokenizer.unk_token_id]
    if len(set(label_ids)) != len(ids):
        raise ValueError(f"The labels {list(labels)} are not distinct single tokens for this model.")
    return label_ids


class NemotronDecisionStrategy(SystemOneStrategy):
    """vLLM's NemotronDecisionStrategy without its softmax, in the checkpoint's default layout. Each question is one
    read in an attention segment of its own: the checkpoint's template around a JSON object of the state, the
    state-end token, the question and its coded options, ending in the mask token. Its logits are the LM head's at the
    mask token, for its options' codes, over the checkpoint's temperature."""

    def __init__(self, tokenizer: PreTrainedTokenizer, config: PretrainedConfig):
        super().__init__(tokenizer, config)
        layout = getattr(config, ATTENTION_LAYOUT, OWN_QUESTION)
        if layout != OWN_QUESTION:
            raise ValueError(
                f"vLLM reads {config.architectures} as {ATTENTION_LAYOUT} {layout}; this port reads {OWN_QUESTION} only"
            )
        decision = json.loads(read_model_file(config.name_or_path, DECISION_CONFIG))
        if decision["noul_options"] != NOUL_OPTIONS:
            raise ValueError("NemotronForDecision codes false before true")
        self.template = read_model_file(config.name_or_path, DECISION_TEMPLATE)
        self.mask_token_id: int = config.mask_token_id
        self.state_end = self._state_end_token(config)
        self.max_questions: int = decision["max_questions"]
        self.max_input_tokens: int = decision["max_input_tokens"]
        self.temperature: dict[str, float] = decision.get("temperature", {})
        self.labels: dict[str, list[str]] = {
            kind: labels[:MAX_LOGPROB_TOKEN_IDS] for kind, labels in decision["labels"].items()
        }
        self.codes = {kind: label_token_ids(tokenizer, labels) for kind, labels in self.labels.items()}
        # The added tokens _plain takes out of the user's text
        added = sorted(tokenizer.get_added_vocab(), key=len, reverse=True)
        self.controls = re.compile("|".join(map(re.escape, added)) or "(?!)")
        # Refuse a template that writes the state-end token itself
        self._token_ids("null", None, NOUL_OPTIONS, self.labels["noul"][:2], list(NOUL_MEANINGS.values()))

    def _state_end_token(self, config: PretrainedConfig) -> tuple[str, int]:
        """The token the prompt writes right after the state value, and its id."""
        token_id = getattr(config, "state_end_token_id", None)
        if token_id is None:
            raise ValueError(
                "vLLM renders a NemotronForDecision without a state_end_token_id on a path this port leaves out"
            )
        tokens = {i: token for token, i in self.tokenizer.get_added_vocab().items()}
        if type(token_id) is not int or token_id not in tokens or token_id == self.mask_token_id:
            raise ValueError(
                f"state_end_token_id {token_id!r} has to be an added token of the checkpoint's tokenizer, and not its "
                "mask token"
            )
        return tokens[token_id], token_id

    def _plain(self, text: str) -> str:
        """JSON text of the same value in which no string holds an added token: each one's first character is written
        as a \\uXXXX escape."""
        if self.controls.search(text) is None:
            return text
        return _STRING.sub(lambda m: f'"{self._plain_string(m.group(1))}"', text)

    def _plain_string(self, text: str) -> str:
        while True:
            # An added token that starts inside an escape stays as it is.
            escapes = _ESCAPE.finditer(text)
            escape = next(escapes, None)
            out: list[str] = []
            last = pos = 0
            while (m := self.controls.search(text, pos)) is not None:
                start = m.start()
                while escape is not None and escape.end() <= start:
                    escape = next(escapes, None)
                if escape is not None and escape.start() <= start:
                    pos = start + 1
                    continue
                out += [text[last:start], f"\\u{ord(text[start]):04x}", text[start + 1 : m.end()]]
                last = pos = m.end()
            if not out:
                return text
            text = "".join(out) + text[last:]

    def _render(self, content: str) -> str:
        text = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": ""}],
            chat_template=self.template,
            decision_content=content,
            tokenize=False,
            add_generation_prompt=False,
        )
        assert isinstance(text, str)
        return text

    def _token_ids(
        self, state: str, instructions: Any, options: list[str], codes: list[str], meanings: list[Any]
    ) -> list[int]:
        """The prompt of one question, with the state-end token after the state."""
        coded = [{"code": c, "label": o, "meaning": m} for c, o, m in zip(codes, options, meanings)]
        rest = f', "question": {_nemotron_dumps(instructions)}, "options": {_nemotron_dumps(coded)}}}'
        # The user's text holds no added token, so the only state-end token of a prompt is the one written here
        text = self._render(self._plain('{"state": ' + state) + self.state_end[0] + self._plain(rest))
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        if ids[-1:] != [self.mask_token_id] or ids.count(self.mask_token_id) != 1:
            raise ValueError("decision_template.jinja must end in its only mask token")
        if ids.count(self.state_end[1]) != 1:
            raise ValueError(STATE_END_ERROR)
        return ids

    def checkpoint_question(self, question: record.Question) -> tuple[list[str], list[Any]]:
        """The question's options and meanings in the order the model reads them."""
        if question.type == "noul":
            options = NOUL_OPTIONS
            meanings = [(question.criteria or {}).get(option, NOUL_MEANINGS[option]) for option in options]
        elif question.type == "choice":
            options, meanings = list(question.criteria), list(question.criteria.values())
        else:
            options, meanings = [str(i) for i in range(len(question.criteria))], list(question.criteria)
        if len(options) > len(self.labels[question.type]):
            raise StructuredDecisionError(
                f"question {question.id!r}: at most {len(self.labels[question.type])} options for this model"
            )
        return options, meanings

    def _rendered(self, request: record.SystemOneRequest) -> RenderedRequest:
        if len(request.questions) > self.max_questions:
            raise StructuredDecisionError(f"questions: at most {self.max_questions} for this model")
        try:
            state = _nemotron_dumps(request.state)
        except ValueError as error:
            raise StructuredDecisionError(f"state: {error}") from error
        input_ids: list[int] = []
        seq_lens, read_spans = [], []
        for question in request.questions:
            options, meanings = self.checkpoint_question(question)
            # A record writes absent instructions as ""
            instructions = question.instructions if question.instructions != "" else None
            codes = self.labels[question.type][: len(options)]
            prompt_ids = self._token_ids(state, instructions, options, codes, meanings)
            if len(prompt_ids) > self.max_input_tokens:
                raise StructuredDecisionError(
                    f"question {question.id!r}: {len(prompt_ids)} prompt tokens exceed the checkpoint's "
                    f"max_input_tokens={self.max_input_tokens}; a prompt is read in one step and is not truncated"
                )
            input_ids += prompt_ids
            seq_lens.append(len(prompt_ids))
            read_spans.append([(len(input_ids) - 1, len(input_ids))])
        return RenderedRequest(input_ids=input_ids, seq_lens=seq_lens, read_spans=read_spans)

    def render_request(self, request: record.SystemOneRequest, max_tokens: int) -> RenderedRequest | None:
        """vLLM's prompt of each question, each an attention segment read at its mask token. A request vLLM refuses is
        skipped. Not bounded by ``max_tokens``: a longer rendering is skipped."""
        try:
            return self._rendered(request)
        except StructuredDecisionError as error:
            get_logger().warning(f"Skipping record {request.id!r}: vLLM refuses it: {error}")
            return None

    def option_logits(
        self, model: nn.Module, hidden_states: Tensor, input_ids: Tensor, questions: list[ReadQuestion]
    ) -> Tensor:
        """Each question's logits of its options' codes at its mask token, from the LM head's rows of those tokens, over
        the checkpoint's temperature of its type, as vLLM reads the logprobs of the token after the prompt."""
        positions = [question.reads[0][0] for question in questions]
        codes = [self.codes[question.type][: len(question.options)] for question in questions]
        logits = lm_head_logits(model, hidden_states, positions, codes)
        temperatures = [self.temperature.get(question.type, 1.0) for question in questions]
        if all(temperature == 1.0 for temperature in temperatures):
            return logits
        scale = [1 / t for t, question in zip(temperatures, questions) for _ in question.options]
        return logits * logits.new_tensor(scale)
