# Written for this PR, except two blocks ported from vLLM v0.34.0 (Apache-2.0, Copyright contributors to the vLLM
# project), each between "# --- Begin port of vLLM v0.34.0" and "# --- End port ---". Each marker gives
# the source lines and what differs.
"""Clef-Flash's System One strategy: vLLM v0.34.0's ClefFlashStrategy prompt, read by its joint schema pooler."""

from itertools import groupby, islice

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from prime_rl.trainer.models.qwen3_5.clef_joint_schema import joint_schema_indices, segment_mean
from prime_rl.trainer.sft.clef_flash.prompt import ClefFlashPrompt, StructuredDecisionError, parse_questions
from prime_rl.trainer.sft.system_one.data import (
    SYSTEM_ONE_STRATEGIES,
    PackedQuestion,
    RenderedRequest,
    SystemOneRequest,
    SystemOneStrategy,
)
from prime_rl.utils.logger import get_logger


# --- Begin port of vLLM v0.34.0 vllm/entrypoints/openai/decisions/strategies.py:998-1017
# (JointSchemaStrategy._options): only its option order, over a PackedQuestion's option ids, without the indices,
# the descriptions or the refusal of other question types ---
def head_order(q: PackedQuestion) -> list[str]:
    """The head's option order, as vLLM's prompt lists the options: noul true then false, choices sorted by name,
    score levels by index."""
    return ["true", "false"] if q.type == "noul" else sorted(q.options) if q.type == "choice" else q.options


# --- End port ---


class ClefFlashStrategy(SystemOneStrategy):
    """vLLM's ClefFlashStrategy, text only: the state, then every question with its options, in one prompt and one
    attention segment. A question's read spans are its instructions, then its options in the head's order."""

    def __init__(self, tokenizer, config):
        super().__init__(tokenizer, config)
        self.prompt = ClefFlashPrompt(tokenizer)

    def render_request(self, request: SystemOneRequest, max_tokens: int) -> RenderedRequest | None:
        """vLLM's prompt, with the state cut to 16384 tokens as vLLM cuts it. A request vLLM refuses is skipped."""
        specs = {
            q.id: {"type": q.type, "instructions": q.instructions, "criteria": q.criteria} for q in request.questions
        }
        state = self.prompt.render_state(request.state)
        try:
            questions = parse_questions(specs, self.prompt.limits())
            input_ids, schema, _ = self.prompt.encode(questions, state)
        except StructuredDecisionError as error:
            get_logger().warning(f"Skipping record {request.id!r}: vLLM refuses it: {error}")
            return None
        if (n := len(input_ids)) == self.prompt.max_length <= max_tokens:
            uncut = len(self.prompt.encode(questions, "")[0]) + len(self.prompt._tokens(state))
            if uncut > n:
                get_logger().warning(f"Record {request.id!r}: its state is cut by {uncut - n} tokens, as vLLM cuts it")
        # vLLM's spans count from the prompt's end
        options = iter([(n + start, n + end) for start, end in schema["option_spans"]])
        read_spans = [
            [(n + start, n + end), *islice(options, count)]
            for (start, end), count in zip(schema["question_spans"], schema["option_counts"])
        ]
        return {"input_ids": input_ids, "seq_lens": [n], "read_spans": read_spans}

    def option_logits(
        self, model: nn.Module, hidden_states: Tensor, input_ids: Tensor, packed_questions: list[PackedQuestion]
    ) -> Tensor:
        """vLLM's joint schema pooler on each record, then each question's logits from the head's option order into
        ``Question.options`` order."""
        logits, order, offset = [], [], 0
        for (start, end), group in groupby(packed_questions, key=lambda q: q.record_span):
            group = list(group)
            # --- Begin port of vLLM v0.34.0 vllm/model_executor/models/clef_joint_schema.py:283-297
            # (JointSchemaPooler.forward, for one prompt) and vllm/model_executor/models/clef_flash.py:43-44
            # (ClefFlashForJointSchema._embed_lexical): the schema comes from the record's read spans rather than
            # parse_joint_schema over PoolingParams.extra_kwargs; the lexical embeddings are F.embedding on
            # lm_head.weight (vLLM: VocabParallelEmbedding.forward on lm_head) of token ids indexed on the device
            # (vLLM: async_tensor_h2d of the CPU prompt ids); the logits skip the per-question softmax of lines
            # 298-303 ---
            # The schema as vLLM parses it for this record's prompt: the questions' spans, then the options'
            spans = [q.read_spans[0] for q in group] + [span for q in group for span in q.read_spans[1:]]
            schema, lexical_ids, lexical_span_ids = joint_schema_indices(
                [ClefFlashPrompt.TYPE_IDS[q.type] for q in group],
                [(s - start, e - start) for s, e in spans],
                [len(q.read_spans) - 1 for q in group],
                hidden_states.device,
            )
            # The untied LM head's whole weight: it shares the final norm's FSDP unit, gathered through the forward
            embeddings = F.embedding(input_ids[start:end][lexical_ids], model.lm_head.weight)
            lexical = segment_mean(embeddings, lexical_span_ids, schema.span_lengths[len(group) :])
            logits.append(model.pooler.head(hidden_states[start:end], lexical, schema).float())
            # --- End port ---
            for q in group:
                head = head_order(q)
                order += [offset + head.index(option) for option in q.options]
                offset += len(q.options)
        return torch.cat(logits)[torch.tensor(order, device=hidden_states.device)]


SYSTEM_ONE_STRATEGIES["ClefFlashForJointSchema"] = ClefFlashStrategy  # vLLM's key for Clef-Flash
