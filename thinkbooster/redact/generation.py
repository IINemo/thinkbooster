"""Complete ReAct turns with evidence aligned to the generated action."""

import json
import math
import uuid
from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache

from lm_polygraph.estimators import (
    MaximumSequenceProbability,
    MeanTokenEntropy,
    Perplexity,
)
from openai import BadRequestError, UnprocessableEntityError


class ActionEvidenceError(ValueError):
    """The backend cannot score the generated action on the requested scale."""


ESTIMATORS = {
    "perplexity": Perplexity,
    "sequence_prob": MaximumSequenceProbability,
    "entropy": MeanTokenEntropy,
}


@lru_cache(maxsize=len(ESTIMATORS))
def _estimator(metric):
    return ESTIMATORS[metric]()


@dataclass
class Turn:
    message: dict
    input_tokens: int
    output_tokens: int
    finish_reason: str
    logprobs: list[float] | None = None
    entropies: list[float] | None = None

    def uncertainty(self, metric):
        entropy = metric == "entropy"
        values = self.entropies if entropy else self.logprobs
        if not values or any(
            not math.isfinite(x) or (x < 0 if entropy else x > 0) for x in values
        ):
            raise ActionEvidenceError(
                f"Missing or invalid action evidence for {metric}"
            )
        key = "entropy" if entropy else "greedy_log_likelihoods"
        return float(_estimator(metric)({key: [values]})[0])


class APIActionGenerator:
    """Complete turns using an existing OpenAI client (no TTS step truncation)."""

    def __init__(self, client, model, temperature=0.0):
        self.client = client
        self.model = model
        self.temperature = temperature

    def __call__(self, messages, max_tokens, metric=None, tools=None):
        if metric == "entropy":
            raise ActionEvidenceError(
                "Exact MTE requires full logits. Use the HF backend."
            )
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=self.temperature,
                stream=False,
                logprobs=bool(metric),
                **(tools or {}),
            )
        except (BadRequestError, UnprocessableEntityError) as exc:
            if metric and "logprob" in exc.message.lower():
                raise ActionEvidenceError(
                    "Endpoint rejected action logprobs for this request. "
                    "Use a backend that supplies probabilities for the action format."
                ) from exc
            raise
        choice = response.choices[0]
        message = choice.message.model_dump(
            include={"role", "content", "tool_calls"}, exclude_none=True
        )
        message.setdefault("content", None)
        values = None
        if metric:
            if message.get("tool_calls"):
                raise ActionEvidenceError(
                    "OpenAI content logprobs do not cover native tool calls"
                )
            tokens = getattr(choice.logprobs, "content", None) or []
            # Bytes preserve split UTF-8 characters that token display strings can lose.
            raw = b"".join(
                bytes(t.bytes) if t.bytes is not None else t.token.encode()
                for t in tokens
            )
            if not tokens or raw != (message["content"] or "").encode():
                raise ActionEvidenceError(
                    "Missing or misaligned generated action logprobs"
                )
            if any(t.logprob <= -9999 for t in tokens):
                raise ActionEvidenceError(
                    "Provider returned an unavailable token logprob"
                )
            values = [t.logprob for t in tokens]
        if response.usage is None:
            raise ValueError("Endpoint must report prompt and completion token usage")
        return Turn(
            message,
            response.usage.prompt_tokens,
            response.usage.completion_tokens,
            choice.finish_reason,
            logprobs=values,
        )


class HFActionGenerator:
    """Greedy complete turns with raw pre-sampling logits from a causal LM."""

    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer

    def __call__(self, messages, max_tokens, metric=None, tools=None):
        import torch

        options = tools or {}
        if options.get("tool_choice") not in (None, "auto", "none") or options.get(
            "parallel_tool_calls"
        ):
            raise ValueError(
                "Local Qwen tool mode supports a single automatic tool call"
            )
        definitions = (
            options.get("tools") if options.get("tool_choice") != "none" else None
        )
        # Qwen templates expect historical tool arguments as JSON objects.
        messages = deepcopy(messages)
        for message in messages:
            for call in message.get("tool_calls") or []:
                args = call["function"]["arguments"]
                if isinstance(args, str):
                    call["function"]["arguments"] = json.loads(args or "{}")
        ids = self.tokenizer.apply_chat_template(
            messages,
            tools=definitions,
            add_generation_prompt=True,
            enable_thinking=False,
            return_tensors="pt",
        ).to(self.model.device)
        with torch.inference_mode():
            output = self.model.generate(
                ids,
                attention_mask=torch.ones_like(ids),
                do_sample=False,
                max_new_tokens=max_tokens,
                return_dict_in_generate=True,
                output_logits=bool(metric),
                pad_token_id=self.tokenizer.eos_token_id,
            )
        generated = output.sequences[0, ids.shape[1] :].tolist()
        eos = self.model.generation_config.eos_token_id
        stopped = bool(
            generated and generated[-1] in (eos if isinstance(eos, list) else [eos])
        )
        action_ids = generated[:-1] if stopped else generated
        text = self.tokenizer.decode(
            action_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        message = {"role": "assistant", "content": text}
        finish = "stop" if stopped else "length"
        if definitions and "<tool_call>" in text:
            # Qwen emits the entire native action inside one tagged JSON block.
            # Reject mixed prose: evidence must describe the action alone.
            block = text.strip()
            if not (
                block.startswith("<tool_call>")
                and block.endswith("</tool_call>")
                and stopped
            ):
                raise ActionEvidenceError("Expected a complete isolated Qwen tool call")
            call = json.loads(block[len("<tool_call>") : -len("</tool_call>")])
            if call.get("name") not in {
                tool["function"]["name"] for tool in definitions
            } or not isinstance(call.get("arguments"), dict):
                raise ValueError("Invalid Qwen tool action")
            message = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_" + uuid.uuid4().hex,
                        "type": "function",
                        "function": {
                            "name": call["name"],
                            "arguments": json.dumps(call["arguments"]),
                        },
                    }
                ],
            }
            finish = "tool_calls"
        logprobs, entropies = [], []
        if metric:
            if output.logits is None or len(output.logits) != len(generated):
                raise ActionEvidenceError("Missing logits for generated action tokens")
            for token, logits in zip(
                action_ids, output.logits[: len(action_ids)], strict=True
            ):
                distribution = logits[0].float().log_softmax(-1)
                if metric == "entropy":
                    entropies.append(
                        torch.special.entr(distribution.exp()).sum().item()
                    )
                else:
                    logprobs.append(distribution[token].item())
        return Turn(message, ids.shape[1], len(generated), finish, logprobs, entropies)
