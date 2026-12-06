"""Reason-Defer-Act: select one action for the current environment state."""

import json
import math
import random

from thinkbooster.models.tool_calls import assistant_message_text, is_well_formed_turn
from thinkbooster.redact.generation import ESTIMATORS

from .strategy_base import StrategyBase


class StrategyReDAct(StrategyBase):
    def __init__(
        self,
        small_generator,
        large_generator,
        threshold=None,
        metric="perplexity",
        mode="redact",
        random_probability=None,
        seed=0,
        reasoning_tokens=128,
        action_tokens=48,
        tools=None,
        constrain_actions=False,
        prompt_templates=None,
    ):
        if metric not in ESTIMATORS:
            raise ValueError(f"Unsupported action metric: {metric}")
        if mode not in {"redact", "small_only", "large_only", "random", "calibrate"}:
            raise ValueError(f"Invalid ReDAct mode: {mode}")
        if mode == "redact" and (threshold is None or not math.isfinite(threshold)):
            raise ValueError("ReDAct requires a finite threshold")
        if mode == "random" and (
            random_probability is None or not 0 <= random_probability <= 1
        ):
            raise ValueError("Random baseline requires a probability in [0, 1]")
        if min(reasoning_tokens, action_tokens) < 1:
            raise ValueError("Generation token limits must be positive")
        self.generators = {
            role: (
                generator.as_action_generator()
                if hasattr(generator, "as_action_generator")
                else generator
            )
            for role, generator in (
                ("small", small_generator),
                ("large", large_generator),
            )
        }
        self.threshold, self.metric, self.mode = threshold, metric, mode
        self.random_probability = random_probability
        self.rng = random.Random(seed)
        self.reasoning_tokens, self.action_tokens = reasoning_tokens, action_tokens
        self.tools = tools
        self.constrain_actions = constrain_actions
        self.prompt_templates = prompt_templates

    def decide(self, context, commands=None, sample_idx=0):
        """Select an action without advancing the environment."""
        if self.constrain_actions and (not commands or self.tools):
            raise ValueError(
                "Constrained decoding requires a nonempty list of text commands"
            )
        usage = {
            role: {"calls": 0, "input_tokens": 0, "output_tokens": 0}
            for role in self.generators
        }

        def generate(role, messages, limit, metric=None, tools=None, **kwargs):
            self._check_cancelled()
            turn = self.generators[role](
                messages, limit, metric=metric, tools=tools, **kwargs
            )
            usage[role]["calls"] += 1
            usage[role]["input_tokens"] += turn.input_tokens
            usage[role]["output_tokens"] += turn.output_tokens
            if turn.flops is not None:
                usage[role]["flops"] = usage[role].get("flops", 0) + turn.flops
            return turn

        def proposal(role, metric=None):
            prompt = "Briefly reason about the current state and next action."
            if commands:
                prompt += " Available commands: " + ", ".join(commands)
            if self.tools and self.tools.get("tools"):
                prompt += " Available tools: " + json.dumps(self.tools["tools"])
            reasoning_messages = [*context, {"role": "user", "content": prompt}]
            if self.prompt_templates:
                fields = {
                    "DESCRIPTION": context[0]["content"],
                    "HISTORY": "\n".join(
                        f"{m['role']}: {m['content']}" for m in context[1:]
                    ),
                    "AVAILABLE_COMMANDS": "\n".join(commands),
                }
                reasoning_messages = [
                    {
                        "role": "user",
                        "content": self.prompt_templates["reasoning"].format(**fields),
                    }
                ]
            reasoning = generate(
                role,
                reasoning_messages,
                self.reasoning_tokens,
            )
            thought = reasoning.message.get("content")
            if not thought or reasoning.message.get("tool_calls"):
                raise ValueError("Expected a textual reasoning turn")
            instruction = "Output exactly one next action, with no explanation."
            if commands:
                instruction += " Output exactly one of: " + ", ".join(commands)
            action_messages = [
                *context,
                {"role": "assistant", "content": thought},
                {"role": "user", "content": instruction},
            ]
            if self.prompt_templates:
                prompt = self.prompt_templates["action"].format(
                    **fields, THOUGHTS=thought
                )
                action_messages = [{"role": "user", "content": prompt}]
            action = generate(
                role,
                action_messages,
                self.action_tokens,
                metric,
                self.tools,
                **({"commands": commands} if self.constrain_actions else {}),
            )
            return action

        def valid_action(turn):
            action = assistant_message_text(turn.message).strip()
            return bool(
                action
                and is_well_formed_turn(turn.message, turn.finish_reason)
                and (commands is None or action in commands)
            )

        role = "large" if self.mode == "large_only" else "small"
        metric = self.metric if self.mode in {"redact", "calibrate"} else None
        turn = proposal(role, metric)
        valid = valid_action(turn)
        score = turn.uncertainty(metric) if valid and metric else None
        deferred = (self.mode == "redact" and valid and score > self.threshold) or (
            self.mode == "random" and self.rng.random() < self.random_probability
        )
        if deferred:
            role = "large"
            turn = proposal(role)
            valid = valid_action(turn)
        self._check_cancelled()
        action = assistant_message_text(turn.message).strip()
        return {
            "sample_idx": sample_idx,
            "trajectory": action,
            "extracted_answer": action,
            "assistant_message": turn.message,
            "finish_reason": turn.finish_reason,
            "completed": valid,
            "completion_reason": turn.finish_reason if valid else "invalid_action",
            "metadata": {
                "strategy": "redact",
                "selected_model": role,
                "uncertainty": score,
                "threshold": self.threshold,
                "deferred": deferred,
                "usage_by_model": usage,
            },
            "token_stats": {
                key: sum(row[key] for row in usage.values())
                for key in ("input_tokens", "output_tokens")
            },
        }

    def generate_trajectories_batch(
        self, requests, sample_indices=None, save_callback=None
    ):
        indices = range(len(requests)) if sample_indices is None else sample_indices
        results = [
            self.decide(chat, sample_idx=index)
            for chat, index in zip(requests, indices, strict=True)
        ]
        if save_callback:
            save_callback(results, phase="post_generation")
        return results
