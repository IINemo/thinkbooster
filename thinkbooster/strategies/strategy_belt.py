"""End thinking using a fitted policy on frozen BELT signals."""

import inspect

from thinkbooster.belt import BeltStoppingPolicy
from thinkbooster.belt.blocks import (
    BLOCK_SEPARATOR,
    BLOCK_STOP_STRING,
    CLOSE_TAG,
    block_count,
    ends_on_block,
)
from thinkbooster.generators.base import (
    StepCandidate,
    StepCandidateGeneratorBase,
    convert_trajectory_to_string,
)
from thinkbooster.utils.answer_extraction import extract_answer

from .strategy_base import StrategyBase


def _final_answer(text):
    """The answer written after thinking closed, else one from the whole text.

    Reasoning can mention or draft an answer ("put it in <answer> tags",
    a \\boxed{} guess), so the answer phase after the last </think> is read
    first.
    """
    if CLOSE_TAG in text:
        answer = extract_answer(text.rsplit(CLOSE_TAG, 1)[1])
        if answer:
            return answer
    return extract_answer(text)


def _completion_reason(candidate):
    reason = (candidate.other_data or {}).get("completion_reason")
    return reason.value if hasattr(reason, "value") else reason


def _belt_chat(request):
    """Drop an empty leading system turn: BELT's probe was trained on a
    user-only chat, and Qwen3's template renders an empty system block."""
    if request and request[0].get("role") == "system":
        if not (request[0].get("content") or "").strip():
            return list(request[1:])
    return request


def _close_text(trajectory):
    # BELT closes right after a block end ("</think>\n\n"), whatever the
    # separator's whitespace; a mid-block cut gets its own line first.
    text = convert_trajectory_to_string(trajectory)
    return CLOSE_TAG + "\n\n" if ends_on_block(text) else "\n</think>\n\n"


def _accepts_step_options(method):
    try:
        params = inspect.signature(method).parameters
    except (TypeError, ValueError):
        return False
    return any(p.kind is p.VAR_KEYWORD for p in params.values()) or {
        "stop_tokens_override",
        "include_stop_str_in_output",
        "truncate_at_sentence",
    } <= set(params)


def _answer_is_complete(candidate):
    return bool(
        candidate.is_trajectory_complete
        and (candidate.raw_text or candidate.text).strip()
        and getattr(candidate.output, "finish_reason", None) != "length"
        and _completion_reason(candidate)
        not in ("context_limit", "repetition_detected", "garbage_detected")
    )


class StrategyBELT(StrategyBase):
    """One reasoning trajectory per request, with explicit BELT stopping.

    Each step is one BELT block: generation stops on a blank line and keeps it,
    and the policy is queried only when the thinking text ends on a block end.
    `min_steps`, `max_blocks` and `query_stride` count blocks as BELT does
    (block 1 is never a decision); `max_steps` caps generation rounds.
    """

    def __init__(
        self,
        step_generator,
        scorer,
        policy,
        max_steps=1024,
        min_steps=2,
        query_stride=1,
        max_blocks=128,
        block_stop_strings=None,
    ):
        if step_generator is None or not hasattr(scorer, "score_prefix"):
            raise ValueError("BELT requires a step generator and a BELT prefix scorer")
        for name in (
            "generate_step_candidates_batch",
            "generate_answer_candidates_batch",
        ):
            if not callable(getattr(step_generator, name, None)) or getattr(
                type(step_generator), name, None
            ) is getattr(StepCandidateGeneratorBase, name):
                raise ValueError(
                    "BELT stopping requires implemented batched step and answer APIs; "
                    "use VLLMStepGenerator or a compatible generator"
                )
        if not _accepts_step_options(step_generator.generate_step_candidates_batch):
            raise ValueError(
                "BELT blocks need per-call stop strings and untrimmed output "
                "(stop_tokens_override, include_stop_str_in_output, "
                "truncate_at_sentence)"
            )
        # vLLM ignores stop strings until min_tokens, which would merge short
        # blocks (BELT's average about 40 tokens) into one step.
        if getattr(step_generator, "min_step_tokens", 0):
            raise ValueError("BELT blocks require strategy.min_step_tokens=0")
        thinking_mode = bool(
            getattr(
                step_generator,
                "thinking_mode",
                getattr(step_generator, "use_thinking_mode", False),
            )
        )
        # The reader scores enable_thinking=True prompts, and a stop must close
        # an open thinking block. Without thinking, a "stop" would be reported
        # for what is really a free continuation of the answer phase.
        if not thinking_mode or getattr(step_generator, "disable_thinking_mode", None):
            raise ValueError(
                "BELT stopping requires a thinking-mode generator "
                "(thinking_mode=True and disable_thinking_mode not set)"
            )
        if type(max_steps) is not int or max_steps < 1:
            raise ValueError("max_steps must be a positive integer")
        if (
            type(max_blocks) is not int
            or type(min_steps) is not int
            or not 1 <= min_steps <= max_blocks
        ):
            raise ValueError("Require 1 <= min_steps <= max_blocks")
        if type(query_stride) is not int or query_stride < 1:
            raise ValueError("query_stride must be a positive integer")
        if not isinstance(policy, BeltStoppingPolicy):
            policy = BeltStoppingPolicy.from_file(policy)
        policy.validate_checkpoint(getattr(scorer, "checkpoint_sha256", None))
        self.step_generator = step_generator
        self.scorer = scorer
        self.policy = policy
        self.max_steps = max_steps
        self.min_steps = min_steps
        self.query_stride = query_stride
        self.max_blocks = max_blocks
        # Every stop string must be a blank line BLOCK_SEPARATOR counts as a
        # block end. Qwen3.6 writes some paragraph breaks as indented blank
        # lines ("\n    \n"); with "\n\n" alone those blocks merge into
        # the next step and their decisions are skipped (BELT_v2's fix).
        stops = list(block_stop_strings or [BLOCK_STOP_STRING])
        for stop in stops:
            if not isinstance(stop, str) or not BLOCK_SEPARATOR.fullmatch(stop):
                raise ValueError(f"BELT block stop {stop!r} is not a blank line")
        self.block_stop_strings = stops
        self.thinking_mode = thinking_mode

    def generate_trajectories_batch(
        self, requests, sample_indices=None, save_callback=None
    ):
        if sample_indices is None:
            sample_indices = list(range(len(requests)))
        if len(sample_indices) != len(requests):
            raise ValueError("sample_indices must match requests")
        if len(set(sample_indices)) != len(sample_indices):
            raise ValueError("sample_indices must be unique within a BELT batch")
        if not requests:
            return []
        requests = [_belt_chat(request) for request in requests]
        self._check_cancelled()
        self.step_generator.reset_per_sample_stats()
        model = getattr(self.step_generator, "model", None)
        if model is not None and hasattr(model, "reset_hs_step_cache"):
            model.reset_hs_step_cache()
        trajectories = [[] for _ in requests]
        decisions = [[] for _ in requests]
        reasons = [None for _ in requests]
        completed = [False for _ in requests]
        answer_text = [None for _ in requests]
        reasoning_steps = [0 for _ in requests]
        injected_control_text = [[] for _ in requests]
        last_block = [0 for _ in requests]
        # Limit that ended reasoning before a stop; the answer is then forced,
        # as online best-of-n does, instead of grading the thinking text.
        forced = [None for _ in requests]
        active = list(range(len(requests)))

        def generate_answers(answering):
            """Close thinking where still open and generate one final answer."""
            self._check_cancelled()
            for i in answering:
                if trajectories[i] and forced[i]:
                    # The limit marked the last step complete, and the generator
                    # skips answering complete trajectories.
                    trajectories[i][-1].is_trajectory_complete = False
                if (
                    self.thinking_mode
                    and "</think>" not in convert_trajectory_to_string(trajectories[i])
                ):
                    close = _close_text(trajectories[i])
                    trajectories[i].append(
                        StepCandidate(
                            text=close,
                            token_ids=[],
                            is_complete=True,
                            is_trajectory_complete=False,
                            is_thinking_complete=True,
                            other_data={"belt_control_text": True},
                        )
                    )
                    injected_control_text[i].append(close)
            answers = self.step_generator.generate_answer_candidates_batch(
                requests=[requests[i] for i in answering],
                trajectories=[trajectories[i] for i in answering],
                candidates_per_step=1,
                sample_ids=[sample_indices[i] for i in answering],
            )
            if len(answers) != len(answering):
                raise RuntimeError(
                    "BELT answer generator returned the wrong batch size"
                )
            for i, candidates in zip(answering, answers):
                if not candidates:
                    if not forced[i]:
                        reasons[i] = "answer_generation_failed"
                    continue
                if len(candidates) != 1:
                    raise RuntimeError("BELT expects one answer per sample")
                final = candidates[0]
                trajectories[i].append(final)
                answer_text[i] = final.raw_text or final.text
                completed[i] = _answer_is_complete(final)
                # A forced answer keeps the limit as its reason; `completed`
                # says whether the answer itself is usable.
                if not completed[i] and not forced[i]:
                    reasons[i] = "answer_incomplete"

        for step in range(1, self.max_steps + 1):
            if not active:
                break
            self._check_cancelled()
            outputs = self.step_generator.generate_step_candidates_batch(
                requests=[requests[i] for i in active],
                trajectories=[trajectories[i] for i in active],
                candidates_per_step=1,
                compute_uncertainty=False,
                sample_ids=[sample_indices[i] for i in active],
                stop_tokens_override=[*self.block_stop_strings, CLOSE_TAG],
                include_stop_str_in_output=True,
                truncate_at_sentence=False,
            )
            if len(outputs) != len(active):
                raise RuntimeError("BELT generator returned the wrong batch size")
            continuing, answering = [], []
            for i, candidates in zip(active, outputs):
                self._check_cancelled()
                if not candidates:
                    reasons[i] = "generation_failed"
                    continue
                if len(candidates) != 1:
                    raise RuntimeError("BELT expects one candidate per active sample")
                candidate = candidates[0]
                trajectories[i].append(candidate)
                reasoning_steps[i] += 1
                reason = _completion_reason(candidate)
                if reason in (
                    "context_limit",
                    "repetition_detected",
                    "garbage_detected",
                ):
                    reasons[i] = forced[i] = reason
                    answering.append(i)
                    continue
                text = candidate.raw_text or candidate.text
                closed_thinking = (
                    "</think>" in text and not text.split("</think>", 1)[1].strip()
                )
                if (
                    candidate.is_thinking_complete
                    and not candidate.is_trajectory_complete
                ) or (self.thinking_mode and closed_thinking):
                    reasons[i] = "thinking_complete"
                    answering.append(i)
                    continue
                if candidate.is_trajectory_complete:
                    completed[i] = _answer_is_complete(candidate)
                    reasons[i] = (
                        "natural_completion" if completed[i] else "answer_incomplete"
                    )
                    continue
                if candidate.is_thinking_complete:
                    reasons[i] = "thinking_complete"
                    answering.append(i)
                    continue
                prefix = convert_trajectory_to_string(trajectories[i])
                block = block_count(prefix)
                # One decision per new block end; a step that stops mid-block
                # (length cut) or adds only whitespace is not a boundary.
                if not ends_on_block(prefix) or block <= last_block[i]:
                    continuing.append(i)
                    continue
                last_block[i] = block
                if (
                    self.min_steps <= block <= self.max_blocks
                    and block % self.query_stride == 0
                ):
                    signal = self.scorer.score_prefix(requests[i], trajectories[i])
                    value = self.policy.decision_logit(signal)
                    stop = value >= self.policy.threshold
                    decisions[i].append(
                        {
                            "step": len(trajectories[i]),
                            "block": block,
                            "prefix_tokens": signal.prefix_tokens,
                            "beliefs": dict(signal.beliefs),
                            "policy_logit": value,
                            "threshold": self.policy.threshold,
                            "stop": stop,
                            "checkpoint_sha256": signal.checkpoint_sha256,
                        }
                    )
                    if stop:
                        reasons[i] = "belt_stop"
                        answering.append(i)
                        continue
                continuing.append(i)
            if answering:
                generate_answers(answering)
            active = continuing

        for i in active:
            reasons[i] = forced[i] = "max_steps"
        if active:
            generate_answers(active)
        results = []
        scoring_metadata = dict(
            getattr(self.scorer, "metadata", {"scoring_backend": "hf"})
        )
        if "backend_stats" in scoring_metadata:
            scoring_metadata["backend_stats_scope"] = "strategy_batch"
        for i, trajectory in enumerate(trajectories):
            text = convert_trajectory_to_string(trajectory)
            validity_scores = [None] * len(trajectory)
            for decision in decisions[i]:
                validity_scores[decision["step"] - 1] = decision["beliefs"]["q"]
            results.append(
                {
                    "trajectory": text,
                    "extracted_answer": _final_answer(text),
                    "steps": trajectory,
                    "answer_step": answer_text[i],
                    "reasoning_steps": reasoning_steps[i],
                    "validity_scores": validity_scores,
                    "completed": completed[i],
                    "completion_reason": reasons[i],
                    "context_limit_hit": any(
                        _completion_reason(s) == "context_limit" for s in trajectory
                    ),
                    "max_steps_hit": reasons[i] == "max_steps",
                    "token_stats": self.step_generator.get_sample_stats_for(
                        sample_indices[i]
                    ),
                    "metadata": {
                        **scoring_metadata,
                        "strategy": "belt",
                        "feature_space": self.policy.feature_space,
                        "hidden_dtype": self.policy.hidden_dtype,
                        "checkpoint_sha256": self.policy.checkpoint_sha256,
                        "decisions": decisions[i],
                        "injected_control_text": injected_control_text[i],
                        "forced_answer_reason": forced[i],
                        "scoring_cost_in_token_stats": False,
                    },
                }
            )
        if save_callback is not None:
            save_callback(results, phase="belt")
        return results

    def cleanup(self):
        if hasattr(self.scorer, "cleanup"):
            self.scorer.cleanup()
