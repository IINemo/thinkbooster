import math
import os

import pytest
import torch

from thinkbooster.redact.generation import APIActionGenerator, HFActionGenerator
from thinkbooster.strategies import StrategyReDAct


def test_hf_metric_uses_generated_tokens_and_raw_logits():
    from types import SimpleNamespace

    class Tokenizer:
        eos_token_id = 2

        def apply_chat_template(self, *args, **kwargs):
            return torch.tensor([[2, 0, 1]])

        def decode(self, ids, **kwargs):
            assert ids == [0, 1]
            return "turn right"

    class Model:
        device = torch.device("cpu")
        generation_config = SimpleNamespace(eos_token_id=[2])

        def generate(self, inputs, **options):
            assert options["output_logits"]
            return SimpleNamespace(
                sequences=torch.tensor([[2, 0, 1, 0, 1, 2]]),
                logits=[
                    torch.log(torch.tensor([p]))
                    for p in ([0.5, 0.25, 0.25], [0.1, 0.8, 0.1], [0.05, 0.05, 0.9])
                ],
            )

    gen = HFActionGenerator(Model(), Tokenizer())
    for metric, expected in [
        ("perplexity", -math.log(0.5 * 0.8) / 2),
        ("sequence_prob", -math.log(0.5 * 0.8)),
        (
            "entropy",
            -sum(p * math.log(p) for p in [0.5, 0.25, 0.25, 0.1, 0.8, 0.1]) / 2,
        ),
    ]:
        turn = gen([], 8, metric)
        assert turn.uncertainty(metric) == pytest.approx(expected)
        assert (turn.input_tokens, turn.output_tokens) == (3, 3)


@pytest.mark.integration
def test_live_model_endpoints():
    """Set REDACT_SMALL_MODEL / REDACT_LARGE_MODEL and OpenAI client environment."""
    from openai import OpenAI

    if not all(os.getenv(key) for key in ("REDACT_SMALL_MODEL", "REDACT_LARGE_MODEL")):
        pytest.skip("Configure two live endpoints/models to enable")
    with OpenAI() as client:
        small = APIActionGenerator(client, os.environ["REDACT_SMALL_MODEL"])
        large = APIActionGenerator(client, os.environ["REDACT_LARGE_MODEL"])
        for threshold, role in [(-1, "large"), (1e4, "small")]:
            result = StrategyReDAct(small, large, threshold).decide(
                [{"role": "user", "content": "Only available action: forward."}],
                ["forward"],
            )
            assert result["completed"]
            assert result["metadata"]["selected_model"] == role
