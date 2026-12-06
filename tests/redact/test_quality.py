import pytest
import torch

from thinkbooster.redact.calibration import calibrate
from thinkbooster.redact.comparison import paired_success
from thinkbooster.redact.generation import HFActionGenerator, command_prefix_filter


def test_invalid_decisions_count_in_random_denominator():
    cal = calibrate([[1, None], [2, 3]], 1)
    assert cal["random_probability"] == 0.5
    assert cal["threshold"] == 1 and cal["mean_deferrals"] == 1


def test_paired_success_matches_by_id():
    a = [{"game": "a", "success": True}, {"game": "b", "success": False}]
    b = [{"game": "b", "success": False}, {"game": "a", "success": False}]
    result = paired_success(a, b, "game")
    assert (result["gains"], result["losses"], result["delta"]) == (1, 0, 0.5)
    assert result["ci95"][0] < 0 < result["ci95"][1]
    with pytest.raises(ValueError, match="same episode IDs"):
        paired_success(a, b[:1], "game")


def test_constrained_hf_scores_raw_logits_and_counts_flops():
    from transformers import GPT2Config, GPT2LMHeadModel

    class Tokenizer:
        eos_token_id = 2

        def apply_chat_template(self, *args, **kwargs):
            return torch.tensor([[3, 4]])

        def encode(self, text, **kwargs):
            return [int(c) for c in text]

        def decode(self, ids, **kwargs):
            return "".join(map(str, ids))

    tokenizer = Tokenizer()
    allow = command_prefix_filter(tokenizer, ["3", "34"], 2, 3, [2])
    assert set(allow(0, torch.tensor([7, 7, 3]))) == {2, 4}
    with pytest.raises(ValueError, match="token budget"):
        command_prefix_filter(tokenizer, ["345"], 2, 3, [2])
    model = GPT2LMHeadModel(
        GPT2Config(
            vocab_size=8, n_layer=1, n_head=1, n_embd=8, eos_token_id=2, pad_token_id=2
        )
    ).eval()
    with torch.inference_mode():
        raw = model(torch.tensor([[3, 4]])).logits[0, -1].float().log_softmax(-1)
    gen = HFActionGenerator(model, tokenizer, measure_flops=True)
    turn = gen([], 2, "entropy", commands=["3"])
    assert turn.message["content"] == "3" and turn.output_tokens == 2
    assert turn.logprobs == pytest.approx([raw[3].item()])
    assert turn.entropies == pytest.approx([torch.special.entr(raw.exp()).sum().item()])
    assert turn.flops > 0
