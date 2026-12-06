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


def test_random_draw_also_covers_invalid_proposal():
    from thinkbooster.redact.generation import Turn
    from thinkbooster.strategies import StrategyReDAct

    def model(text):
        return lambda *args, **kwargs: Turn(
            {"role": "assistant", "content": text}, 4, 1, "stop"
        )

    policy = StrategyReDAct(
        model("invalid"), model("left"), mode="random", random_probability=1
    )
    result = policy.decide([], ["left"])
    assert result["completed"] and result["metadata"]["deferred"]
    assert result["trajectory"] == "left"


def test_paper_templates_use_independent_reasoning_at_deferral():
    from thinkbooster.redact.generation import Turn
    from thinkbooster.strategies import StrategyReDAct

    calls = []

    def model(name):
        def generate(messages, *args, **kwargs):
            prompt = messages[0]["content"]
            calls.append((name, prompt))
            answer = name if prompt.startswith("reason ") else "left"
            return Turn({"role": "assistant", "content": answer}, 4, 1, "stop", [-1.0])

        return generate

    templates = {
        "reasoning": "reason {DESCRIPTION} {HISTORY} {AVAILABLE_COMMANDS}",
        "action": "act {DESCRIPTION} {HISTORY} {THOUGHTS} {AVAILABLE_COMMANDS}",
    }
    policy = StrategyReDAct(
        model("small"), model("large"), threshold=0.5, prompt_templates=templates
    )
    history = [
        {"role": "system", "content": "goal"},
        {"role": "user", "content": "north"},
    ]
    result = policy.decide(history, ["left", "right"])
    assert result["metadata"]["deferred"] and calls[0][1] == calls[2][1]
    assert "user: north" in calls[0][1] and "left\nright" in calls[0][1]
    assert (
        "small" in calls[1][1] and "large" in calls[3][1] and "small" not in calls[3][1]
    )


def test_flops_for_grouped_query_attention():
    from thinkbooster.redact.generation import attention_matmul_flops

    # Eight Q heads share two KV heads. Both matmuls run for all eight Q heads.
    assert attention_matmul_flops((1, 8, 3, 4), (1, 2, 5, 4), (1, 2, 5, 6)) == 2400


def test_dense_shape_reuse_matches_full_forward_measurements():
    import runpy
    from pathlib import Path

    from transformers import Qwen2Config, Qwen2ForCausalLM

    from thinkbooster.redact.generation import forward_flop_counter

    study = runpy.run_path(
        str(Path(__file__).resolve().parents[2] / "examples/redact_quality_study.py")
    )
    cfg = Qwen2Config(
        vocab_size=16,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        eos_token_id=None,
        pad_token_id=0,
    )
    model = Qwen2ForCausalLM(cfg).eval()
    examples = [
        torch.tensor([[1, 2, 3]]),
        torch.tensor([[4, 5, 6]]),
        torch.tensor([[4, 5]]),
    ]
    values = []
    for ids in examples:
        with forward_flop_counter() as counter:
            tokens = model.generate(
                ids,
                attention_mask=torch.ones_like(ids),
                max_new_tokens=3,
                do_sample=False,
            )
        values.append((tokens, counter.get_total_flops()))
    meter = study["DenseForwardMeter"](model)
    for ids, (expected, flops) in zip(examples, values, strict=True):
        before = meter.total
        tokens = model.generate(
            ids, attention_mask=torch.ones_like(ids), max_new_tokens=3, do_sample=False
        )
        assert torch.equal(tokens, expected)
        assert meter.total - before == flops > 0
    assert 0 < len(meter.shapes) < 9
