import json
from unittest.mock import patch

import httpx
import pytest
from openai import OpenAI

from service_app.core.strategy_manager import strategy_manager


def tool_message():
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_selected",
                "type": "function",
                "function": {"name": "move", "arguments": "{}"},
            }
        ],
    }


def upstream(messages, received):
    def respond(request):
        payload = json.loads(request.content)
        received.append(payload)
        message = messages.pop(0)
        content = message.get("content")
        # Providers can return valid content logprobs alongside an unscored native call.
        evidence = (
            {"content": [{"token": content, "logprob": -1.0, "top_logprobs": []}]}
            if content
            else None
        )
        return httpx.Response(
            200,
            json={
                "id": "x",
                "model": payload["model"],
                "created": 1,
                "object": "chat.completion",
                "usage": {
                    "prompt_tokens": 6,
                    "completion_tokens": 2,
                    "total_tokens": 8,
                },
                "choices": [
                    {
                        "index": 0,
                        "message": message,
                        "logprobs": evidence,
                        "finish_reason": (
                            "tool_calls" if message.get("tool_calls") else "stop"
                        ),
                    }
                ],
            },
        )

    return OpenAI(
        api_key="test", http_client=httpx.Client(transport=httpx.MockTransport(respond))
    )


def body(stream=False):
    return {
        "model": "small",
        "provider": "openai",
        "redact_large_model": "large",
        "redact_threshold": 0.5,
        "messages": [{"role": "user", "content": "Take a step"}],
        "tools": [
            {
                "type": "function",
                "function": {"name": "move", "parameters": {"type": "object"}},
            }
        ],
        "stream": stream,
    }


def msg(text):
    return {"role": "assistant", "content": text}


@pytest.mark.parametrize("stream", [False, True])
def test_only_selected_turn_published(test_client, stream):
    received = []
    client = upstream(
        [msg("small thought"), msg("discarded"), msg("large thought"), tool_message()],
        received,
    )
    with (
        client,
        patch.object(strategy_manager, "_get_or_create_client", return_value=client),
    ):
        response = test_client.post("/v1/redact/chat/completions", json=body(stream))
    assert response.status_code == 200
    assert "discarded" not in response.text
    assert "small thought" not in response.text
    assert [r["model"] for r in received] == ["small", "small", "large", "large"]
    assert received[0]["messages"] == received[2]["messages"]
    assert [r["logprobs"] for r in received] == [False, True, False, False]
    if stream:
        chunks = [
            json.loads(line[6:])
            for line in response.text.splitlines()
            if line.startswith("data: {")
        ]
        call = next(
            c["choices"][0]["delta"]["tool_calls"][0]
            for c in chunks
            if "tool_calls" in c["choices"][0]["delta"]
        )
        assert (
            call["id"] == "call_selected"
            and call["function"] == tool_message()["tool_calls"][0]["function"]
        )
        assert "[DONE]" in response.text
    else:
        data = response.json()
        assert (
            data["choices"][0]["message"]["tool_calls"] == tool_message()["tool_calls"]
        )
        assert data["usage"]["total_tokens"] == 32


def test_content_evidence_cannot_score_tool(test_client):
    message = {**tool_message(), "content": "I will move"}
    client = upstream([msg("thinking"), message], [])
    with (
        client,
        patch.object(strategy_manager, "_get_or_create_client", return_value=client),
    ):
        response = test_client.post("/v1/redact/chat/completions", json=body())
    assert response.status_code == 422
    assert "content logprobs" in response.text
    assert "call_selected" not in response.text


def test_expert_endpoint_uses_independent_credentials(test_client):
    small_requests, large_requests = [], []
    small = upstream([msg("small thought"), msg("left")], small_requests)
    large = upstream([msg("large thought"), msg("right")], large_requests)
    request = {
        **body(),
        "model_base_url": "http://small.test/v1",
        "tts_api_key": "small-only-key",
        "redact_large_base_url": "http://large.test/v1",
    }
    with (
        small,
        large,
        patch.object(
            strategy_manager, "_get_or_create_client", side_effect=[small, large]
        ) as clients,
    ):
        response = test_client.post("/v1/redact/chat/completions", json=request)
    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"] == "right"
    assert [call.args for call in clients.call_args_list] == [
        ("openai", "http://small.test/v1", "small-only-key"),
        ("openai", "http://large.test/v1", "unused"),
    ]
    assert len(small_requests) == len(large_requests) == 2


def test_endpoint_rejecting_tool_logprobs_reports_capability_error(test_client):
    def respond(request):
        payload = json.loads(request.content)
        if payload.get("logprobs"):
            return httpx.Response(
                400, json={"error": {"message": "logprobs not supported with tools"}}
            )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"index": 0, "message": msg("think"), "finish_reason": "stop"}
                ],
                "usage": {
                    "prompt_tokens": 5,
                    "completion_tokens": 1,
                    "total_tokens": 6,
                },
            },
        )

    client = OpenAI(
        api_key="local",
        http_client=httpx.Client(transport=httpx.MockTransport(respond)),
    )
    with (
        client,
        patch.object(strategy_manager, "_get_or_create_client", return_value=client),
    ):
        response = test_client.post("/v1/redact/chat/completions", json=body())
    assert response.status_code == 422
    assert "Endpoint rejected action logprobs" in response.json()["detail"]
