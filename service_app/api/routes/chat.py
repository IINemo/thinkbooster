"""
OpenAI-compatible /v1/chat/completions endpoint.

Supports three URL patterns (all hit the same handler):
  POST /v1/chat/completions                          — strategy & scorer from body
  POST /v1/{strategy}/chat/completions               — strategy from URL
  POST /v1/{strategy}/{scorer}/chat/completions      — strategy & scorer from URL
"""

import asyncio
import json
import logging
import queue
import threading
import time
import uuid
from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from service_app.api.models.openai_compat import (
    ChatCompletionChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    ErrorResponse,
    Usage,
)
from service_app.core.debugger_events import (
    StrategyProgressHandler,
    convert_strategy_result_to_debugger_run,
)
from service_app.core.strategy_manager import strategy_manager
from service_app.core.visual_debugger_demo import (
    SUPPORTED_SCORERS,
    SUPPORTED_STRATEGIES,
)
from thinkbooster.models.tool_calls import assistant_message_text
from thinkbooster.redact.generation import ActionEvidenceError
from thinkbooster.strategies.strategy_base import StrategyCancelled

log = logging.getLogger(__name__)

router = APIRouter()

# Active streaming requests: request_id → cancel Event
_active_requests: Dict[str, threading.Event] = {}

_VALID_STRATEGIES = {
    "redact",
    "self_consistency",
    "offline_bon",
    "online_bon",
    "beam_search",
}
_VALID_SCORERS = {"entropy", "perplexity", "sequence_prob", "prm"}


def estimate_tokens(text: str) -> int:
    """Rough token estimation (4 chars ≈ 1 token)."""
    return len(text) // 4


_completion_responses = {
    400: {"model": ErrorResponse},
    500: {"model": ErrorResponse},
}


def _find_strategy_meta(strategy_id: str) -> Dict[str, Any]:
    for s in SUPPORTED_STRATEGIES:
        if s["id"] == strategy_id:
            return s
    return {"id": strategy_id, "name": strategy_id, "family": "unknown"}


def _find_scorer_meta(scorer_id: str) -> Optional[Dict[str, Any]]:
    for s in SUPPORTED_SCORERS:
        if s["id"] == scorer_id:
            return s
    return None


# ------------------------------------------------------------------
# Map library strategy_type to the id used in SUPPORTED_STRATEGIES
# ------------------------------------------------------------------
_STRATEGY_TYPE_TO_ID = {
    "self_consistency": "self_consistency",
    "offline_bon": "offline_best_of_n",
    "online_bon": "online_best_of_n",
    "beam_search": "beam_search",
}


@router.post(
    "/v1/{url_strategy}/{url_scorer}/chat/completions",
    response_model=ChatCompletionResponse,
    responses=_completion_responses,
    include_in_schema=False,
)
@router.post(
    "/v1/{url_strategy}/chat/completions",
    response_model=ChatCompletionResponse,
    responses=_completion_responses,
    include_in_schema=False,
)
@router.post(
    "/v1/chat/completions",
    response_model=ChatCompletionResponse,
    responses=_completion_responses,
)
async def create_chat_completion(
    request: ChatCompletionRequest,
    url_strategy: Optional[str] = None,
    url_scorer: Optional[str] = None,
):
    """
    Create a chat completion using TTS strategy.

    Strategy and scorer can be specified via URL path or request body.
    URL path takes priority over body parameters.

    Strategy and scorer can be specified in **three ways** (highest priority first):

    1. **URL path** — `base_url="http://host:8001/v1/beam_search/prm"`
    2. **Request body** — `extra_body={"tts_strategy": "beam_search", "tts_scorer": "prm"}`
    3. **Defaults** — strategy=self_consistency, scorer=entropy

    URL path segments override body parameters when both are present.
    """
    try:
        # URL path segments override body params
        if url_strategy:
            if url_strategy not in _VALID_STRATEGIES:
                raise HTTPException(
                    status_code=400,
                    detail={
                        "error": {
                            "message": f"Unknown strategy in URL: '{url_strategy}'. "
                            f"Valid: {', '.join(sorted(_VALID_STRATEGIES))}",
                            "type": "invalid_request_error",
                            "param": "strategy",
                        }
                    },
                )
            request.tts_strategy = url_strategy

        if url_scorer:
            if url_scorer not in _VALID_SCORERS:
                raise HTTPException(
                    status_code=400,
                    detail={
                        "error": {
                            "message": f"Unknown scorer in URL: '{url_scorer}'. "
                            f"Valid: {', '.join(sorted(_VALID_SCORERS))}",
                            "type": "invalid_request_error",
                            "param": "scorer",
                        }
                    },
                )
            request.tts_scorer = url_scorer

        log.info(f"Received chat completion request for model: {request.model}")
        log.info(
            f"TTS strategy: {request.tts_strategy} (from_url={url_strategy is not None})"
        )

        if (
            request.uses_tool_protocol
            and _resolve_provider(request) == "vllm"
            and not request.model_base_url
        ):
            raise HTTPException(
                status_code=400,
                detail="Tool calls require an OpenAI-compatible API backend. "
                "Set provider (openai or openrouter), or set model_base_url to use "
                "a vLLM server with tool parsing enabled.",
            )

        if request.tts_strategy == "redact":
            if not request.redact_large_model or request.redact_threshold is None:
                raise HTTPException(
                    400,
                    detail="ReDAct requires redact_large_model and redact_threshold",
                )
            if (
                request.tts_scorer
                and "tts_scorer" in request.model_fields_set
                and request.tts_scorer not in {"perplexity", "sequence_prob"}
            ):
                raise HTTPException(
                    400, detail="API ReDAct supports perplexity or sequence_prob"
                )
            if not request.model_base_url and _resolve_provider(request) == "vllm":
                raise HTTPException(
                    400, detail="Specify model_base_url for a vLLM ReDAct endpoint"
                )

        # SSE streaming path
        if request.stream:
            return _handle_streaming(request)

        # Non-streaming path
        return _handle_sync(request)

    except ActionEvidenceError as exc:
        raise HTTPException(422, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as e:
        log.error(f"Error in chat completion: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail={
                "error": {
                    "message": str(e),
                    "type": "internal_error",
                    "code": "internal_server_error",
                }
            },
        )


# ------------------------------------------------------------------
# Cancel endpoint
# ------------------------------------------------------------------


@router.post("/v1/chat/cancel/{request_id}")
async def cancel_chat_completion(request_id: str):
    """Cancel an in-progress streaming chat completion."""
    event = _active_requests.get(request_id)
    if event is None:
        raise HTTPException(
            status_code=404, detail="Request not found or already finished"
        )
    event.set()
    log.info(f"Cancel requested for {request_id}")
    return {"status": "cancelled", "request_id": request_id}


# ------------------------------------------------------------------
# Synchronous (non-streaming) path
# ------------------------------------------------------------------


def _handle_sync(request: ChatCompletionRequest) -> ChatCompletionResponse:
    messages = [msg.to_api_message() for msg in request.messages]

    strategy_type = request.tts_strategy or "self_consistency"
    is_vllm_strategy = strategy_type in ("offline_bon", "online_bon", "beam_search")

    strategy_config = _build_strategy_config(request)

    log.info(f"Creating strategy: {strategy_type}")
    strategy = strategy_manager.create_strategy(
        strategy_type=strategy_type,
        model_name=request.model,
        strategy_config=strategy_config,
    )

    log.info("Generating trajectory...")
    start_time = time.time()

    if is_vllm_strategy:
        results = strategy.generate_trajectories_batch([messages])
        result = results[0]
    else:
        result = strategy.generate_trajectory(
            input_chat=messages,
            sample_idx=0,
        )

    elapsed_time = time.time() - start_time
    log.info(f"Trajectory generated in {elapsed_time:.2f}s")

    return _build_response(
        request, result, elapsed_time, strategy_type, is_vllm_strategy
    )


# ------------------------------------------------------------------
# SSE streaming path
# ------------------------------------------------------------------


def _handle_streaming(request: ChatCompletionRequest) -> StreamingResponse:
    """Run strategy in a thread, stream progress events via SSE."""
    request_id = uuid.uuid4().hex[:16]
    cancel_event = threading.Event()
    _active_requests[request_id] = cancel_event

    result_q: queue.Queue = queue.Queue()
    progress_state: Dict[str, Any] = {"message": None}

    def _progress_callback(message: str) -> None:
        progress_state["message"] = message

    messages = [msg.to_api_message() for msg in request.messages]
    strategy_type = request.tts_strategy or "self_consistency"
    is_vllm_strategy = strategy_type in ("offline_bon", "online_bon", "beam_search")
    strategy_config = _build_strategy_config(request)

    def _run() -> None:
        # Attach progress handler to strategy + PRM loggers
        loggers_to_monitor = [
            logging.getLogger("thinkbooster.strategies"),
            logging.getLogger("service_app.core.prm_scorer_factory"),
        ]
        handler = StrategyProgressHandler(_progress_callback)
        prev_levels = {}
        for lgr in loggers_to_monitor:
            prev_levels[lgr.name] = lgr.level
            lgr.setLevel(logging.DEBUG)
            lgr.addHandler(handler)
        try:
            strategy = strategy_manager.create_strategy(
                strategy_type=strategy_type,
                model_name=request.model,
                strategy_config=strategy_config,
                cancel_event=cancel_event,
            )

            start_time = time.time()
            if is_vllm_strategy:
                results = strategy.generate_trajectories_batch([messages])
                result = results[0]
            else:
                result = strategy.generate_trajectory(
                    input_chat=messages,
                    sample_idx=0,
                )

            elapsed_time = time.time() - start_time
            response = _build_response(
                request,
                result,
                elapsed_time,
                strategy_type,
                is_vllm_strategy,
            )
            result_q.put(
                {
                    "type": "complete",
                    "data": response.model_dump(mode="json"),
                }
            )
        except StrategyCancelled:
            log.info(f"Strategy cancelled for request {request_id}")
            result_q.put({"type": "cancelled"})
        except Exception as exc:
            log.error(f"Strategy streaming error: {exc}", exc_info=True)
            result_q.put({"type": "error", "message": str(exc)})
        finally:
            _active_requests.pop(request_id, None)
            for lgr in loggers_to_monitor:
                lgr.removeHandler(handler)
                lgr.setLevel(prev_levels[lgr.name])

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()

    async def _event_stream():
        try:
            if request.uses_tool_protocol:
                # Keep the connection alive without exposing unselected candidates.
                yield ": selecting assistant turn\n\n"
            else:
                yield f"data: {json.dumps({'type': 'started', 'request_id': request_id})}\n\n"

            last_sent: Optional[str] = None
            deadline = asyncio.get_event_loop().time() + 600
            while asyncio.get_event_loop().time() < deadline:
                try:
                    event = result_q.get_nowait()
                    if request.uses_tool_protocol:
                        if event["type"] == "complete":
                            for chunk in _completion_chunks(event["data"]):
                                yield f"data: {json.dumps(chunk)}\n\n"
                            yield "data: [DONE]\n\n"
                        else:
                            error = {
                                "error": {
                                    "message": event.get(
                                        "message", "Request cancelled"
                                    ),
                                    "type": "server_error",
                                }
                            }
                            yield f"data: {json.dumps(error)}\n\n"
                    else:
                        yield f"data: {json.dumps(event)}\n\n"
                    return
                except queue.Empty:
                    pass
                current = progress_state["message"]
                if current and current != last_sent:
                    last_sent = current
                    if request.uses_tool_protocol:
                        yield ": selecting assistant turn\n\n"
                    else:
                        yield f"data: {json.dumps({'type': 'progress', 'message': current})}\n\n"
                await asyncio.sleep(0.25)
            error = {
                "message": "Strategy execution timed out (10 min)",
                "type": "server_error",
            }
            event = (
                {"error": error}
                if request.uses_tool_protocol
                else {"type": "error", "message": error["message"]}
            )
            yield f"data: {json.dumps(event)}\n\n"
        finally:
            cancel_event.set()

    return StreamingResponse(
        _event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------


def _completion_chunks(response: Dict[str, Any]):
    """Replay only the selected assistant turn as OpenAI Chat Completion chunks."""
    base = {key: response[key] for key in ("id", "created", "model")}
    base["object"] = "chat.completion.chunk"
    choice = response["choices"][0]
    message = choice["message"]
    delta = {"role": "assistant", "content": message.get("content")}
    if message.get("tool_calls"):
        delta["tool_calls"] = [
            {"index": index, **call} for index, call in enumerate(message["tool_calls"])
        ]
    yield {**base, "choices": [{"index": 0, "delta": delta, "finish_reason": None}]}
    yield {
        **base,
        "choices": [
            {"index": 0, "delta": {}, "finish_reason": choice["finish_reason"]}
        ],
    }


def _resolve_provider(request: ChatCompletionRequest) -> str:
    strategy_type = request.tts_strategy or "self_consistency"
    is_vllm_strategy = strategy_type in ("offline_bon", "online_bon", "beam_search")

    # When an API key is provided the request goes through the API backend,
    # not local vLLM, so default to openrouter (not vllm). Tool fields alone
    # do not switch backends: that would silently send a request meant for the
    # local model to OpenRouter under the same model name.
    if request.provider:
        return request.provider
    if request.tts_api_key or request.model_base_url:
        return "openrouter"
    if is_vllm_strategy:
        return "vllm"
    return "openrouter"


def _build_strategy_config(request: ChatCompletionRequest) -> Dict[str, Any]:
    return {
        "provider": _resolve_provider(request),
        "tool_mode": request.uses_tool_protocol,
        "chat_completion_kwargs": request.model_dump(
            include={"tools", "tool_choice", "parallel_tool_calls"}, exclude_none=True
        ),
        "model_base_url": request.model_base_url,
        "tts_api_key": request.tts_api_key,
        "temperature": request.temperature,
        "max_tokens": request.max_tokens or 4096,
        "num_paths": request.num_paths or 5,
        "budget": request.num_paths or 5,
        # New fields from HEAD
        "quantization": request.quantization,
        "kv_cache_dtype": request.kv_cache_dtype,
        "reasoning_effort": request.reasoning_effort,
        "seed": request.seed,
        # vLLM TTS params
        "scorer_type": (
            "perplexity"
            if request.tts_strategy == "redact"
            and (
                "tts_scorer" not in request.model_fields_set
                or request.tts_scorer is None
            )
            else request.tts_scorer or "entropy"
        ),
        "redact_large_model": request.redact_large_model,
        "redact_large_base_url": request.redact_large_base_url,
        "redact_large_api_key": (
            request.redact_large_api_key.get_secret_value()
            if request.redact_large_api_key
            else None
        ),
        "redact_threshold": request.redact_threshold,
        "redact_reasoning_tokens": request.redact_reasoning_tokens,
        "num_trajectories": request.tts_num_trajectories,
        "candidates_per_step": request.tts_candidates_per_step,
        "beam_size": request.tts_beam_size,
        "max_steps": request.tts_max_steps,
        "score_aggregation": request.tts_score_aggregation,
        "window_size": request.tts_window_size,
    }


def _build_response(
    request: ChatCompletionRequest,
    result: Dict[str, Any],
    elapsed_time: float,
    strategy_type: str,
    is_vllm_strategy: bool,
) -> ChatCompletionResponse:
    trajectory = result.get("trajectory", "")
    assistant_message = result.get("assistant_message")
    if not trajectory and not (
        assistant_message and assistant_message.get("tool_calls")
    ):
        raise ValueError("Strategy returned empty trajectory")

    metadata = result.get("metadata", {})
    metadata["elapsed_time"] = round(elapsed_time, 2)
    metadata["selected_answer"] = result.get("extracted_answer", "")
    if is_vllm_strategy:
        metadata["strategy"] = strategy_type
        metadata["completed"] = result.get("completed", False)
        metadata["completion_reason"] = result.get("completion_reason")

        if "validity_scores" in result:
            metadata["validity_scores"] = result["validity_scores"]
        if "aggregated_score" in result:
            metadata["aggregated_score"] = result["aggregated_score"]

        steps = result.get("steps", [])
        metadata["reasoning_steps"] = len(steps)
        metadata["steps"] = [
            {
                "text": getattr(s, "text", s) if not isinstance(s, str) else s,
                "score": (
                    result["validity_scores"][i]
                    if i < len(result.get("validity_scores", []))
                    else None
                ),
            }
            for i, s in enumerate(steps)
        ]

        token_stats = result.get("token_stats", {})
        if token_stats:
            metadata["token_stats"] = {
                "input_tokens": token_stats.get("input_tokens", 0),
                "output_tokens": token_stats.get("output_tokens", 0),
                "tflops": token_stats.get("tflops"),
            }

        if "all_trajectories" in result:
            metadata["all_trajectories"] = [
                {"text": t, "score": s}
                for t, s in zip(
                    result["all_trajectories"],
                    result.get("all_scores", []),
                )
            ]

    # Verbose / debugger mode: include events + run structure
    if request.tts_verbose:
        strategy_meta_id = _STRATEGY_TYPE_TO_ID.get(strategy_type, strategy_type)
        strategy_meta = _find_strategy_meta(strategy_meta_id)
        scorer_meta = (
            _find_scorer_meta(request.tts_scorer) if request.tts_scorer else None
        )

        messages = [msg.to_api_message() for msg in request.messages]
        prompt_text = " ".join(assistant_message_text(msg) for msg in messages)

        run = convert_strategy_result_to_debugger_run(
            strategy=strategy_meta,
            scorer=scorer_meta,
            strategy_result=result,
            budget=request.num_paths or 8,
            latency_ms=int(elapsed_time * 1000),
            model_config={
                "provider": request.provider or "openrouter",
                "model_id": request.model,
            },
            generation_config={
                "temperature": request.temperature,
                "max_new_tokens": request.max_tokens or 4096,
            },
            strategy_config={},
            scorer_config={},
            has_gold_answer=False,
            gold_answer="",
        )
        metadata["debugger_run"] = run

    # Estimate token usage
    messages = [msg.to_api_message() for msg in request.messages]
    prompt_text = " ".join(assistant_message_text(msg) for msg in messages)
    prompt_tokens = estimate_tokens(prompt_text)
    completion_tokens = metadata.get("total_tokens", estimate_tokens(trajectory))

    if strategy_type == "redact":
        if not result["completed"]:
            raise ValueError("ReDAct selected an incomplete or invalid action")
        prompt_tokens = result["token_stats"]["input_tokens"]
        completion_tokens = result["token_stats"]["output_tokens"]

    response = ChatCompletionResponse(
        id=f"chatcmpl-{uuid.uuid4().hex[:12]}",
        object="chat.completion",
        created=int(time.time()),
        model=request.model,
        choices=[
            ChatCompletionChoice(
                index=0,
                message=(
                    ChatMessage.model_validate(assistant_message)
                    if assistant_message is not None
                    else ChatMessage(role="assistant", content=trajectory)
                ),
                finish_reason=result.get("finish_reason", "stop"),
                tts_metadata=metadata,
            )
        ],
        usage=Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ),
    )

    log.info("Chat completion successful")
    return response
