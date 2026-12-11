from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from homeassistant.core import HomeAssistant
from homeassistant.helpers import intent

from custom_components.sayso.client import ChatCompletionResult, LlamaCppClient
from custom_components.sayso.const import ABSENT_DEVICE_DENIAL
from custom_components.sayso.trace_store import TraceRecorder, TraceStore
from custom_components.sayso.tracing import TraceContext
from tests.test_conversation import (
    _converse,
    _create_entry,
    _speech,
    mock_llama_client,
)


class _CapturingStore(TraceStore):
    def __init__(self, hass: HomeAssistant) -> None:
        super().__init__(hass)
        self.captured: list[dict[str, Any]] = []

    def async_record(self, trace: TraceContext) -> None:
        super().async_record(trace)
        self.captured.append(
            {"summary": trace.summary(), "events": trace.stage_records()}
        )


def _text_completion(content: str) -> ChatCompletionResult:
    return ChatCompletionResult(content=content, tool_calls=[])


async def test_absent_device_denial_is_spoken_as_no_valid_targets_error(
    hass: HomeAssistant, mock_llama_client: None
) -> None:
    entry = await _create_entry(hass)
    with patch.object(
        LlamaCppClient,
        "chat_completion",
        new=AsyncMock(return_value=_text_completion(ABSENT_DEVICE_DENIAL)),
    ) as mock_chat:
        result = await _converse(hass, entry, "turn on the attic fan")
    mock_chat.assert_awaited_once()
    assert _speech(result) == ABSENT_DEVICE_DENIAL
    assert result.response.response_type == intent.IntentResponseType.ERROR
    assert result.response.error_code == intent.IntentResponseErrorCode.NO_VALID_TARGETS


async def test_absent_device_denial_is_traced_at_response_stage(
    hass: HomeAssistant, mock_llama_client: None
) -> None:
    entry = await _create_entry(hass)
    store = _CapturingStore(hass)
    entry.runtime_data.tracer = TraceRecorder(hass, store)
    with patch.object(
        LlamaCppClient,
        "chat_completion",
        new=AsyncMock(return_value=_text_completion(ABSENT_DEVICE_DENIAL)),
    ):
        result = await _converse(hass, entry, "turn on the attic fan")
    assert _speech(result) == ABSENT_DEVICE_DENIAL
    record = store.captured[-1]
    summary = record["summary"]
    assert summary["success"] is False
    assert summary["error_stage"] == "response"
    assert summary["error_type"] == "no_valid_targets"
    stages = [event["stage"] for event in record["events"]]
    assert not [stage for stage in stages if stage.startswith("ha_action")]


async def test_status_answer_keeps_success_trace_and_action_done(
    hass: HomeAssistant, mock_llama_client: None
) -> None:
    entry = await _create_entry(hass)
    store = _CapturingStore(hass)
    entry.runtime_data.tracer = TraceRecorder(hass, store)
    answer = "There are no lights on in the kitchen."
    with patch.object(
        LlamaCppClient,
        "chat_completion",
        new=AsyncMock(return_value=_text_completion(answer)),
    ):
        result = await _converse(hass, entry, "are any kitchen lights on")
    assert _speech(result) == answer
    assert result.response.response_type == intent.IntentResponseType.ACTION_DONE
    summary = store.captured[-1]["summary"]
    assert summary["success"] is True
    assert summary["error_type"] is None


@pytest.mark.parametrize(
    "reply",
    [
        f"{ABSENT_DEVICE_DENIAL} Try again later.",
        "I can't find that device.",
    ],
)
async def test_near_miss_denial_text_is_not_treated_as_denial(
    hass: HomeAssistant, mock_llama_client: None, reply: str
) -> None:
    entry = await _create_entry(hass)
    with patch.object(
        LlamaCppClient,
        "chat_completion",
        new=AsyncMock(return_value=_text_completion(reply)),
    ):
        result = await _converse(hass, entry, "turn on the attic fan")
    assert _speech(result) == reply
    assert result.response.response_type == intent.IntentResponseType.ACTION_DONE
