from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch


import pytest
from homeassistant.core import HomeAssistant
from homeassistant.helpers import area_registry as ar
from homeassistant.helpers import intent

from custom_components.sayso.client import (
    ChatCompletionResult,
    LlamaCppClient,
    ToolCall,
)
from custom_components.sayso.const import (
    CONF_MAX_TOOL_ITERATIONS,
    ERROR_NAME_NOT_FOUND,
    ERROR_NOT_UNDERSTOOD,
    ERROR_TOOL_ITERATION_LIMIT,
)
from custom_components.sayso import conversation as conversation_module
from custom_components.sayso.conversation import SaySoConversationEntity
from custom_components.sayso.exceptions import SaySoTimeoutError
from custom_components.sayso.schema import clear_compile_cache
from tests.test_conversation import (
    _converse,
    _create_entry,
    _speech,
    assist_light,
    mock_llama_client,
)


@pytest.fixture(autouse=True)
def _reset_schema_compile_cache() -> None:
    clear_compile_cache()
    yield
    clear_compile_cache()


async def test_error_result_continues(
    hass: HomeAssistant,
    mock_llama_client: None,
) -> None:
    entry = await _create_entry(hass)

    with patch.object(
        LlamaCppClient,
        "chat_completion",
        new=AsyncMock(side_effect=SaySoTimeoutError("llama.cpp request timed out")),
    ):
        result = await _converse(hass, entry, "Turn on the light")

    assert result.response.response_type == intent.IntentResponseType.ERROR
    assert _speech(result) == "That request took too long."
    assert result.continue_conversation is True


async def test_boundary_failure_continues(
    hass: HomeAssistant,
    mock_llama_client: None,
) -> None:
    entry = await _create_entry(hass)

    with patch.object(
        LlamaCppClient,
        "chat_completion",
        new=AsyncMock(
            return_value=ChatCompletionResult(
                content=None,
                tool_calls=[
                    ToolCall(
                        id="call_1",
                        name="NotARealTool",
                        arguments={},
                    )
                ],
            )
        ),
    ):
        result = await _converse(hass, entry, "Do something impossible")

    assert result.response.response_type == intent.IntentResponseType.ERROR
    assert _speech(result) == ERROR_NOT_UNDERSTOOD
    assert result.continue_conversation is True


async def test_execution_failure_continues(
    hass: HomeAssistant,
    mock_llama_client: None,
    assist_light: None,
) -> None:
    entry = await _create_entry(hass)

    with patch.object(
        LlamaCppClient,
        "chat_completion",
        new=AsyncMock(
            return_value=ChatCompletionResult(
                content=None,
                tool_calls=[
                    ToolCall(
                        id="call_1",
                        name="HassTurnOn",
                        arguments={"name": "Nonexistent Room"},
                    )
                ],
            )
        ),
    ) as mock_chat:
        ar.async_get(hass).async_create("Nonexistent Room")
        result = await _converse(hass, entry, "Turn on the nonexistent room light")

    mock_chat.assert_awaited_once()
    assert result.response.response_type == intent.IntentResponseType.ERROR
    assert _speech(result) == ERROR_NAME_NOT_FOUND.format(name="Nonexistent Room")
    assert result.continue_conversation is True


async def test_iteration_limit_continues(
    hass: HomeAssistant,
    mock_llama_client: None,
    assist_light: None,
) -> None:
    entry = await _create_entry(hass)
    hass.config_entries.async_update_entry(
        entry,
        options={**dict(entry.options), CONF_MAX_TOOL_ITERATIONS: 1},
    )
    await hass.config_entries.async_reload(entry.entry_id)
    await hass.async_block_till_done()
    entry = hass.config_entries.async_get_entry(entry.entry_id)

    with patch.object(
        LlamaCppClient,
        "chat_completion",
        new=AsyncMock(
            side_effect=[
                ChatCompletionResult(
                    content=None,
                    tool_calls=[
                        ToolCall(
                            id="call_1",
                            name="HassTurnOn",
                            arguments={"name": "Living Room"},
                        ),
                        ToolCall(
                            id="call_2",
                            name="HassTurnOff",
                            arguments={"name": "Living Room"},
                        ),
                        ToolCall(
                            id="call_info",
                            name="GetLiveContext",
                            arguments={},
                        ),
                    ],
                ),
                ChatCompletionResult(
                    content=None,
                    tool_calls=[
                        ToolCall(
                            id="call_3",
                            name="HassTurnOn",
                            arguments={"name": "Living Room"},
                        )
                    ],
                ),
            ]
        ),
    ):
        result = await _converse(hass, entry, "Turn on the living room light")

    assert result.response.response_type == intent.IntentResponseType.ERROR
    assert _speech(result) == ERROR_TOOL_ITERATION_LIMIT
    assert result.continue_conversation is True


@pytest.mark.parametrize(
    ("reply",),
    [
        pytest.param(("Sorry, I didn't catch that.",), id="catch"),
        pytest.param(("Sorry, I didn't understand that.",), id="understand"),
        pytest.param(("  sorry, I DIDN'T CATCH   that.  ",), id="case_and_space"),
    ],
)
async def test_did_not_get_that_reply_continues(
    hass: HomeAssistant,
    mock_llama_client: None,
    reply: tuple[str],
) -> None:
    entry = await _create_entry(hass)

    with patch.object(
        LlamaCppClient,
        "chat_completion",
        new=AsyncMock(
            return_value=ChatCompletionResult(content=reply[0], tool_calls=[])
        ),
    ):
        result = await _converse(hass, entry, "Turn on the light")

    assert result.response.response_type == intent.IntentResponseType.ACTION_DONE
    assert result.continue_conversation is True


async def test_second_consecutive_failure_does_not_continue(
    hass: HomeAssistant,
    mock_llama_client: None,
) -> None:
    entry = await _create_entry(hass)

    with patch.object(
        LlamaCppClient,
        "chat_completion",
        new=AsyncMock(side_effect=SaySoTimeoutError("llama.cpp request timed out")),
    ):
        first = await _converse(
            hass, entry, "Turn on the light", conversation_id="retry-conv"
        )
        second = await _converse(
            hass, entry, "Turn on the light", conversation_id="retry-conv"
        )

    assert first.continue_conversation is True
    assert second.continue_conversation is False


async def test_success_after_failure_does_not_continue(
    hass: HomeAssistant,
    mock_llama_client: None,
    assist_light: None,
) -> None:
    entry = await _create_entry(hass)

    with patch.object(
        LlamaCppClient,
        "chat_completion",
        new=AsyncMock(
            side_effect=[
                SaySoTimeoutError("llama.cpp request timed out"),
                ChatCompletionResult(content="Done.", tool_calls=[]),
            ]
        ),
    ):
        first = await _converse(
            hass, entry, "Turn on the light", conversation_id="retry-conv"
        )
        second = await _converse(
            hass, entry, "Turn on the light", conversation_id="retry-conv"
        )

    assert first.continue_conversation is True
    assert second.continue_conversation is False
    assert second.response.response_type == intent.IntentResponseType.ACTION_DONE


async def test_successful_action_does_not_continue(
    hass: HomeAssistant,
    mock_llama_client: None,
    assist_light: None,
) -> None:
    entry = await _create_entry(hass)

    with patch.object(
        LlamaCppClient,
        "chat_completion",
        new=AsyncMock(
            return_value=ChatCompletionResult(
                content=None,
                tool_calls=[
                    ToolCall(
                        id="call_1",
                        name="HassTurnOn",
                        arguments={"name": "Living Room"},
                    )
                ],
            )
        ),
    ):
        result = await _converse(hass, entry, "Turn on the living room light")

    assert hass.states.get("light.living_room").state == "on"
    assert result.response.response_type == intent.IntentResponseType.ACTION_DONE
    assert result.continue_conversation is False


async def test_information_reply_does_not_continue(
    hass: HomeAssistant,
    mock_llama_client: None,
) -> None:
    entry = await _create_entry(hass)

    with patch.object(
        LlamaCppClient,
        "chat_completion",
        new=AsyncMock(
            return_value=ChatCompletionResult(
                content="The living room light is off.",
                tool_calls=[],
            )
        ),
    ):
        result = await _converse(hass, entry, "Is the living room light on?")

    assert result.response.response_type == intent.IntentResponseType.ACTION_DONE
    assert result.continue_conversation is False


async def test_clarifying_question_continues(
    hass: HomeAssistant,
    mock_llama_client: None,
    assist_light: None,
) -> None:
    entry = await _create_entry(hass)

    with patch.object(
        LlamaCppClient,
        "chat_completion",
        new=AsyncMock(
            return_value=ChatCompletionResult(
                content=None,
                tool_calls=[
                    ToolCall(
                        id="call_1",
                        name="HassTurnOn",
                        arguments={"name": "Nonexistent Room"},
                    )
                ],
            )
        ),
    ):
        result = await _converse(hass, entry, "Turn on the light")

    assert hass.states.get("light.living_room").state == "off"
    assert result.response.response_type == intent.IntentResponseType.ACTION_DONE
    assert result.continue_conversation is True


async def test_did_not_get_that_after_successful_turn_continues(
    hass: HomeAssistant,
    mock_llama_client: None,
    assist_light: None,
) -> None:
    entry = await _create_entry(hass)

    with patch.object(
        LlamaCppClient,
        "chat_completion",
        new=AsyncMock(
            side_effect=[
                ChatCompletionResult(
                    content=None,
                    tool_calls=[
                        ToolCall(
                            id="call_1",
                            name="HassTurnOn",
                            arguments={"name": "Living Room"},
                        )
                    ],
                ),
                ChatCompletionResult(
                    content="Sorry, I didn't catch that.", tool_calls=[]
                ),
            ]
        ),
    ):
        first = await _converse(
            hass, entry, "Turn on the living room light", conversation_id="retry-conv"
        )
        second = await _converse(
            hass, entry, "Turn on the light", conversation_id="retry-conv"
        )

    assert hass.states.get("light.living_room").state == "on"
    assert first.continue_conversation is False
    assert _speech(second) == "Sorry, I didn't catch that."
    assert second.continue_conversation is True


async def test_failure_beyond_retry_window_continues(
    hass: HomeAssistant,
    mock_llama_client: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entry = await _create_entry(hass)
    clock = {"now": 1_000.0}
    monkeypatch.setattr(
        conversation_module,
        "time",
        SimpleNamespace(monotonic=lambda: clock["now"]),
    )

    with patch.object(
        LlamaCppClient,
        "chat_completion",
        new=AsyncMock(side_effect=SaySoTimeoutError("llama.cpp request timed out")),
    ):
        first = await _converse(
            hass, entry, "Turn on the light", conversation_id="retry-conv"
        )
        clock["now"] += 31.0
        second = await _converse(
            hass, entry, "Turn on the light", conversation_id="retry-conv"
        )

    assert first.continue_conversation is True
    assert second.continue_conversation is True


async def test_failure_after_unanswered_retry_listen_continues(
    hass: HomeAssistant,
    mock_llama_client: None,
    assist_light: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entry = await _create_entry(hass)
    clock = {"now": 1_000.0}
    monkeypatch.setattr(
        conversation_module,
        "time",
        SimpleNamespace(monotonic=lambda: clock["now"]),
    )

    with patch.object(
        LlamaCppClient,
        "chat_completion",
        new=AsyncMock(side_effect=SaySoTimeoutError("llama.cpp request timed out")),
    ):
        first = await _converse(
            hass, entry, "Turn on the light", conversation_id="retry-conv"
        )
        clock["now"] += 18.0
        second = await _converse(
            hass, entry, "Turn on the light", conversation_id="retry-conv"
        )

    assert first.continue_conversation is True
    assert second.continue_conversation is True


async def test_failure_within_retry_window_does_not_continue(
    hass: HomeAssistant,
    mock_llama_client: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entry = await _create_entry(hass)
    clock = {"now": 1_000.0}
    monkeypatch.setattr(
        conversation_module,
        "time",
        SimpleNamespace(monotonic=lambda: clock["now"]),
    )

    with patch.object(
        LlamaCppClient,
        "chat_completion",
        new=AsyncMock(side_effect=SaySoTimeoutError("llama.cpp request timed out")),
    ):
        first = await _converse(
            hass, entry, "Turn on the light", conversation_id="retry-conv"
        )
        clock["now"] += 15.0
        second = await _converse(
            hass, entry, "Turn on the light", conversation_id="retry-conv"
        )

    assert first.continue_conversation is True
    assert second.continue_conversation is False


async def test_expired_retry_window_entries_are_pruned_on_insert(
    hass: HomeAssistant,
    mock_llama_client: None,
    assist_light: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[SaySoConversationEntity] = []
    original_init = SaySoConversationEntity.__init__

    def tracking_init(self: SaySoConversationEntity, entry: Any) -> None:
        original_init(self, entry)
        created.append(self)

    monkeypatch.setattr(SaySoConversationEntity, "__init__", tracking_init)
    entry = await _create_entry(hass)
    agent = created[-1]
    clock = {"now": 1_000.0}
    monkeypatch.setattr(
        conversation_module,
        "time",
        SimpleNamespace(monotonic=lambda: clock["now"]),
    )
    agent._retry_windows["stale-conv"] = 1_001.0

    with patch.object(
        LlamaCppClient,
        "chat_completion",
        new=AsyncMock(side_effect=SaySoTimeoutError("llama.cpp request timed out")),
    ):
        clock["now"] += 18.0
        await _converse(
            hass, entry, "Turn on the light", conversation_id="fresh-conv"
        )

    assert "stale-conv" not in agent._retry_windows
    assert agent._retry_windows["fresh-conv"] == 1_035.0