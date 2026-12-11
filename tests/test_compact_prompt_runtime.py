from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from freezegun.api import FrozenDateTimeFactory
from homeassistant.components import conversation
from homeassistant.const import CONF_MODEL
from homeassistant.core import HomeAssistant
from homeassistant.helpers import intent, llm

from custom_components.sayso.client import ChatCompletionResult, LlamaCppClient, ToolCall
from custom_components.sayso.compact_prompt import plain_tool_specs
from custom_components.sayso.const import (
    CONF_PROMPT_FORMAT,
    DEFAULT_MODEL_FILENAME,
    PROMPT_FORMAT_COMPACT,
    PROMPT_FORMAT_COMPACT_AREA,
    PROMPT_FORMAT_SAYSO,
)
from custom_components.sayso.diagnostics import (
    async_get_config_entry_diagnostics,
    clear_boundary_diagnostics,
)
from custom_components.sayso.inference import EmbeddedEngine
from tests.test_conversation import (
    _ORIGINAL_PROVIDE_LLM_DATA,
    _converse,
    _create_entry,
    _speech,
    assist_light,
    mock_llama_client,
)
from tests.test_inference import _completion

_COMPACT_SYSTEM = "\n".join(
    [
        "You are 'Al', a helpful AI Assistant that controls the devices in a house. "
        "Complete the following task as instructed with the information provided only.",
        "Devices:",
        "light.living_room 'Living Room' = unknown",
        "The current time and date is 12:00 PM on Thursday January 01, 2026",
        "User instruction:",
    ]
)


@pytest.fixture(autouse=True)
def _reset_boundary_diagnostics() -> None:
    clear_boundary_diagnostics()
    yield
    clear_boundary_diagnostics()


@pytest.fixture
def freeze_noon(freezer: FrozenDateTimeFactory) -> None:
    freezer.move_to(datetime(2026, 1, 1, 20, 0, tzinfo=timezone.utc))


async def _namespace_intent_tools(
    chat_log: conversation.ChatLog,
    llm_context: llm.LLMContext,
    user_llm_hass_api: str | list[str] | llm.API | None = None,
    user_llm_prompt: str | None = None,
    user_extra_system_prompt: str | None = None,
) -> None:
    await _ORIGINAL_PROVIDE_LLM_DATA(
        chat_log,
        llm_context,
        user_llm_hass_api,
        user_llm_prompt,
        user_extra_system_prompt,
    )
    if chat_log.llm_api is None:
        return
    chat_log.llm_api.tools = [
        llm.NamespacedTool("intent", tool)
        if tool.name in {"HassTurnOn", "HassTurnOff", "GetLiveContext"}
        else tool
        for tool in chat_log.llm_api.tools
    ]


async def _enable_compact(hass: HomeAssistant, entry: Any) -> None:
    hass.config_entries.async_update_entry(
        entry, options={**entry.options, CONF_PROMPT_FORMAT: PROMPT_FORMAT_COMPACT}
    )
    await hass.async_block_till_done()


async def test_compact_system_prompt_renders_exposed_home(
    hass: HomeAssistant,
    mock_llama_client: None,
    assist_light: None,
    freeze_noon: None,
) -> None:
    entry = await _create_entry(hass)
    await _enable_compact(hass, entry)

    with patch.object(
        LlamaCppClient,
        "chat_completion",
        new=AsyncMock(
            return_value=ChatCompletionResult(
                content="The living room light is off.",
                tool_calls=[],
            )
        ),
    ) as mock_chat:
        await _converse(hass, entry, "Is the living room light on?")

    messages = mock_chat.await_args.args[0]
    assert messages[0] == {"role": "system", "content": _COMPACT_SYSTEM}
    assert [message["role"] for message in messages] == ["system", "user"]
    assert messages[-1]["content"] == "Is the living room light on?"


async def test_compact_area_system_prompt_appends_area_block(
    hass: HomeAssistant,
    mock_llama_client: None,
    assist_light: None,
    freeze_noon: None,
) -> None:
    entry = await _create_entry(hass)
    hass.config_entries.async_update_entry(
        entry,
        options={**entry.options, CONF_PROMPT_FORMAT: PROMPT_FORMAT_COMPACT_AREA},
    )
    await hass.async_block_till_done()

    with patch.object(
        LlamaCppClient,
        "chat_completion",
        new=AsyncMock(
            return_value=ChatCompletionResult(
                content="The living room light is off.",
                tool_calls=[],
            )
        ),
    ) as mock_chat:
        await _converse(hass, entry, "Is the living room light on?")

    messages = mock_chat.await_args.args[0]
    head, marker, block = messages[0]["content"].partition("\nArea context:\n")
    assert marker == "\nArea context:\n"
    assert head == _COMPACT_SYSTEM
    assert block.startswith("satellite_area: ")
    assert messages[-1]["content"] == "Is the living room light on?"


async def test_v20_turn_is_compact_even_with_stored_sayso(
    hass: HomeAssistant,
    mock_llama_client: None,
    assist_light: None,
    freeze_noon: None,
) -> None:
    entry = await _create_entry(hass)
    hass.config_entries.async_update_entry(
        entry,
        options={
            **entry.options,
            CONF_MODEL: DEFAULT_MODEL_FILENAME,
            CONF_PROMPT_FORMAT: PROMPT_FORMAT_SAYSO,
        },
    )
    await hass.async_block_till_done()

    with patch.object(
        LlamaCppClient,
        "chat_completion",
        new=AsyncMock(
            return_value=ChatCompletionResult(
                content="The living room light is off.",
                tool_calls=[],
            )
        ),
    ) as mock_chat:
        await _converse(hass, entry, "Is the living room light on?")

    messages = mock_chat.await_args.args[0]
    assert messages[0] == {"role": "system", "content": _COMPACT_SYSTEM}


async def test_sayso_model_turn_ignores_stored_compact(
    hass: HomeAssistant,
    mock_llama_client: None,
    assist_light: None,
    freeze_noon: None,
) -> None:
    entry = await _create_entry(hass)
    hass.config_entries.async_update_entry(
        entry,
        options={
            **entry.options,
            CONF_MODEL: "SaySo-LFM-v7-F16.gguf",
            CONF_PROMPT_FORMAT: PROMPT_FORMAT_COMPACT,
        },
    )
    await hass.async_block_till_done()

    with patch.object(
        LlamaCppClient,
        "chat_completion",
        new=AsyncMock(
            return_value=ChatCompletionResult(
                content="The living room light is off.",
                tool_calls=[],
            )
        ),
    ) as mock_chat:
        await _converse(hass, entry, "Is the living room light on?")

    messages = mock_chat.await_args.args[0]
    assert messages[0]["content"] != _COMPACT_SYSTEM
    assert "SaySo" in messages[0]["content"]


async def test_compact_offers_plain_tools_without_inlining(
    hass: HomeAssistant,
    mock_llama_client: None,
    assist_light: None,
    freeze_noon: None,
) -> None:
    entry = await _create_entry(hass)
    await _enable_compact(hass, entry)

    with patch.object(
        conversation.ChatLog,
        "async_provide_llm_data",
        new=_namespace_intent_tools,
    ), patch.object(
        LlamaCppClient,
        "chat_completion",
        new=AsyncMock(
            return_value=ChatCompletionResult(
                content="The living room light is off.",
                tool_calls=[],
            )
        ),
    ) as mock_chat:
        await _converse(hass, entry, "Is the living room light on?")

    offered = mock_chat.await_args.kwargs["tools"]
    names = [tool["function"]["name"] for tool in offered]
    assert "HassTurnOn" in names
    assert "intent__HassTurnOn" not in names
    assert names == sorted(names)
    assert all(tool["function"]["strict"] is True for tool in offered)
    assert offered == plain_tool_specs(offered)

    messages = mock_chat.await_args.args[0]
    assert "List of tools" not in messages[0]["content"]
    assert "HassTurnOn" not in messages[0]["content"]


async def test_compact_plain_tool_call_maps_and_validates(
    hass: HomeAssistant,
    mock_llama_client: None,
    assist_light: None,
    freeze_noon: None,
) -> None:
    entry = await _create_entry(hass)
    await _enable_compact(hass, entry)

    with patch.object(
        conversation.ChatLog,
        "async_provide_llm_data",
        new=_namespace_intent_tools,
    ), patch.object(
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
    ) as mock_chat:
        result = await _converse(hass, entry, "Turn on the living room light")

    assert mock_chat.await_count == 1
    assert hass.states.get("light.living_room").state == "on"
    assert result.response.response_type == intent.IntentResponseType.ACTION_DONE
    assert _speech(result) == "Done."


async def test_compact_unknown_plain_name_fails_closed(
    hass: HomeAssistant,
    mock_llama_client: None,
    assist_light: None,
    freeze_noon: None,
) -> None:
    entry = await _create_entry(hass)
    await _enable_compact(hass, entry)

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
    ) as mock_chat, patch.object(
        intent,
        "async_handle",
        wraps=intent.async_handle,
    ) as mock_handle:
        result = await _converse(hass, entry, "Do something impossible")

    mock_chat.assert_awaited_once()
    mock_handle.assert_not_called()
    assert hass.states.get("light.living_room").state == "off"
    assert result.response.response_type == intent.IntentResponseType.ERROR
    assert _speech(result) == "Sorry, I didn't understand that."

    diagnostics = await async_get_config_entry_diagnostics(hass, entry)
    assert diagnostics["boundary"]["last"]["code"] == "unavailable_tool"


async def test_compact_follow_up_uses_plain_names(
    hass: HomeAssistant,
    mock_llama_client: None,
    assist_light: None,
    freeze_noon: None,
) -> None:
    entry = await _create_entry(hass)
    await _enable_compact(hass, entry)

    with patch.object(
        conversation.ChatLog,
        "async_provide_llm_data",
        new=_namespace_intent_tools,
    ), patch.object(
        LlamaCppClient,
        "chat_completion",
        new=AsyncMock(
            side_effect=[
                ChatCompletionResult(
                    content=None,
                    tool_calls=[
                        ToolCall(id="call_1", name="GetLiveContext", arguments={})
                    ],
                ),
                ChatCompletionResult(
                    content="The living room light is off.", tool_calls=[]
                ),
            ]
        ),
    ) as mock_chat:
        result = await _converse(hass, entry, "Is the living room light on?")

    assert mock_chat.await_count == 2
    follow_up = mock_chat.await_args_list[1].args[0]
    assistant = next(
        message
        for message in follow_up
        if message["role"] == "assistant" and message.get("tool_calls")
    )
    tool_result = next(message for message in follow_up if message["role"] == "tool")
    assert assistant["tool_calls"][0]["function"]["name"] == "GetLiveContext"
    assert tool_result["tool_call_id"] == "call_1"
    assert "intent__" not in json.dumps(follow_up)
    assert _speech(result) == "The living room light is off."


async def test_compact_embedded_forwards_tools_without_inlining(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = EmbeddedEngine(Path("/model.gguf"))
    llm = MagicMock()
    llm.create_chat_completion.return_value = _completion(
        {"content": "The living room light is off."}
    )
    monkeypatch.setattr(engine, "_load", MagicMock(return_value=llm))
    tools = [
        {
            "type": "function",
            "function": {
                "name": "HassTurnOn",
                "description": "Turn on a device",
                "parameters": {"type": "object", "properties": {}},
                "strict": True,
            },
        }
    ]
    await engine.async_start()
    try:
        result = await engine.async_chat_completion(
            [
                {"role": "system", "content": _COMPACT_SYSTEM},
                {"role": "user", "content": "Is the living room light on?"},
            ],
            tools=tools,
            prompt_format=PROMPT_FORMAT_COMPACT,
        )
    finally:
        await engine.async_shutdown()

    kwargs = llm.create_chat_completion.call_args.kwargs
    assert kwargs["tools"] == tools
    assert kwargs["messages"][0] == {"role": "system", "content": _COMPACT_SYSTEM}
    assert "List of tools" not in kwargs["messages"][0]["content"]
    assert result.content == "The living room light is off."
