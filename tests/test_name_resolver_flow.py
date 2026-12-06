from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
import voluptuous as vol
from homeassistant.components import conversation
from homeassistant.components.homeassistant.exposed_entities import async_expose_entity
from homeassistant.core import Context, HomeAssistant
from homeassistant.helpers import area_registry as ar
from homeassistant.helpers import device_registry as dr
from homeassistant.helpers import entity_registry as er
from homeassistant.helpers import intent, llm
from homeassistant.setup import async_setup_component
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.sayso.client import ChatCompletionResult, ToolCall
from custom_components.sayso.const import DOMAIN
from custom_components.sayso.conversation import SaySoConversationEntity, _Turn
from custom_components.sayso.schema import CompiledToolSchema, compile_tools, schema_fingerprint
from custom_components.sayso.tracing import TraceContext


class _HassTurnOn(llm.IntentTool):

    def __init__(self) -> None:
        self.name = "HassTurnOn"
        self.description = "Turn on"
        self.parameters = vol.Schema(
            {
                vol.Optional("name"): str,
                vol.Optional("area"): str,
                vol.Optional("domain"): vol.Any(str, [str]),
            }
        )

    async def async_call(
        self,
        hass: HomeAssistant,
        tool_input: llm.ToolInput,
        llm_context: llm.LLMContext,
    ) -> dict[str, str]:
        return {"success": "true"}


def _speech(result: conversation.ConversationResult) -> str:
    return result.response.speech["plain"]["speech"]


async def _setup_home(hass: HomeAssistant) -> tuple[str, str]:
    assert await async_setup_component(hass, "homeassistant", {})
    assert await async_setup_component(hass, "conversation", {})
    assert await async_setup_component(hass, "intent", {})

    living = ar.async_get(hass).async_create("Living Room")
    bedroom = ar.async_get(hass).async_create("Bedroom")

    config_entry = MockConfigEntry(domain="sayso", unique_id="name-resolver-flow")
    config_entry.add_to_hass(hass)
    satellite = dr.async_get(hass).async_get_or_create(
        config_entry_id=config_entry.entry_id,
        identifiers={("sayso", "satellite")},
    )
    dr.async_get(hass).async_update_device(satellite.id, area_id=living.id)

    registry = er.async_get(hass)
    for domain, unique, name, aliases in (
        ("switch", "neighbor_lamp", "Neighbor Lamp", ()),
        ("switch", "zorbo_lamp", "Zorbo Lamp", ("Zorbo Lamp",)),
        ("switch", "bench_lamp", "Bench Lamp", ("Shared Zorbo",)),
        ("switch", "nook_lamp", "Nook Lamp", ("Shared Zorbo",)),
    ):
        entry = registry.async_get_or_create(domain, "test", unique)
        registry.async_update_entity(
            entry.entity_id, area_id=living.id, name=name, aliases=list(aliases)
        )
        hass.states.async_set(entry.entity_id, "off", attributes={"friendly_name": name})
        async_expose_entity(hass, conversation.DOMAIN, entry.entity_id, True)

    return satellite.id, living.id


@pytest.fixture
async def name_flow(hass: HomeAssistant):
    satellite_id, living_id = await _setup_home(hass)
    turn_on = _HassTurnOn()
    schema = CompiledToolSchema(
        tools=compile_tools([turn_on]),
        fingerprint=schema_fingerprint(list(compile_tools([turn_on]))),
    )
    api = SimpleNamespace(
        tools=[turn_on],
        async_call_tool=AsyncMock(return_value={"success": True}),
    )
    agent = SaySoConversationEntity(
        MockConfigEntry(domain="sayso", entry_id="name-resolver-flow")
    )
    agent.hass = hass
    engine = AsyncMock()

    def make_turn(
        text: str,
        *,
        conversation_id: str = "name-resolver-conv",
        voice: bool = True,
    ) -> _Turn:
        return _Turn(
            entry_id="name-resolver-flow",
            agent_id="conversation.sayso",
            runtime=SimpleNamespace(
                engine=engine,
                model="test",
                temperature=0,
                max_output_tokens=160,
                max_tool_iterations=1,
                llm_api=None,
                system_prompt="",
            ),
            user_input=conversation.ConversationInput(
                text=text,
                context=Context(),
                conversation_id=conversation_id,
                language="en",
                agent_id="conversation.sayso",
                device_id=satellite_id if voice else None,
                satellite_id=None,
            ),
            chat_log=conversation.ChatLog(hass, conversation_id, llm_api=api),
            trace=TraceContext("name-resolver-flow"),
        )

    async def answer(
        turn: _Turn,
        tool_calls: list[ToolCall] | None = None,
        *,
        model: ChatCompletionResult | None = None,
    ):
        if model is None:
            model = (
                ChatCompletionResult(content=None, tool_calls=tool_calls or [])
                if tool_calls
                else ChatCompletionResult(content="Hello.", tool_calls=[])
            )
        engine.reset_mock()
        engine.async_chat_completion = AsyncMock(return_value=model)
        with (
            patch.object(conversation.ChatLog, "async_provide_llm_data", new=AsyncMock()),
            patch(
                "custom_components.sayso.conversation.compile_llm_tools",
                return_value=schema,
            ),
        ):
            return await agent._async_answer(turn)

    return SimpleNamespace(
        agent=agent,
        api=api,
        engine=engine,
        make_turn=make_turn,
        answer=answer,
        satellite_id=satellite_id,
        living_id=living_id,
    )


def _trace_metadata(turn: _Turn) -> dict:
    for event in turn.trace.events:
        if event.stage == "tool_parse_completed" and event.metadata:
            return event.metadata
    return {}


async def test_alias_override_executes_on_renamed_entity(name_flow) -> None:
    call = ToolCall(id="call", name="HassTurnOn", arguments={"name": "Neighbor Lamp", "domain": ["switch"]})
    turn = name_flow.make_turn("turn on the zorbo lamp")

    result = await name_flow.answer(turn, [call])
    name_flow.api.async_call_tool.assert_awaited_once()
    assert name_flow.api.async_call_tool.await_args.args[0].tool_args["name"] == "Zorbo Lamp"
    metadata = _trace_metadata(turn)
    renames = metadata.get("name_resolver")
    assert renames is not None
    assert len(renames) == 1
    rename = renames[0]
    assert rename["tool"] == "HassTurnOn"
    assert rename["old_name"] == "Neighbor Lamp"
    assert rename["new_name"] == "Zorbo Lamp"
    assert rename["tier"] == "exact"
    assert rename["phrase"] == "zorbo lamp"
    assert _speech(result) == "Done."


async def test_shared_alias_asks_and_executes_nothing(name_flow) -> None:
    call = ToolCall(id="call", name="HassTurnOn", arguments={"name": "Bench Lamp", "domain": ["switch"]})
    turn = name_flow.make_turn("turn on the shared zorbo")

    result = await name_flow.answer(turn, [call])
    name_flow.api.async_call_tool.assert_not_awaited()
    held = name_flow.agent._held["name-resolver-conv"]
    assert {e.name for e in held.options} == {"Bench Lamp", "Nook Lamp"}
    assert _speech(result) == "The Bench Lamp or the Nook Lamp?"
    assert result.continue_conversation is True


async def test_text_shared_alias_asks_and_executes_nothing(name_flow) -> None:
    call = ToolCall(id="call", name="HassTurnOn", arguments={"name": "Bench Lamp", "domain": ["switch"]})
    turn = name_flow.make_turn("turn on the shared zorbo", voice=False)

    result = await name_flow.answer(turn, [call])

    name_flow.api.async_call_tool.assert_not_awaited()
    held = name_flow.agent._held["name-resolver-conv"]
    assert {e.name for e in held.options} == {"Bench Lamp", "Nook Lamp"}
    assert _speech(result) == "The Bench Lamp or the Nook Lamp?"
    assert result.continue_conversation is True


async def test_shared_alias_three_owners_asks_naming_all(name_flow) -> None:
    hass = name_flow.agent.hass
    living_id = name_flow.living_id
    registry = er.async_get(hass)
    entry = registry.async_get_or_create("switch", "test", "third_shared_lamp")
    registry.async_update_entity(
        entry.entity_id,
        area_id=living_id,
        name="Third Zorbo Lamp",
        aliases=["Shared Zorbo"],
    )
    hass.states.async_set(entry.entity_id, "off", attributes={"friendly_name": "Third Zorbo Lamp"})
    async_expose_entity(hass, conversation.DOMAIN, entry.entity_id, True)

    call = ToolCall(id="call", name="HassTurnOn", arguments={"name": "Bench Lamp", "domain": ["switch"]})
    turn = name_flow.make_turn("turn on the shared zorbo")

    result = await name_flow.answer(turn, [call])

    name_flow.api.async_call_tool.assert_not_awaited()
    held = name_flow.agent._held["name-resolver-conv"]
    assert {e.name for e in held.options} == {"Bench Lamp", "Nook Lamp", "Third Zorbo Lamp"}
    speech = _speech(result)
    assert "Bench Lamp" in speech
    assert "Nook Lamp" in speech
    assert "Third Zorbo Lamp" in speech
    assert result.continue_conversation is True


async def test_text_grounded_name_executes(name_flow) -> None:
    call = ToolCall(id="call", name="HassTurnOn", arguments={"name": "Neighbor Lamp", "domain": ["switch"]})
    turn = name_flow.make_turn("turn on the neighbor lamp", voice=False)

    result = await name_flow.answer(turn, [call])

    name_flow.api.async_call_tool.assert_awaited_once()
    assert name_flow.api.async_call_tool.await_args.args[0].tool_args["name"] == "Neighbor Lamp"
    assert "name_resolver" not in _trace_metadata(turn)
    assert _speech(result) == "Done."
