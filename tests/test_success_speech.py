from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
import voluptuous as vol
from homeassistant.components import conversation
from homeassistant.core import Context, HomeAssistant
from homeassistant.helpers import llm
from homeassistant.setup import async_setup_component
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.sayso.client import ToolCall
from custom_components.sayso.const import ERROR_NO_TIMERS
from custom_components.sayso.conversation import SaySoConversationEntity, _Turn
from custom_components.sayso.success_speech import success_speech
from custom_components.sayso.tracing import TraceContext

TARGET = {"name": "Test Lamp", "type": "entity", "id": "light.test_lamp"}


def _data(success: list[Any] | None = None, failed: list[Any] | None = None) -> dict:
    return {"data": {"success": success or [], "failed": failed or []}}


def _timers(*timers: dict[str, Any]) -> dict:
    return {
        **_data(),
        "speech_slots": {"timers": list(timers)},
    }


def _timer(total: int, name: str = "") -> dict[str, Any]:
    return {"name": name, "total_seconds_left": total, "is_active": True}


@pytest.mark.parametrize(
    "tool_name",
    ["HassStartTimer", "intent__HassStartTimer"],
)
def test_named_start_timer(tool_name: str) -> None:
    speech = success_speech(
        tool_name, {"name": "Pizza", "hours": 0, "minutes": 15, "seconds": 0}, _data()
    )
    assert speech == "Pizza timer set for 15 minutes."


def test_unnamed_start_timer_missing_components_count_as_zero() -> None:
    assert success_speech("HassStartTimer", {"minutes": 5}, _data()) == (
        "Timer set for 5 minutes."
    )


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        ({"hours": 1}, "Timer set for 1 hour."),
        ({"hours": 2, "minutes": 0, "seconds": 0}, "Timer set for 2 hours."),
        ({"minutes": 1, "seconds": 30}, "Timer set for 1 minute and 30 seconds."),
        ({"seconds": 45}, "Timer set for 45 seconds."),
        (
            {"hours": 1, "minutes": 2, "seconds": 3},
            "Timer set for 1 hour, 2 minutes and 3 seconds.",
        ),
    ],
)
def test_start_timer_duration_wording(args: dict[str, int], expected: str) -> None:
    assert success_speech("HassStartTimer", args, _data()) == expected


def test_start_timer_all_zero_returns_none() -> None:
    args = {"hours": 0, "minutes": 0, "seconds": 0}
    assert success_speech("HassStartTimer", args, _data()) is None


def test_start_timer_with_conversation_command_returns_none() -> None:
    args = {
        "minutes": 1,
        "conversation_command": "turn on the test lamp",
    }
    assert success_speech("HassStartTimer", args, _data()) is None


@pytest.mark.parametrize("name", ["pizza timer", "Pizza Timer", "  pizza timer  "])
def test_start_timer_name_ending_in_timer_is_not_doubled(name: str) -> None:
    args = {"name": name, "hours": 0, "minutes": 15, "seconds": 0}
    assert success_speech("HassStartTimer", args, _data()) == (
        "Pizza timer set for 15 minutes."
    )


def test_start_timer_name_that_is_only_timer_is_unnamed() -> None:
    args = {"name": "Timer", "hours": 0, "minutes": 15, "seconds": 0}
    assert success_speech("HassStartTimer", args, _data()) == (
        "Timer set for 15 minutes."
    )


def test_start_timer_timer_word_not_trailing_is_kept() -> None:
    args = {"name": "timer lamp", "hours": 0, "minutes": 2, "seconds": 0}
    assert success_speech("HassStartTimer", args, _data()) == (
        "Timer lamp timer set for 2 minutes."
    )


def test_start_timer_capitalises_first_character_only() -> None:
    args = {"name": "kitchen Oven", "hours": 0, "minutes": 1, "seconds": 0}
    assert success_speech("HassStartTimer", args, _data()) == (
        "Kitchen Oven timer set for 1 minute."
    )


@pytest.mark.parametrize(
    ("total", "expected"),
    [
        (365, "6 minutes and 5 seconds"),
        (300, "5 minutes"),
        (45, "45 seconds"),
        (1, "1 second"),
        (60, "1 minute"),
        (3570, "59 minutes and 30 seconds"),
        (3600, "1 hour"),
        (3930, "1 hour and 6 minutes"),
        (7200, "2 hours"),
        (7170, "2 hours"),
    ],
)
def test_timer_status_remaining_wording(total: int, expected: str) -> None:
    speech = success_speech("HassTimerStatus", {}, _timers(_timer(total)))
    assert speech == f"{expected[0].upper()}{expected[1:]} left."


def test_timer_status_named_single_timer() -> None:
    speech = success_speech("HassTimerStatus", {}, _timers(_timer(365, "Pizza timer")))
    assert speech == "The Pizza timer has 6 minutes and 5 seconds left."


def test_timer_status_named_timer_keeps_name_as_given() -> None:
    speech = success_speech("HassTimerStatus", {}, _timers(_timer(300, "kitchen Oven")))
    assert speech == "The kitchen Oven timer has 5 minutes left."


def test_timer_status_name_that_is_only_timer_is_unnamed() -> None:
    speech = success_speech("HassTimerStatus", {}, _timers(_timer(300, "Timer")))
    assert speech == "5 minutes left."


def test_timer_status_paused_timer_returns_none() -> None:
    paused = {"name": "Pizza timer", "total_seconds_left": 300, "is_active": False}
    assert success_speech("HassTimerStatus", {}, _timers(paused)) is None


@pytest.mark.parametrize(
    "data",
    [
        {},
        _timers(),
        _timers(_timer(300), _timer(120)),
        _data(),
        {"speech_slots": {"timers": "bad"}},
        _timers({"name": "", "total_seconds_left": "300"}),
        _timers(_timer(0)),
        _timers(_timer(-5)),
    ],
)
def test_timer_status_without_one_usable_timer_returns_none(data: dict) -> None:
    assert success_speech("HassTimerStatus", {}, data) is None


def test_climate_set_temperature_integral_value() -> None:
    speech = success_speech(
        "HassClimateSetTemperature",
        {"temperature": 72.0},
        _data([TARGET]),
    )
    assert speech == "Set to 72."


def test_climate_set_temperature_keeps_one_decimal() -> None:
    speech = success_speech(
        "HassClimateSetTemperature",
        {"temperature": 72.5},
        _data([TARGET]),
    )
    assert speech == "Set to 72.5."


@pytest.mark.parametrize(
    ("temperature", "expected"),
    [
        (72.04, "Set to 72."),
        (72.0, "Set to 72."),
        (72.06, "Set to 72.1."),
        (72.5, "Set to 72.5."),
        (21.96, "Set to 22."),
        (21.95, "Set to 21.9."),
    ],
)
def test_climate_set_temperature_rounds_to_one_decimal(
    temperature: float, expected: str
) -> None:
    speech = success_speech(
        "HassClimateSetTemperature",
        {"temperature": temperature},
        _data([TARGET]),
    )
    assert speech == expected


def test_climate_set_temperature_without_success_returns_none() -> None:
    speech = success_speech(
        "HassClimateSetTemperature",
        {"temperature": 72},
        _data(),
    )
    assert speech is None


def test_climate_set_temperature_with_failed_entries_returns_none() -> None:
    speech = success_speech(
        "HassClimateSetTemperature",
        {"temperature": 72},
        _data([TARGET], [TARGET]),
    )
    assert speech is None


def test_climate_set_temperature_non_finite_returns_none() -> None:
    speech = success_speech(
        "HassClimateSetTemperature",
        {"temperature": math.nan},
        _data([TARGET]),
    )
    assert speech is None


def test_set_volume_speaks_level() -> None:
    speech = success_speech("HassSetVolume", {"volume_level": 30}, _data([TARGET]))
    assert speech == "Volume at 30."


def test_namespaced_set_volume_speaks_level() -> None:
    speech = success_speech(
        "media_player__HassSetVolume", {"volume_level": 30}, _data([TARGET])
    )
    assert speech == "Volume at 30."


def test_set_volume_without_success_returns_none() -> None:
    assert success_speech("HassSetVolume", {"volume_level": 30}, _data()) is None


def test_set_volume_with_failed_entries_returns_none() -> None:
    speech = success_speech(
        "HassSetVolume", {"volume_level": 30}, _data([TARGET], [TARGET])
    )
    assert speech is None


def test_light_brightness_only_speaks_percent() -> None:
    speech = success_speech("HassLightSet", {"brightness": 40}, _data([TARGET]))
    assert speech == "Brightness at 40 percent."


@pytest.mark.parametrize(
    "args",
    [
        {"brightness": 40, "color": "red"},
        {"brightness": 40, "temperature": 3000},
    ],
)
def test_light_brightness_with_color_or_temperature_returns_none(
    args: dict[str, Any],
) -> None:
    assert success_speech("HassLightSet", args, _data([TARGET])) is None


def test_light_brightness_without_success_returns_none() -> None:
    assert success_speech("HassLightSet", {"brightness": 40}, _data()) is None


@pytest.mark.parametrize(
    "tool_name",
    [
        "HassTurnOn",
        "HassTurnOff",
        "HassCancelTimer",
        "HassCancelAllTimers",
        "HassMediaPause",
        "HassSetVolumeRelative",
        "media_player__HassSetVolumeRelative",
        "HassStartTimerX",
    ],
)
def test_other_tools_return_none(tool_name: str) -> None:
    assert success_speech(tool_name, {"volume_step": 10}, _data([TARGET])) is None


def _turn(
    hass: HomeAssistant,
    tools: list[llm.Tool],
    *,
    voice: bool,
    follow_up: str,
) -> tuple[SaySoConversationEntity, _Turn, AsyncMock]:
    engine = SimpleNamespace(
        async_chat_completion=AsyncMock(
            return_value=SimpleNamespace(
                tool_calls=[],
                content=follow_up,
                prompt_tokens=None,
                prefix_hash=None,
                reused_tokens=None,
            )
        )
    )
    turn = _Turn(
        entry_id="success-speech",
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
            text="test utterance",
            context=Context(),
            conversation_id=None,
            language="en",
            agent_id="conversation.sayso",
            device_id=None,
            satellite_id="assist_satellite.test_satellite" if voice else None,
        ),
        chat_log=conversation.ChatLog(
            hass,
            "success-speech",
            llm_api=SimpleNamespace(tools=tools, async_call_tool=AsyncMock()),
        ),
        trace=TraceContext("success-speech"),
    )
    agent = SaySoConversationEntity(MockConfigEntry(domain="sayso"))
    agent.hass = hass
    return agent, turn, engine.async_chat_completion


class _NewToolResult:
    def __init__(self, data: dict, error: bool) -> None:
        self.data = data
        self.error = error


class _NewShapeContent:
    def __init__(self, data: dict, error: bool = False) -> None:
        self.result = _NewToolResult(data=data, error=error)


class _IntentStub(llm.IntentTool):
    def __init__(self, name: str, parameters: vol.Schema) -> None:
        self.name = name
        self.description = name
        self.parameters = parameters

    async def async_call(
        self,
        hass: HomeAssistant,
        tool_input: llm.ToolInput,
        llm_context: llm.LLMContext,
    ) -> dict[str, Any]:
        return {"success": "true"}


TIMER_PARAMETERS = vol.Schema(
    {
        vol.Optional("name"): str,
        vol.Optional("hours"): vol.Coerce(int),
        vol.Optional("minutes"): vol.Coerce(int),
        vol.Optional("seconds"): vol.Coerce(int),
        vol.Optional("conversation_command"): str,
    }
)
TOOLS = [
    _IntentStub("HassStartTimer", TIMER_PARAMETERS),
    _IntentStub("HassCancelTimer", vol.Schema({vol.Optional("name"): str})),
    _IntentStub("HassTimerStatus", vol.Schema({vol.Optional("name"): str})),
    _IntentStub(
        "HassClimateSetTemperature",
        vol.Schema({vol.Required("temperature"): vol.Coerce(float)}),
    ),
    _IntentStub(
        "HassSetVolume",
        vol.Schema({vol.Required("volume_level"): vol.Coerce(int)}),
    ),
    _IntentStub(
        "HassLightSet",
        vol.Schema({vol.Optional("brightness"): vol.Coerce(int)}),
    ),
    _IntentStub("HassTurnOn", vol.Schema({vol.Optional("name"): str})),
]


async def _run(
    hass: HomeAssistant,
    calls: list[ToolCall],
    results: list[_NewShapeContent],
    *,
    voice: bool,
    follow_up: str = "Follow-up reply.",
) -> tuple[str, AsyncMock]:
    assert await async_setup_component(hass, "homeassistant", {})
    assert await async_setup_component(hass, "conversation", {})
    agent, turn, complete = _turn(hass, TOOLS, voice=voice, follow_up=follow_up)

    async def fake_add_assistant_content(self, content, tool_call_tasks=None):
        for result in results:
            yield result

    with patch.object(
        conversation.ChatLog,
        "async_add_assistant_content",
        fake_add_assistant_content,
    ):
        result = await agent._async_run_tool_calls(turn, calls, confirmed=True)
    return result.response.speech["plain"]["speech"], complete


async def test_voice_start_timer_speaks_templated_reply(hass: HomeAssistant) -> None:
    speech, complete = await _run(
        hass,
        [
            ToolCall(
                id="call",
                name="HassStartTimer",
                arguments={
                    "name": "Pizza timer",
                    "hours": 0,
                    "minutes": 15,
                    "seconds": 0,
                },
            )
        ],
        [_NewShapeContent(_data())],
        voice=True,
    )
    assert speech == "Pizza timer set for 15 minutes."
    complete.assert_not_awaited()


async def test_non_voice_start_timer_stays_done(hass: HomeAssistant) -> None:
    speech, complete = await _run(
        hass,
        [
            ToolCall(
                id="call",
                name="HassStartTimer",
                arguments={
                    "name": "Pizza timer",
                    "hours": 0,
                    "minutes": 15,
                    "seconds": 0,
                },
            )
        ],
        [_NewShapeContent(_data())],
        voice=False,
    )
    assert speech == "Done."
    complete.assert_not_awaited()


async def test_voice_single_timer_status_skips_follow_up(hass: HomeAssistant) -> None:
    speech, complete = await _run(
        hass,
        [ToolCall(id="call", name="HassTimerStatus", arguments={})],
        [_NewShapeContent(_timers(_timer(365, "Pizza timer")))],
        voice=True,
    )
    assert speech == "The Pizza timer has 6 minutes and 5 seconds left."
    complete.assert_not_awaited()


async def test_voice_multi_timer_status_keeps_follow_up(hass: HomeAssistant) -> None:
    speech, complete = await _run(
        hass,
        [ToolCall(id="call", name="HassTimerStatus", arguments={})],
        [_NewShapeContent(_timers(_timer(365, "Pizza timer"), _timer(60)))],
        voice=True,
        follow_up="You have two timers.",
    )
    assert speech == "You have two timers."
    complete.assert_awaited_once()


async def test_voice_timer_failure_keeps_error_speech(hass: HomeAssistant) -> None:
    speech, complete = await _run(
        hass,
        [ToolCall(id="call", name="HassCancelTimer", arguments={})],
        [
            _NewShapeContent(
                {"error": "TimerNotFoundError", "error_text": "No timers"}, error=True
            )
        ],
        voice=True,
    )
    assert speech == ERROR_NO_TIMERS
    complete.assert_not_awaited()


async def test_voice_multi_call_batch_keeps_follow_up(hass: HomeAssistant) -> None:
    speech, complete = await _run(
        hass,
        [
            ToolCall(id="a", name="HassStartTimer", arguments={"minutes": 1}),
            ToolCall(id="b", name="HassStartTimer", arguments={"minutes": 2}),
        ],
        [_NewShapeContent(_data()), _NewShapeContent(_data())],
        voice=True,
        follow_up="Both timers are set.",
    )
    assert speech == "Both timers are set."
    complete.assert_awaited_once()


async def test_voice_climate_success_speaks_temperature(hass: HomeAssistant) -> None:
    speech, complete = await _run(
        hass,
        [
            ToolCall(
                id="call",
                name="HassClimateSetTemperature",
                arguments={"temperature": 72},
            )
        ],
        [_NewShapeContent(_data([TARGET]))],
        voice=True,
    )
    assert speech == "Set to 72."
    complete.assert_not_awaited()


async def test_voice_climate_partial_failure_falls_back_to_done(
    hass: HomeAssistant,
) -> None:
    speech, complete = await _run(
        hass,
        [
            ToolCall(
                id="call",
                name="HassClimateSetTemperature",
                arguments={"temperature": 72},
            )
        ],
        [_NewShapeContent(_data([TARGET], [TARGET]))],
        voice=True,
    )
    assert speech == "Done."
    complete.assert_not_awaited()


async def test_voice_turn_on_stays_done(hass: HomeAssistant) -> None:
    speech, complete = await _run(
        hass,
        [ToolCall(id="call", name="HassTurnOn", arguments={"name": "Test Lamp"})],
        [_NewShapeContent(_data([TARGET]))],
        voice=True,
    )
    assert speech == "Done."
    complete.assert_not_awaited()


async def test_voice_string_timer_args_speak_templated_reply(
    hass: HomeAssistant,
) -> None:
    speech, complete = await _run(
        hass,
        [
            ToolCall(
                id="call",
                name="HassStartTimer",
                arguments={
                    "name": "Pizza timer",
                    "hours": "0",
                    "minutes": "15",
                    "seconds": "0",
                },
            )
        ],
        [_NewShapeContent(_data())],
        voice=True,
    )
    assert speech == "Pizza timer set for 15 minutes."
    complete.assert_not_awaited()


async def test_voice_string_volume_speaks_templated_reply(hass: HomeAssistant) -> None:
    speech, complete = await _run(
        hass,
        [
            ToolCall(
                id="call",
                name="HassSetVolume",
                arguments={"volume_level": "30"},
            )
        ],
        [_NewShapeContent(_data([TARGET]))],
        voice=True,
    )
    assert speech == "Volume at 30."
    complete.assert_not_awaited()


async def test_voice_float_brightness_speaks_templated_reply(
    hass: HomeAssistant,
) -> None:
    speech, complete = await _run(
        hass,
        [
            ToolCall(
                id="call",
                name="HassLightSet",
                arguments={"brightness": 40.0},
            )
        ],
        [_NewShapeContent(_data([TARGET]))],
        voice=True,
    )
    assert speech == "Brightness at 40 percent."
    complete.assert_not_awaited()


async def test_voice_string_temperature_speaks_templated_reply(
    hass: HomeAssistant,
) -> None:
    speech, complete = await _run(
        hass,
        [
            ToolCall(
                id="call",
                name="HassClimateSetTemperature",
                arguments={"temperature": "72"},
            )
        ],
        [_NewShapeContent(_data([TARGET]))],
        voice=True,
    )
    assert speech == "Set to 72."
    complete.assert_not_awaited()
