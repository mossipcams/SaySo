from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from homeassistant.components.light import ColorMode, LightEntity
from homeassistant.components.media_player import (
    MediaPlayerEntity,
    MediaPlayerEntityFeature,
    MediaPlayerState,
)
from homeassistant.components.switch import SwitchEntity
from homeassistant.core import HomeAssistant
from homeassistant.setup import async_setup_component
from pytest_homeassistant_custom_component.common import (
    setup_test_component_platform,
)

from custom_components.sayso.client import (
    ChatCompletionResult,
    LlamaCppClient,
    ToolCall,
)
from custom_components.sayso.conversation import _waits_for_media_restores
from custom_components.sayso.schema import clear_compile_cache
from tests.test_conversation import (
    _converse,
    _create_entry,
    mock_llama_client,
)


@pytest.fixture(autouse=True)
def _reset_schema_compile_cache() -> None:
    clear_compile_cache()
    yield
    clear_compile_cache()


class _TestLight(LightEntity):
    _attr_name = "Living Room"
    _attr_unique_id = "living_room"
    _attr_supported_color_modes = {ColorMode.ONOFF}
    _attr_color_mode = ColorMode.ONOFF

    def __init__(self) -> None:
        self._is_on = False

    @property
    def is_on(self) -> bool:
        return self._is_on

    async def async_turn_on(self, **kwargs: Any) -> None:
        self._is_on = True
        self.async_write_ha_state()

    async def async_turn_off(self, **kwargs: Any) -> None:
        self._is_on = False
        self.async_write_ha_state()


class _TestSwitch(SwitchEntity):
    _attr_name = "Kitchen Switch"
    _attr_unique_id = "kitchen_switch"

    def __init__(self) -> None:
        self._is_on = False

    @property
    def is_on(self) -> bool:
        return self._is_on

    async def async_turn_on(self, **kwargs: Any) -> None:
        self._is_on = True
        self.async_write_ha_state()

    async def async_turn_off(self, **kwargs: Any) -> None:
        self._is_on = False
        self.async_write_ha_state()


class _TestPlayer(MediaPlayerEntity):
    _attr_name = "TV"
    _attr_unique_id = "tv"
    _attr_state = MediaPlayerState.PLAYING
    _attr_supported_features = MediaPlayerEntityFeature.PAUSE

    def __init__(self) -> None:
        self.paused = False

    async def async_media_pause(self) -> None:
        self.paused = True
        self._attr_state = MediaPlayerState.PAUSED
        self.async_write_ha_state()


@pytest.fixture
async def assist_all(hass: HomeAssistant) -> None:
    setup_test_component_platform(hass, "light", [_TestLight()])
    setup_test_component_platform(hass, "switch", [_TestSwitch()])
    setup_test_component_platform(hass, "media_player", [_TestPlayer()])
    assert await async_setup_component(
        hass, "scene", {"scene": [{"name": "Movie Night", "entities": {}}]}
    )
    assert await async_setup_component(hass, "light", {"light": {"platform": "test"}})
    assert await async_setup_component(hass, "switch", {"switch": {"platform": "test"}})
    assert await async_setup_component(
        hass, "media_player", {"media_player": {"platform": "test"}}
    )
    assert await async_setup_component(hass, "intent", {})
    await hass.async_block_till_done()


def _calls(*calls: ToolCall) -> list[ChatCompletionResult]:
    return [
        ChatCompletionResult(content=None, tool_calls=list(calls)),
        ChatCompletionResult(content="Done.", tool_calls=[]),
    ]


async def _converse_with_wait_patch(
    hass: HomeAssistant,
    entry: Any,
    text: str,
    responses: list[ChatCompletionResult],
) -> tuple[Any, AsyncMock]:
    with (
        patch(
            "custom_components.sayso.ducking.async_wait_for_restores",
            new=AsyncMock(),
        ) as mock_wait,
        patch.object(
            LlamaCppClient,
            "chat_completion",
            new=AsyncMock(side_effect=responses),
        ),
    ):
        result = await _converse(hass, entry, text)
    return result, mock_wait


async def test_light_command_does_not_wait(
    hass: HomeAssistant, mock_llama_client: None, assist_all: None
) -> None:
    entry = await _create_entry(hass)
    result, mock_wait = await _converse_with_wait_patch(
        hass,
        entry,
        "Turn on the Living Room light",
        _calls(
            ToolCall(
                id="call_1",
                name="HassTurnOn",
                arguments={"name": "Living Room", "domain": ["light"]},
            )
        ),
    )
    mock_wait.assert_not_awaited()
    assert hass.states.get("light.living_room").state == "on"


async def test_switch_command_does_not_wait(
    hass: HomeAssistant, mock_llama_client: None, assist_all: None
) -> None:
    entry = await _create_entry(hass)
    result, mock_wait = await _converse_with_wait_patch(
        hass,
        entry,
        "Turn on the Kitchen Switch",
        _calls(
            ToolCall(
                id="call_1",
                name="HassTurnOn",
                arguments={"name": "Kitchen Switch", "domain": ["switch"]},
            )
        ),
    )
    mock_wait.assert_not_awaited()
    assert hass.states.get("switch.kitchen_switch").state == "on"


async def test_timer_command_does_not_wait(
    hass: HomeAssistant, mock_llama_client: None, assist_all: None
) -> None:
    entry = await _create_entry(hass)
    result, mock_wait = await _converse_with_wait_patch(
        hass,
        entry,
        "Cancel all timers",
        _calls(
            ToolCall(
                id="call_1",
                name="HassCancelAllTimers",
                arguments={},
            )
        ),
    )
    mock_wait.assert_not_awaited()


async def test_media_player_command_waits(
    hass: HomeAssistant, mock_llama_client: None, assist_all: None
) -> None:
    entry = await _create_entry(hass)
    result, mock_wait = await _converse_with_wait_patch(
        hass,
        entry,
        "Pause the TV",
        _calls(
            ToolCall(
                id="call_1",
                name="HassMediaPause",
                arguments={"name": "TV"},
            )
        ),
    )
    mock_wait.assert_awaited()
    assert hass.states.get("media_player.tv").state == "paused"


async def test_scene_command_waits(
    hass: HomeAssistant, mock_llama_client: None, assist_all: None
) -> None:
    entry = await _create_entry(hass)
    result, mock_wait = await _converse_with_wait_patch(
        hass,
        entry,
        "Turn on the Movie Night scene",
        _calls(
            ToolCall(
                id="call_1",
                name="HassTurnOn",
                arguments={"name": "Movie Night", "domain": ["scene"]},
            )
        ),
    )
    mock_wait.assert_awaited()
    assert hass.states.get("scene.movie_night").state != "unknown"


async def test_call_without_domain_waits(
    hass: HomeAssistant, mock_llama_client: None, assist_all: None
) -> None:
    entry = await _create_entry(hass)
    result, mock_wait = await _converse_with_wait_patch(
        hass,
        entry,
        "Turn on the Living Room light",
        _calls(
            ToolCall(
                id="call_1",
                name="HassTurnOn",
                arguments={"name": "Living Room"},
            )
        ),
    )
    mock_wait.assert_awaited()


async def test_mixed_light_and_media_batch_waits(
    hass: HomeAssistant, mock_llama_client: None, assist_all: None
) -> None:
    entry = await _create_entry(hass)
    result, mock_wait = await _converse_with_wait_patch(
        hass,
        entry,
        "Turn on the Living Room light and pause the TV",
        _calls(
            ToolCall(
                id="call_1",
                name="HassTurnOn",
                arguments={"name": "Living Room", "domain": ["light"]},
            ),
            ToolCall(
                id="call_2",
                name="HassMediaPause",
                arguments={"name": "TV"},
            ),
        ),
    )
    mock_wait.assert_awaited()
    assert hass.states.get("light.living_room").state == "on"
    assert hass.states.get("media_player.tv").state == "paused"


@pytest.mark.parametrize(
    ("name", "arguments", "waits"),
    [
        ("climate__HassClimateSetTemperature", {"temperature": 70}, False),
        ("intent__HassTurnOn", {"domain": ["cover"]}, False),
        ("intent__HassTurnOn", {"domain": ["fan"]}, False),
        ("light__HassLightSet", {"brightness": 50}, False),
        ("intent__HassTurnOn", {"domain": ["lock"]}, False),
        ("intent__HassTurnOn", {"domain": ["switch"]}, False),
        ("todo__HassListAddItem", {"item": "milk"}, False),
        ("vacuum__HassVacuumStart", {}, False),
        ("media_player__HassMediaPause", {}, True),
        ("intent__HassTurnOn", {"domain": ["media_player"]}, True),
        ("intent__HassTurnOn", {"domain": ["scene"]}, True),
        ("intent__HassTurnOn", {"domain": ["script"]}, True),
        ("intent__HassTurnOn", {"name": "TV"}, True),
    ],
)
def test_waits_for_media_restores_by_domain(
    name: str, arguments: dict[str, Any], waits: bool
) -> None:
    call = ToolCall(id="call_1", name=name, arguments=arguments)
    assert _waits_for_media_restores([(call, arguments)]) is waits
