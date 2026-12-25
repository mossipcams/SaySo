from __future__ import annotations

from typing import Any

from homeassistant.components.media_player import (
    ATTR_MEDIA_VOLUME_MUTED,
    MediaPlayerEntityFeature,
    MediaPlayerState,
)
from homeassistant.const import ATTR_SUPPORTED_FEATURES
from homeassistant.core import HomeAssistant
from homeassistant.helpers import area_registry as ar
from homeassistant.helpers import entity_registry as er
from pytest_homeassistant_custom_component.common import async_mock_service

from custom_components.sayso.ducking import (
    async_setup_ducking,
    async_wait_for_restores,
)

MUTE_ATTRS = {
    ATTR_MEDIA_VOLUME_MUTED: False,
    ATTR_SUPPORTED_FEATURES: MediaPlayerEntityFeature.VOLUME_MUTE,
}


def _area(hass: HomeAssistant, name: str) -> str:
    return ar.async_get(hass).async_create(name).id


def _register(
    hass: HomeAssistant,
    domain: str,
    name: str,
    area_id: str | None = None,
) -> str:
    registry = er.async_get(hass)
    entry = registry.async_get_or_create(
        domain,
        "test",
        name,
        suggested_object_id=name,
    )
    if area_id is not None:
        registry.async_update_entity(entry.entity_id, area_id=area_id)
    return entry.entity_id


async def _set(
    hass: HomeAssistant,
    entity_id: str,
    state: str,
    attributes: dict[str, Any] | None = None,
) -> None:
    hass.states.async_set(entity_id, state, attributes or {})
    await hass.async_block_till_done()


def _data(calls: list[Any]) -> list[dict[str, Any]]:
    return [dict(call.data) for call in calls]


async def test_idle_player_supporting_mute_is_not_ducked(hass: HomeAssistant) -> None:
    kitchen = _area(hass, "Kitchen")
    satellite = _register(hass, "assist_satellite", "kitchen_sat", area_id=kitchen)
    player = _register(hass, "media_player", "kitchen_player", area_id=kitchen)
    await _set(hass, satellite, "idle")
    await _set(hass, player, MediaPlayerState.IDLE, MUTE_ATTRS)
    mute_calls = async_mock_service(hass, "media_player", "volume_mute")
    await async_setup_ducking(hass, 0.02)

    await _set(hass, satellite, "listening")
    assert mute_calls == []

    await _set(hass, satellite, "idle")
    assert mute_calls == []
    await async_wait_for_restores(hass)
    assert mute_calls == []


async def test_only_on_player_is_ducked_when_area_has_idle_player(
    hass: HomeAssistant,
) -> None:
    kitchen = _area(hass, "Kitchen")
    satellite = _register(hass, "assist_satellite", "kitchen_sat", area_id=kitchen)
    idle_player = _register(hass, "media_player", "kitchen_idle", area_id=kitchen)
    on_player = _register(hass, "media_player", "kitchen_on", area_id=kitchen)
    await _set(hass, satellite, "idle")
    await _set(hass, idle_player, MediaPlayerState.IDLE, MUTE_ATTRS)
    await _set(hass, on_player, "on", MUTE_ATTRS)
    mute_calls = async_mock_service(hass, "media_player", "volume_mute")
    await async_setup_ducking(hass, 0.02)

    await _set(hass, satellite, "listening")
    assert _data(mute_calls) == [
        {"entity_id": on_player, ATTR_MEDIA_VOLUME_MUTED: True}
    ]

    await _set(hass, satellite, "idle")
    assert _data(mute_calls) == [
        {"entity_id": on_player, ATTR_MEDIA_VOLUME_MUTED: True},
        {"entity_id": on_player, ATTR_MEDIA_VOLUME_MUTED: False},
    ]
