from __future__ import annotations

import asyncio

from homeassistant.core import HomeAssistant
from homeassistant.helpers import entity_registry as er

from custom_components.sayso.vad_sensitivity import (
    async_setup_vad_sensitivity,
    async_teardown_vad_sensitivity,
)


async def test_teardown_completes_with_unrelated_pending_task(hass: HomeAssistant) -> None:
    setup = await async_setup_vad_sensitivity(hass)
    await hass.async_block_till_done()
    assert hass.states.get(setup.entity_id) is not None

    never_set = asyncio.Event()
    unrelated = hass.async_create_task(never_set.wait())
    try:
        await asyncio.wait_for(async_teardown_vad_sensitivity(hass, setup), timeout=5)
    finally:
        never_set.set()
        await unrelated

    assert hass.states.get(setup.entity_id) is None
    assert er.async_get(hass).async_get(setup.entity_id) is None
