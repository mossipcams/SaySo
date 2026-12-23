from __future__ import annotations

import asyncio
import json
import sys
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from homeassistant.components import conversation
from homeassistant.components.conversation.chat_log import DATA_CHAT_LOGS
from homeassistant.components.intent import async_register_timer_handler
from homeassistant.config_entries import ConfigEntryState
from homeassistant.const import EVENT_HOMEASSISTANT_STARTED, EVENT_STATE_CHANGED
from homeassistant.core import Context, CoreState, HomeAssistant
from homeassistant.helpers import (
    area_registry as ar,
    device_registry as dr,
    entity_registry as er,
)
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.sayso.const import (
    BACKEND_EMBEDDED,
    CONF_BACKEND,
    CONF_MODEL,
    CONF_PROMPT_FORMAT,
    DOMAIN,
    PROMPT_FORMAT_COMPACT,
    PROMPT_FORMAT_COMPACT_AREA,
    PROMPT_FORMAT_SAYSO,
)
from custom_components.sayso.inference import EmbeddedEngine, ExternalEngine
from tests.test_conversation import (
    _create_entry,
    assist_light,
    mock_llama_client,
)
from tests.test_prompt_preload_engine import _StubLlama, _stub_module

WAIT_SECONDS = 5


class _FakeLlama:
    def __init__(self) -> None:
        self.preload_stop: Any = None
        self.prefill_evaluated = 0
        self.preloads: list[dict[str, Any]] = []
        self.commands: list[dict[str, Any]] = []
        self.hold = False
        self.error: Exception | None = None
        self.preload_started = threading.Event()
        self.preload_ended = threading.Event()

    def create_chat_completion(self, **kwargs: Any) -> dict[str, Any]:
        if self.preload_stop is None:
            self.commands.append(kwargs)
        else:
            self.preloads.append(kwargs)
            self.preload_started.set()
            if self.error is not None:
                raise self.error
            pause = threading.Event()
            for _ in range(WAIT_SECONDS * 100):
                if not self.hold or self.preload_stop():
                    break
                pause.wait(0.01)
            self.preload_ended.set()
        return {"choices": [{"message": {"role": "assistant", "content": "Okay."}}]}


@pytest.fixture
def llama() -> Iterator[_FakeLlama]:
    fake = _FakeLlama()
    with (
        patch.object(EmbeddedEngine, "_load", return_value=fake),
        patch("custom_components.sayso.async_ensure_llama_cpp", new=AsyncMock()),
    ):
        yield fake
        fake.hold = False


class _Satellite:
    def __init__(self, hass: HomeAssistant, name: str, area: str) -> None:
        self.hass = hass
        source = MockConfigEntry(domain="esphome")
        source.add_to_hass(hass)
        area_entry = ar.async_get(hass).async_get_or_create(area)
        devices = dr.async_get(hass)
        self.device_id = devices.async_get_or_create(
            config_entry_id=source.entry_id, identifiers={("esphome", name)}
        ).id
        devices.async_update_device(self.device_id, area_id=area_entry.id)
        self.entity_id = (
            er.async_get(hass)
            .async_get_or_create(
                "assist_satellite",
                "esphome",
                name,
                suggested_object_id=name,
                device_id=self.device_id,
            )
            .entity_id
        )
        hass.states.async_set(self.entity_id, "unavailable")

    def connect(self) -> None:
        self._unregister = async_register_timer_handler(
            self.hass, self.device_id, lambda *_: None
        )
        self.hass.states.async_set(self.entity_id, "idle")

    def disconnect(self) -> None:
        self._unregister()
        self.hass.states.async_set(self.entity_id, "unavailable")

    async def command(self, entry: MockConfigEntry, text: str) -> None:
        await conversation.async_converse(
            self.hass,
            text,
            None,
            Context(),
            agent_id=entry.entry_id,
            device_id=self.device_id,
            satellite_id=self.entity_id,
        )


@pytest.fixture
def satellite(hass: HomeAssistant, assist_light: None) -> _Satellite:
    return _Satellite(hass, "kitchen_satellite", "Kitchen")


async def _settle(hass: HomeAssistant) -> None:
    await hass.async_block_till_done(wait_background_tasks=True)


async def _load(
    hass: HomeAssistant, tmp_path: Path, prompt_format: str = PROMPT_FORMAT_COMPACT
) -> MockConfigEntry:
    model = tmp_path / "model.gguf"
    model.write_bytes(b"gguf")
    entry = MockConfigEntry(
        domain=DOMAIN,
        data={CONF_BACKEND: BACKEND_EMBEDDED},
        options={CONF_MODEL: str(model), CONF_PROMPT_FORMAT: prompt_format},
        minor_version=3,
    )
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    return entry


def _offers(call: dict[str, Any], tool: str) -> bool:
    prompt = json.dumps([call["messages"][0]["content"], call.get("tools")])
    return tool in prompt


@pytest.mark.parametrize(
    "prompt_format", [PROMPT_FORMAT_COMPACT, PROMPT_FORMAT_COMPACT_AREA]
)
async def test_connect_after_startup_preloads_what_the_next_command_sends(
    hass: HomeAssistant,
    llama: _FakeLlama,
    satellite: _Satellite,
    tmp_path: Path,
    prompt_format: str,
) -> None:
    hass.set_state(CoreState.starting)
    entry = await _load(hass, tmp_path, prompt_format)
    hass.set_state(CoreState.running)
    hass.bus.async_fire(EVENT_HOMEASSISTANT_STARTED)
    await _settle(hass)
    assert llama.preloads == []

    satellite.connect()
    await _settle(hass)

    assert len(llama.preloads) == 1
    assert llama.commands == []
    assert entry.runtime_data.traces.query(limit=10) == []
    assert not hass.data.get(DATA_CHAT_LOGS)

    await satellite.command(entry, "turn on the lights")

    preload, command = llama.preloads[0], llama.commands[0]
    assert preload["messages"][0]["role"] == "system"
    assert preload["messages"][0] == command["messages"][0]
    assert preload.get("tools") == command.get("tools")
    assert _offers(preload, "HassStartTimer")
    assert _offers(preload, "HassTurnOn")
    if prompt_format == PROMPT_FORMAT_COMPACT_AREA:
        assert "satellite_area: Kitchen" in preload["messages"][0]["content"]


async def test_satellite_connected_at_load_preloads_once(
    hass: HomeAssistant, llama: _FakeLlama, satellite: _Satellite, tmp_path: Path
) -> None:
    satellite.connect()
    await _load(hass, tmp_path)
    await _settle(hass)

    assert len(llama.preloads) == 1
    assert _offers(llama.preloads[0], "HassStartTimer")


async def test_satellite_connected_during_startup_waits_for_started(
    hass: HomeAssistant, llama: _FakeLlama, satellite: _Satellite, tmp_path: Path
) -> None:
    hass.set_state(CoreState.starting)
    await _load(hass, tmp_path)
    satellite.connect()
    await _settle(hass)
    assert llama.preloads == []

    hass.set_state(CoreState.running)
    hass.bus.async_fire(EVENT_HOMEASSISTANT_STARTED)
    await _settle(hass)
    assert len(llama.preloads) == 1


async def test_other_state_changes_do_not_preload(
    hass: HomeAssistant, llama: _FakeLlama, satellite: _Satellite, tmp_path: Path
) -> None:
    await _load(hass, tmp_path)
    async_register_timer_handler(hass, "phone", lambda *_: None)
    hass.states.async_set("device_tracker.phone", "home")
    await _settle(hass)
    assert llama.preloads == []


async def test_reconnect_does_not_queue_a_duplicate(
    hass: HomeAssistant,
    llama: _FakeLlama,
    satellite: _Satellite,
    tmp_path: Path,
) -> None:
    llama.hold = True
    await _load(hass, tmp_path)
    satellite.connect()
    assert await hass.async_add_executor_job(llama.preload_started.wait, WAIT_SECONDS)

    for _ in range(3):
        satellite.disconnect()
        await hass.async_block_till_done()
        satellite.connect()
        await hass.async_block_till_done()

    llama.hold = False
    await _settle(hass)
    assert len(llama.preloads) == 1


async def test_failed_preload_is_retried_on_reconnect(
    hass: HomeAssistant, llama: _FakeLlama, satellite: _Satellite, tmp_path: Path
) -> None:
    await _load(hass, tmp_path)
    llama.error = RuntimeError("transient")
    satellite.connect()
    await _settle(hass)
    assert len(llama.preloads) == 1

    llama.error = None
    satellite.disconnect()
    satellite.connect()
    await _settle(hass)
    assert len(llama.preloads) == 2


async def test_reconnect_preloads_again_after_another_prompt_replaced_it(
    hass: HomeAssistant, llama: _FakeLlama, satellite: _Satellite, tmp_path: Path
) -> None:
    await _load(hass, tmp_path, PROMPT_FORMAT_COMPACT_AREA)
    satellite.connect()
    await _settle(hass)
    assert len(llama.preloads) == 1

    other = _Satellite(hass, "bedroom_satellite", "Bedroom")
    other.connect()
    await _settle(hass)
    assert len(llama.preloads) == 2

    satellite.disconnect()
    satellite.connect()
    await _settle(hass)
    assert len(llama.preloads) == 3


async def test_reconnect_with_live_prefix_evaluates_zero_tokens(
    hass: HomeAssistant,
    satellite: _Satellite,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "llama_cpp", _stub_module(_StubLlama))
    with patch("custom_components.sayso.async_ensure_llama_cpp", new=AsyncMock()):
        entry = await _load(hass, tmp_path)
    satellite.connect()
    await _settle(hass)
    llm = entry.runtime_data.engine._llm
    assert llm.evals != []
    evals = list(llm.evals)
    prompts = len(llm.prompts)
    for _ in range(3):
        satellite.disconnect()
        satellite.connect()
        await _settle(hass)
    assert len(llm.prompts) == prompts + 3
    assert llm.evals == evals


async def test_reconnect_preloads_again_when_the_home_changed(
    hass: HomeAssistant, llama: _FakeLlama, satellite: _Satellite, tmp_path: Path
) -> None:
    entry = await _load(hass, tmp_path)
    satellite.connect()
    await _settle(hass)
    satellite.disconnect()
    hass.states.async_set("light.desk", "off", {"friendly_name": "Desk"})
    satellite.connect()
    await _settle(hass)
    assert len(llama.preloads) == 2

    await satellite.command(entry, "turn on the lights")
    assert llama.preloads[1]["messages"][0] == llama.commands[0]["messages"][0]


async def test_http_backend_registers_no_trigger(
    hass: HomeAssistant, mock_llama_client: None, satellite: _Satellite
) -> None:
    with (
        patch.object(ExternalEngine, "async_preload", new=AsyncMock()) as preload,
        patch("custom_components.sayso.conversation.async_at_started") as at_started,
    ):
        entry = await _create_entry(hass)
        hass.config_entries.async_update_entry(
            entry,
            options={**entry.options, CONF_PROMPT_FORMAT: PROMPT_FORMAT_COMPACT},
        )
        await hass.async_block_till_done()
        satellite.connect()
        await _settle(hass)
    preload.assert_not_called()
    at_started.assert_not_called()


async def test_older_prompt_format_is_not_preloaded(
    hass: HomeAssistant, llama: _FakeLlama, satellite: _Satellite, tmp_path: Path
) -> None:
    await _load(hass, tmp_path, PROMPT_FORMAT_SAYSO)
    satellite.connect()
    await _settle(hass)
    assert llama.preloads == []


async def test_setup_does_not_wait_and_unload_stops_the_preload(
    hass: HomeAssistant, llama: _FakeLlama, satellite: _Satellite, tmp_path: Path
) -> None:
    llama.hold = True
    satellite.connect()
    listeners = hass.bus.async_listeners().get(EVENT_STATE_CHANGED, 0)
    entry = await _load(hass, tmp_path)
    assert entry.state is ConfigEntryState.LOADED
    assert await hass.async_add_executor_job(llama.preload_started.wait, WAIT_SECONDS)
    assert not llama.preload_ended.is_set()

    async with asyncio.timeout(WAIT_SECONDS / 2):
        assert await hass.config_entries.async_unload(entry.entry_id)
    assert llama.preload_ended.is_set()
    assert entry.state is ConfigEntryState.NOT_LOADED
    assert hass.bus.async_listeners().get(EVENT_STATE_CHANGED, 0) == listeners

    satellite.disconnect()
    satellite.connect()
    await _settle(hass)
    assert len(llama.preloads) == 1


async def test_unload_before_started_leaves_no_trigger(
    hass: HomeAssistant, llama: _FakeLlama, satellite: _Satellite, tmp_path: Path
) -> None:
    hass.set_state(CoreState.starting)
    entry = await _load(hass, tmp_path)
    assert await hass.config_entries.async_unload(entry.entry_id)
    hass.set_state(CoreState.running)
    hass.bus.async_fire(EVENT_HOMEASSISTANT_STARTED)
    satellite.connect()
    await _settle(hass)
    assert llama.preloads == []


@pytest.mark.parametrize("stage", ["prompt", "model"])
async def test_failure_is_only_logged(
    hass: HomeAssistant,
    llama: _FakeLlama,
    satellite: _Satellite,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    stage: str,
) -> None:
    entry = await _load(hass, tmp_path)
    if stage == "model":
        llama.error = RuntimeError("broken")
        satellite.connect()
        await _settle(hass)
    else:
        with patch(
            "custom_components.sayso.conversation.compile_llm_tools",
            side_effect=RuntimeError("broken"),
        ):
            satellite.connect()
            await _settle(hass)

    assert "could not preload the prompt" in caplog.text
    assert not [record for record in caplog.records if record.levelname == "ERROR"]
    assert entry.state is ConfigEntryState.LOADED

    await satellite.command(entry, "turn on the lights")
    assert len(llama.commands) == 1
