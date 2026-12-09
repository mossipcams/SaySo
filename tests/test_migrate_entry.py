from __future__ import annotations

from homeassistant.core import HomeAssistant
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.sayso import async_migrate_entry
from custom_components.sayso.const import (
    BACKEND_EMBEDDED,
    BACKEND_EXTERNAL,
    CONF_BACKEND,
    CONF_MODEL,
    CONF_MODEL_PATH,
    CONF_N_CTX,
    CONF_PROMPT_FORMAT,
    DEFAULT_MODEL_FILENAME,
    LEGACY_DEFAULT_MODEL_FILENAME,
    PROMPT_FORMAT_COMPACT,
    PROMPT_FORMAT_SAYSO,
    effective_prompt_format,
)
from custom_components.sayso.model_store import models_dir


def _entry(
    hass: HomeAssistant, *, version: int = 1, minor_version: int = 1, options: dict
) -> MockConfigEntry:
    entry = MockConfigEntry(
        domain="sayso",
        version=version,
        minor_version=minor_version,
        data={CONF_BACKEND: BACKEND_EMBEDDED},
        options=options,
    )
    entry.add_to_hass(hass)
    return entry


async def test_migrates_legacy_model_path_in_catalog(hass: HomeAssistant) -> None:
    legacy_path = str(models_dir(hass) / DEFAULT_MODEL_FILENAME)
    entry = _entry(
        hass, options={CONF_MODEL_PATH: legacy_path}
    )

    assert await async_migrate_entry(hass, entry) is True

    assert entry.minor_version == 3
    assert entry.options[CONF_MODEL] == DEFAULT_MODEL_FILENAME
    assert entry.options[CONF_MODEL_PATH] == ""


async def test_migrates_legacy_absolute_model_path(hass: HomeAssistant) -> None:
    legacy_path = "/abs/models/custom.gguf"
    entry = _entry(hass, options={CONF_MODEL_PATH: legacy_path})

    assert await async_migrate_entry(hass, entry) is True

    assert entry.minor_version == 3
    assert entry.options[CONF_MODEL] == legacy_path
    assert entry.options[CONF_MODEL_PATH] == ""


async def test_minor_version_two_options_untouched(hass: HomeAssistant) -> None:
    options = {CONF_MODEL: DEFAULT_MODEL_FILENAME}
    entry = _entry(hass, minor_version=2, options=options)

    assert await async_migrate_entry(hass, entry) is True

    assert entry.minor_version == 3
    assert dict(entry.options) == options


async def test_upgraded_default_model_moves_to_v20_compact(hass: HomeAssistant) -> None:
    entry = _entry(
        hass,
        minor_version=2,
        options={
            CONF_MODEL: LEGACY_DEFAULT_MODEL_FILENAME,
            CONF_PROMPT_FORMAT: PROMPT_FORMAT_SAYSO,
            CONF_N_CTX: 4096,
        },
    )

    assert await async_migrate_entry(hass, entry) is True

    assert entry.minor_version == 3
    assert entry.options[CONF_MODEL] == DEFAULT_MODEL_FILENAME
    assert entry.options[CONF_PROMPT_FORMAT] == PROMPT_FORMAT_COMPACT
    assert entry.options[CONF_N_CTX] == 4096
    assert effective_prompt_format(entry.options) == PROMPT_FORMAT_COMPACT


async def test_explicit_older_model_keeps_sayso(hass: HomeAssistant) -> None:
    entry = _entry(
        hass,
        minor_version=2,
        options={CONF_MODEL: "SaySo-LFM-v7-F16.gguf", CONF_PROMPT_FORMAT: PROMPT_FORMAT_SAYSO},
    )

    assert await async_migrate_entry(hass, entry) is True

    assert entry.minor_version == 3
    assert entry.options[CONF_MODEL] == "SaySo-LFM-v7-F16.gguf"
    assert entry.options[CONF_PROMPT_FORMAT] == PROMPT_FORMAT_SAYSO
    assert effective_prompt_format(entry.options) == PROMPT_FORMAT_SAYSO


async def test_explicit_v11_f16_model_keeps_sayso(hass: HomeAssistant) -> None:
    entry = _entry(
        hass,
        minor_version=2,
        options={CONF_MODEL: "SaySo-LFM-v11-F16.gguf", CONF_PROMPT_FORMAT: PROMPT_FORMAT_SAYSO},
    )

    assert await async_migrate_entry(hass, entry) is True

    assert entry.options[CONF_MODEL] == "SaySo-LFM-v11-F16.gguf"
    assert effective_prompt_format(entry.options) == PROMPT_FORMAT_SAYSO


async def test_v11_q4_choice_is_not_moved_after_upgrade(hass: HomeAssistant) -> None:
    options = {CONF_MODEL: LEGACY_DEFAULT_MODEL_FILENAME, CONF_PROMPT_FORMAT: PROMPT_FORMAT_SAYSO}
    entry = _entry(hass, minor_version=3, options=options)

    assert await async_migrate_entry(hass, entry) is True

    assert entry.minor_version == 3
    assert dict(entry.options) == options


async def test_external_model_named_like_legacy_default_is_untouched(
    hass: HomeAssistant,
) -> None:
    options = {CONF_MODEL: LEGACY_DEFAULT_MODEL_FILENAME, CONF_PROMPT_FORMAT: PROMPT_FORMAT_SAYSO}
    entry = MockConfigEntry(
        domain="sayso",
        version=1,
        minor_version=2,
        data={CONF_BACKEND: BACKEND_EXTERNAL},
        options=options,
    )
    entry.add_to_hass(hass)

    assert await async_migrate_entry(hass, entry) is True

    assert dict(entry.options) == options


async def test_future_version_fails_migration(hass: HomeAssistant) -> None:
    entry = _entry(hass, version=2, minor_version=1, options={})

    assert await async_migrate_entry(hass, entry) is False
