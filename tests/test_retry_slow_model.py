from __future__ import annotations

from functools import partial
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from homeassistant.core import HomeAssistant

from custom_components.sayso import conversation as conversation_module
from custom_components.sayso.client import LlamaCppClient
from custom_components.sayso.exceptions import SaySoTimeoutError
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


async def _slow_failure(clock: dict[str, float], *args: Any, **kwargs: Any) -> Any:
    clock["now"] += 20.0
    raise SaySoTimeoutError("llama.cpp request timed out")


async def test_slow_second_failure_inside_window_does_not_continue(
    hass: HomeAssistant, mock_llama_client: None, monkeypatch: pytest.MonkeyPatch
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
        new=AsyncMock(side_effect=partial(_slow_failure, clock)),
    ):
        first = await _converse(
            hass, entry, "Turn on the light", conversation_id="retry-conv"
        )
        clock["now"] = 1_030.0
        second = await _converse(
            hass, entry, "Turn on the light", conversation_id="retry-conv"
        )

    assert first.continue_conversation is True
    assert second.continue_conversation is False


async def test_second_turn_starting_after_window_gets_own_retry(
    hass: HomeAssistant, mock_llama_client: None, monkeypatch: pytest.MonkeyPatch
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
        new=AsyncMock(side_effect=partial(_slow_failure, clock)),
    ):
        first = await _converse(
            hass, entry, "Turn on the light", conversation_id="retry-conv"
        )
        clock["now"] = 1_040.0
        second = await _converse(
            hass, entry, "Turn on the light", conversation_id="retry-conv"
        )

    assert first.continue_conversation is True
    assert second.continue_conversation is True
