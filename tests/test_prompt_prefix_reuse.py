from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import AsyncMock, patch

import pytest
from freezegun.api import FrozenDateTimeFactory
from homeassistant.core import HomeAssistant

from custom_components.sayso import compact_prompt
from custom_components.sayso.client import ChatCompletionResult, LlamaCppClient
from custom_components.sayso.const import (
    CONF_PROMPT_FORMAT,
    PROMPT_FORMAT_COMPACT,
    PROMPT_FORMAT_COMPACT_AREA,
)
from tests.test_conversation import (
    _converse,
    _create_entry,
    assist_light,
    mock_llama_client,
)

_TRAINED_LINE = "The current time and date is 12:00 PM on Thursday January 01, 2026"
_NINE_FIFTY_SEVEN_PM = datetime(2026, 12, 23, 3, 57, tzinfo=timezone.utc)
_NINE_FIFTY_EIGHT_PM = datetime(2026, 12, 23, 3, 58, tzinfo=timezone.utc)


def test_trained_date_line_is_exact() -> None:
    assert compact_prompt.TRAINED_DATE_LINE == _TRAINED_LINE


@pytest.mark.parametrize(
    "prompt_format", [PROMPT_FORMAT_COMPACT, PROMPT_FORMAT_COMPACT_AREA]
)
async def test_minute_change_sends_identical_system_and_tools(
    hass: HomeAssistant,
    mock_llama_client: None,
    assist_light: None,
    freezer: FrozenDateTimeFactory,
    prompt_format: str,
) -> None:
    await hass.config.async_set_time_zone("America/Chicago")
    entry = await _create_entry(hass)
    hass.config_entries.async_update_entry(
        entry, options={**entry.options, CONF_PROMPT_FORMAT: prompt_format}
    )
    await hass.async_block_till_done()

    with patch.object(
        LlamaCppClient,
        "chat_completion",
        new=AsyncMock(
            return_value=ChatCompletionResult(
                content="The living room light is off.", tool_calls=[]
            )
        ),
    ) as mock_chat:
        for moment in (_NINE_FIFTY_SEVEN_PM, _NINE_FIFTY_EIGHT_PM):
            freezer.move_to(moment)
            await _converse(hass, entry, "Is the living room light on?")

    first, second = mock_chat.await_args_list
    assert first.args[0][0]["role"] == "system"
    assert first.args[0][0] == second.args[0][0]
    assert _TRAINED_LINE in first.args[0][0]["content"].splitlines()
    assert first.kwargs["tools"] == second.kwargs["tools"]
    assert "GetDateTime" in {tool["function"]["name"] for tool in first.kwargs["tools"]}
