from __future__ import annotations

import pytest

from custom_components.sayso.client import ChatCompletionResult, ToolCall
from tests import test_name_resolver_flow as flow

name_flow = flow.name_flow


def _call(**arguments) -> list[ToolCall]:
    return [ToolCall(id="call", name="HassTurnOn", arguments=arguments)]


async def test_repaired_call_is_what_home_assistant_runs(name_flow) -> None:
    turn = name_flow.make_turn("turn on the zorbo lamp")
    await name_flow.answer(turn, _call(name="Zorbo Lamp", domain=["light"]))

    name_flow.api.async_call_tool.assert_awaited_once()
    sent = name_flow.api.async_call_tool.await_args.args[0]
    assert sent.tool_args == {"name": "Zorbo Lamp", "domain": ["switch"]}
    assert flow._trace_metadata(turn)["guards"] == ["domain"]


async def test_clear_command_answered_with_text_still_runs(name_flow) -> None:
    turn = name_flow.make_turn("turn on the neighbor lamp")
    await name_flow.answer(
        turn, model=ChatCompletionResult(content="Did you mean the lamp?", tool_calls=[])
    )

    name_flow.api.async_call_tool.assert_awaited_once()
    sent = name_flow.api.async_call_tool.await_args.args[0]
    assert sent.tool_args == {"name": "Neighbor Lamp"}


async def test_vague_lamp_asks_and_the_answer_completes_it(name_flow) -> None:
    turn = name_flow.make_turn("turn on the lamp")
    result = await name_flow.answer(turn, _call(name="Neighbor Lamp"))

    name_flow.api.async_call_tool.assert_not_awaited()
    assert "Zorbo Lamp" in flow._speech(result)
    assert result.continue_conversation is True

    await name_flow.answer(name_flow.make_turn("the zorbo lamp"))
    name_flow.api.async_call_tool.assert_awaited_once()
    sent = name_flow.api.async_call_tool.await_args.args[0]
    assert sent.tool_args["name"] == "Zorbo Lamp"


async def test_other_room_is_refused_and_runs_nothing(name_flow) -> None:
    turn = name_flow.make_turn("turn on the bedroom fan")
    result = await name_flow.answer(turn, _call(name="Zorbo Lamp"))

    name_flow.api.async_call_tool.assert_not_awaited()
    assert flow._speech(result) == "I can't find that in the Bedroom."


@pytest.mark.parametrize("text", ["I like the neighbor lamp", "don't turn on the neighbor lamp"])
async def test_talk_stays_talk(name_flow, text) -> None:
    result = await name_flow.answer(name_flow.make_turn(text))

    name_flow.api.async_call_tool.assert_not_awaited()
    assert flow._speech(result) == "Hello."
