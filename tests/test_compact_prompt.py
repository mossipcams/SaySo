from __future__ import annotations

import importlib
from datetime import datetime

from custom_components.sayso.area_context import AreaContext, render_area_context
from custom_components.sayso.compact_prompt import (
    current_date_line,
    plain_name,
    plain_tool_specs,
    plain_to_namespaced,
    render_area_system_prompt,
    render_system_prompt,
    strip_tool_namespaces,
)

_PERSONA = (
    "You are 'Al', a helpful AI Assistant that controls the devices in a house. "
    "Complete the following task as instructed with the information provided only."
)
_DATE = "The current time and date is 12:00 PM on Thursday January 01, 2026"
_HOME = {
    "entities": [
        {
            "name": "Kitchen Counter Lights",
            "domain": "light",
            "area": "Kitchen",
            "aliases": ["prep lights"],
            "state": "on",
            "attributes": {"brightness": 200, "friendly": "x"},
        },
        {"name": "Coffee Maker", "domain": "switch", "area": "Kitchen", "aliases": []},
        {
            "name": "Living Room Fan",
            "domain": "fan",
            "area": "Living Room",
            "aliases": ["ceiling fan", "the fan"],
        },
        {
            "name": "Hallway Light",
            "domain": "light",
            "area": None,
            "aliases": [],
            "attributes": {"brightness": 50},
        },
        {"name": "Welcome Back", "domain": "script", "area": None, "aliases": []},
    ]
}
_EXPECTED = "\n".join(
    [
        _PERSONA,
        "Devices:",
        "light.hallway_light 'Hallway Light' = unknown;50",
        "script.welcome_back 'Welcome Back' = unknown",
        "## Area: Kitchen",
        "light.kitchen_counter_lights 'Kitchen Counter Lights' = on;200",
        "light.kitchen_counter_lights 'prep lights' = on;200",
        "switch.coffee_maker 'Coffee Maker' = unknown;",
        "## Area: Living Room",
        "fan.living_room_fan 'Living Room Fan' = unknown;",
        "fan.living_room_fan 'ceiling fan' = unknown;",
        "fan.living_room_fan 'the fan' = unknown;",
        _DATE,
        "User instruction:",
    ]
)
_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "intent__HassTurnOn",
            "description": "Turn on a device.",
            "parameters": {"type": "object"},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "intent__HassLightSet",
            "description": "Set a light's state.",
            "parameters": {"type": "object"},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "GetLiveContext",
            "description": "Get live context.",
            "parameters": {"type": "object"},
        },
    },
]


def test_render_system_prompt_matches_trained_layout() -> None:
    assert render_system_prompt(_HOME, _DATE) == _EXPECTED


def test_render_system_prompt_empty_home_has_no_device_lines() -> None:
    assert render_system_prompt({"entities": []}, _DATE) == "\n".join(
        [_PERSONA, "Devices:", _DATE, "User instruction:"]
    )


def test_render_system_prompt_has_no_area_context_block() -> None:
    rendered = render_system_prompt(_HOME, _DATE)
    assert "Area context" not in rendered
    assert "also called" not in rendered


def test_render_area_system_prompt_appends_shared_area_block() -> None:
    context = AreaContext("Kitchen", "Kitchen", "satellite")
    assert render_area_system_prompt(_HOME, _DATE, context) == "\n".join(
        [_EXPECTED, render_area_context(context)]
    )


def test_current_date_line_uses_sentence_format() -> None:
    assert current_date_line(datetime(2026, 1, 1, 12, 0)) == _DATE
    assert current_date_line(datetime(2026, 1, 1, 9, 5)) == (
        "The current time and date is 09:05 AM on Thursday January 01, 2026"
    )


def test_plain_name_uses_text_after_last_separator() -> None:
    assert plain_name("intent__HassTurnOn") == "HassTurnOn"
    assert plain_name("GetLiveContext") == "GetLiveContext"
    assert plain_name("a__b__c") == "c"


def test_plain_tool_specs_sorted_and_strict() -> None:
    specs = plain_tool_specs(_TOOLS)
    assert [spec["function"]["name"] for spec in specs] == [
        "GetLiveContext",
        "HassLightSet",
        "HassTurnOn",
    ]
    assert specs[0] == {
        "type": "function",
        "function": {
            "name": "GetLiveContext",
            "description": "Get live context.",
            "parameters": {"type": "object"},
            "strict": True,
        },
    }


def test_plain_tool_specs_keeps_only_offered_fields() -> None:
    tool = {
        "type": "function",
        "function": {
            "name": "intent__HassTurnOn",
            "description": None,
            "parameters": {"type": "object"},
            "extra": 1,
        },
        "other": True,
    }
    assert plain_tool_specs([tool]) == [
        {
            "type": "function",
            "function": {
                "name": "HassTurnOn",
                "description": "",
                "parameters": {"type": "object"},
                "strict": True,
            },
        }
    ]


def test_plain_to_namespaced_mapping() -> None:
    mapping = plain_to_namespaced(_TOOLS)
    assert mapping == {
        "HassTurnOn": "intent__HassTurnOn",
        "HassLightSet": "intent__HassLightSet",
        "GetLiveContext": "GetLiveContext",
    }
    assert mapping.get("unknown_tool") is None


def test_strip_tool_namespaces() -> None:
    text = (
        "called intent__HassTurnOn on light.ceiling_lights and "
        "intent__HassLightSet; GetLiveContext stayed put"
    )
    assert strip_tool_namespaces(text, _TOOLS) == (
        "called HassTurnOn on light.ceiling_lights and "
        "HassLightSet; GetLiveContext stayed put"
    )


def test_strip_tool_namespaces_leaves_unoffered_names_untouched() -> None:
    text = "other__Tool is not offered"
    assert strip_tool_namespaces(text, _TOOLS) == text


def test_sayso_contract_reexport_importable_without_ha() -> None:
    contract = importlib.import_module("sayso_contract")
    assert contract.compact_prompt.render_system_prompt(_HOME, _DATE) == _EXPECTED
