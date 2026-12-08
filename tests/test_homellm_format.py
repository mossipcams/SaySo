from __future__ import annotations

import importlib

from custom_components.sayso.area_context import AreaContext, render_area_context
from custom_components.sayso.homellm_format import (
    plain_name,
    plain_to_namespaced,
    plain_tool_specs,
    render_system_prompt,
    slug,
    strip_tool_namespaces,
)

_TIME = "12:00 PM on Thursday January 01, 2026"
_DEVICES = [
    {
        "name": "Thermostat",
        "domain": "climate",
        "area": "Living Room",
        "state": "heat",
        "attributes": {"temperature": 21},
    },
    {
        "name": "Living Room Lights",
        "aliases": ["Lamps", "Ceiling Lights"],
        "domain": "light",
        "area": None,
        "state": "on",
        "attributes": {"brightness": 200, "rgb_color": [255, 0, 0]},
    },
    {
        "name": "Ceiling Fan",
        "domain": "fan",
        "area": "Bedroom",
        "state": "off",
    },
    {
        "name": "Air Purifier",
        "domain": "fan",
        "area": "Living Room",
    },
]
_CONTEXT = render_area_context(AreaContext("Kitchen", None, "satellite"))
_EXPECTED_PROMPT = "\n".join(
    [
        "You are 'Al', a helpful AI Assistant that controls the devices in a house. "
        "Complete the following task as instructed with the information provided only.",
        "Devices:",
        "light.living_room_lights 'Living Room Lights' = on;[255, 0, 0];200",
        "light.living_room_lights 'Lamps' = on;[255, 0, 0];200",
        "light.living_room_lights 'Ceiling Lights' = on;[255, 0, 0];200",
        "## Area: Bedroom",
        "fan.ceiling_fan 'Ceiling Fan' = off;",
        "## Area: Living Room",
        "climate.thermostat 'Thermostat' = heat;21",
        "fan.air_purifier 'Air Purifier' = unknown;",
        f"The current time and date is {_TIME}",
        _CONTEXT,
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


def test_slug() -> None:
    assert slug("Living Room Lights") == "living_room_lights"
    assert slug("Air-Purifier!") == "air_purifier"


def test_render_system_prompt_byte_exact() -> None:
    rendered = render_system_prompt(_DEVICES, _TIME, _CONTEXT)
    assert rendered == _EXPECTED_PROMPT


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


def test_plain_to_namespaced_mapping() -> None:
    mapping = plain_to_namespaced(_TOOLS)
    assert mapping == {
        "HassTurnOn": "intent__HassTurnOn",
        "HassLightSet": "intent__HassLightSet",
        "GetLiveContext": "GetLiveContext",
    }
    assert mapping.get("unknown_tool") is None


def test_plain_name() -> None:
    assert plain_name("intent__HassTurnOn") == "HassTurnOn"
    assert plain_name("GetLiveContext") == "GetLiveContext"
    assert plain_name("a__b__c") == "b__c"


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
    assert (
        contract.homellm_format.render_system_prompt(_DEVICES, _TIME, _CONTEXT)
        == _EXPECTED_PROMPT
    )