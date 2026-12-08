from __future__ import annotations

import importlib

from custom_components.sayso.area_context import AreaContext, render_area_context
from custom_components.sayso.compact_prompt import (
    plain_name,
    plain_to_namespaced,
    plain_tool_specs,
    render_system_prompt,
    strip_tool_namespaces,
)

_INTRO = "\n".join(
    [
        "You are SaySo, a voice assistant that controls the devices in this home.",
        "Use a tool for every action and for every question about a device's current state.",
        "Use device and area names exactly as listed. If a request could mean more than one listed device, ask which one.",
    ]
)
_CONTEXT = render_area_context(AreaContext("Kitchen", "Kitchen", "satellite"))
_HANDOFF_DEVICES = [
    {"name": "Coffee Maker", "aliases": [], "domain": "switch", "area": "Kitchen"},
    {
        "name": "Kitchen Counter Lights",
        "aliases": [],
        "domain": "light",
        "area": "Kitchen",
    },
    {
        "name": "Living Room Fan",
        "aliases": ["the fan", "ceiling fan"],
        "domain": "fan",
        "area": "Living Room",
    },
    {"name": "Hallway Light", "aliases": [], "domain": "light", "area": None},
]
_HANDOFF_EXPECTED = "\n".join(
    [
        _INTRO,
        "Devices:",
        "## Kitchen",
        "- Kitchen Counter Lights (light)",
        "- Coffee Maker (switch)",
        "## Living Room",
        "- Living Room Fan (fan), also called: ceiling fan, the fan",
        "## No area",
        "- Hallway Light (light)",
        "Area context:",
        "satellite_area: Kitchen",
        "target_area: Kitchen",
        "target_area_source: satellite",
    ]
)
_FIXTURE_DEVICES = [
    {"name": "Living Room Fan", "aliases": [], "domain": "fan", "area": "Living Room"},
    {
        "name": "Jamie's Bedside Lamp",
        "aliases": ["Jamie's lamp", "Bedside lamp"],
        "domain": "light",
        "area": "bedroom",
    },
    {"name": "Ceiling Fan", "aliases": [], "domain": "fan", "area": "bedroom"},
    {"name": "Hallway Light", "aliases": [], "domain": "light", "area": None},
    {"name": "lamp b", "aliases": [], "domain": "light", "area": "Living Room"},
    {"name": "Lamp A", "aliases": [], "domain": "light", "area": "Living Room"},
]
_FIXTURE_EXPECTED = "\n".join(
    [
        _INTRO,
        "Devices:",
        "## bedroom",
        "- Ceiling Fan (fan)",
        "- Jamie's Bedside Lamp (light), also called: Bedside lamp, Jamie's lamp",
        "## Living Room",
        "- Living Room Fan (fan)",
        "- Lamp A (light)",
        "- lamp b (light)",
        "## No area",
        "- Hallway Light (light)",
        "Area context:",
        "satellite_area: Kitchen",
        "target_area: none",
        "target_area_source: multiple",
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


def test_render_system_prompt_handoff_example() -> None:
    assert render_system_prompt(_HANDOFF_DEVICES, _CONTEXT) == _HANDOFF_EXPECTED


def test_render_system_prompt_sorts_areas_domains_names_and_aliases() -> None:
    rendered = render_system_prompt(
        _FIXTURE_DEVICES, render_area_context(AreaContext("Kitchen", None, "multiple"))
    )
    assert rendered == _FIXTURE_EXPECTED


def test_render_system_prompt_omits_no_area_heading_when_all_assigned() -> None:
    devices = [
        {"name": "Desk Lamp", "aliases": [], "domain": "light", "area": "Office"}
    ]
    rendered = render_system_prompt(devices, _CONTEXT)
    assert "## No area" not in rendered
    assert "## Office\n- Desk Lamp (light)\nArea context:" in rendered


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
        contract.compact_prompt.render_system_prompt(_HANDOFF_DEVICES, _CONTEXT)
        == _HANDOFF_EXPECTED
    )
