from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from datetime import datetime
from typing import Any

from .area_context import AreaContext, render_area_context

_PERSONA = (
    "You are 'Al', a helpful AI Assistant that controls the devices in a house. "
    "Complete the following task as instructed with the information provided only."
)
_DEVICES_HEADER = "Devices:"
_AREA_HEADER = "Area"
_USER_INSTRUCTION = "User instruction:"
TRAINED_DATE_LINE = "The current time and date is 12:00 PM on Thursday January 01, 2026"
_EXTRA_ATTRIBUTES = (
    "rgb_color",
    "brightness",
    "temperature",
    "humidity",
    "fan_mode",
    "media_title",
    "volume_level",
    "item",
    "wind_speed",
)


def current_date_line(moment: datetime) -> str:
    return moment.strftime("The current time and date is %I:%M %p on %A %B %d, %Y")


def _slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.casefold()).strip("_")


def _devices(home: Mapping[str, Any]) -> list[dict[str, Any]]:
    entities = sorted(
        home.get("entities") or [],
        key=lambda entity: (entity["domain"], _slugify(entity["name"])),
    )
    devices: list[dict[str, Any]] = []
    for entity in entities:
        entity_id = f"{entity['domain']}.{_slugify(entity['name'])}"
        source = entity.get("attributes") or {}
        device = {
            "entity_id": entity_id,
            "state": entity.get("state") or "unknown",
            "attributes": [
                str(source[key])
                for key in _EXTRA_ATTRIBUTES
                if source.get(key) is not None
            ],
            "area": entity.get("area") or None,
        }
        for name in [entity["name"], *(entity.get("aliases") or [])]:
            devices.append({**device, "name": name})
    return devices


def _no_area_line(device: Mapping[str, Any]) -> str:
    attributes = "".join(f";{value}" for value in device["attributes"])
    return f"{device['entity_id']} '{device['name']}' = {device['state']}{attributes}"


def _area_line(device: Mapping[str, Any]) -> str:
    attributes = ";".join(device["attributes"])
    return f"{device['entity_id']} '{device['name']}' = {device['state']};{attributes}"


def render_system_prompt(home: Mapping[str, Any], date_line: str) -> str:
    devices = _devices(home)
    lines = [_PERSONA, _DEVICES_HEADER]
    lines.extend(_no_area_line(d) for d in devices if d["area"] is None)
    area_devices = sorted(
        (d for d in devices if d["area"] is not None), key=lambda d: d["area"]
    )
    current_area: str | None = None
    for device in area_devices:
        if device["area"] != current_area:
            current_area = device["area"]
            lines.append(f"## {_AREA_HEADER}: {current_area}")
        lines.append(_area_line(device))
    lines.append(date_line)
    lines.append(_USER_INSTRUCTION)
    return "\n".join(lines)


def render_area_system_prompt(
    home: Mapping[str, Any], date_line: str, context: AreaContext
) -> str:
    return "\n".join([render_system_prompt(home, date_line), render_area_context(context)])


def plain_name(name: str) -> str:
    return name.rsplit("__", 1)[-1]


def plain_tool_specs(tools: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    ordered = sorted(tools, key=lambda tool: plain_name(tool["function"]["name"]))
    return [
        {
            "type": "function",
            "function": {
                "name": plain_name(tool["function"]["name"]),
                "description": tool["function"].get("description") or "",
                "parameters": tool["function"]["parameters"],
                "strict": True,
            },
        }
        for tool in ordered
    ]


def plain_to_namespaced(tools: Iterable[Mapping[str, Any]]) -> dict[str, str]:
    return {
        plain_name(tool["function"]["name"]): tool["function"]["name"]
        for tool in tools
    }


def strip_tool_namespaces(text: str, tools: Iterable[Mapping[str, Any]]) -> str:
    mapping = plain_to_namespaced(tools)
    for namespaced in sorted(mapping.values(), key=len, reverse=True):
        text = text.replace(namespaced, plain_name(namespaced))
    return text
