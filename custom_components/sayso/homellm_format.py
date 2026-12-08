from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Any

_INTRO = (
    "You are 'Al', a helpful AI Assistant that controls the devices in a house. "
    "Complete the following task as instructed with the information provided only."
)
_SLUG_RE = re.compile(r"[^a-z0-9]+")
_ATTRIBUTE_KEYS = (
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


def slug(text: str) -> str:
    return _SLUG_RE.sub("_", text.casefold()).strip("_")


def plain_name(namespaced: str) -> str:
    return namespaced.split("__", 1)[1] if "__" in namespaced else namespaced


def _attributes(device: Mapping[str, Any]) -> list[str]:
    attributes = device.get("attributes") or {}
    return [
        str(attributes[key]) for key in _ATTRIBUTE_KEYS if key in attributes
    ]


def _rows(devices: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for device in sorted(
        devices, key=lambda item: (item["domain"], slug(item["name"]))
    ):
        name = device["name"]
        entity_id = f"{device['domain']}.{slug(name)}"
        state = device.get("state", "unknown")
        attributes = _attributes(device)
        area = device.get("area")
        for label in [name, *device.get("aliases", [])]:
            rows.append(
                {
                    "entity_id": entity_id,
                    "name": label,
                    "state": state,
                    "attributes": attributes,
                    "area": area,
                }
            )
    return rows


def _device_lines(devices: Iterable[Mapping[str, Any]]) -> list[str]:
    rows = _rows(devices)
    lines = [
        f"{row['entity_id']} '{row['name']}' = {row['state']}"
        + "".join(f";{attr}" for attr in row["attributes"])
        for row in rows
        if row["area"] is None
    ]
    current: str | None = None
    for row in sorted(
        (row for row in rows if row["area"] is not None),
        key=lambda row: row["area"],
    ):
        if row["area"] != current:
            lines.append(f"## Area: {row['area']}")
            current = row["area"]
        lines.append(
            f"{row['entity_id']} '{row['name']}' = {row['state']};"
            + ";".join(row["attributes"])
        )
    return lines


def render_system_prompt(
    devices: Iterable[Mapping[str, Any]],
    time_text: str,
    area_context_text: str,
) -> str:
    return "\n".join(
        [
            _INTRO,
            "Devices:",
            *_device_lines(devices),
            f"The current time and date is {time_text}",
            area_context_text,
            "User instruction:",
        ]
    )


def plain_tool_specs(tools: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    specs = [
        {
            "type": "function",
            "function": {
                "name": plain_name(tool["function"]["name"]),
                "description": tool["function"].get("description"),
                "parameters": tool["function"].get("parameters"),
                "strict": True,
            },
        }
        for tool in tools
    ]
    specs.sort(key=lambda spec: spec["function"]["name"])
    return specs


def plain_to_namespaced(tools: Iterable[Mapping[str, Any]]) -> dict[str, str]:
    return {
        plain_name(tool["function"]["name"]): tool["function"]["name"]
        for tool in tools
    }


def strip_tool_namespaces(
    text: str, tools: Iterable[Mapping[str, Any]]
) -> str:
    mapping = plain_to_namespaced(tools)
    for namespaced in sorted(mapping.values(), key=len, reverse=True):
        text = text.replace(namespaced, plain_name(namespaced))
    return text