from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

_INTRO = [
    "You are SaySo, a voice assistant that controls the devices in this home.",
    "Use a tool for every action and for every question about a device's current state.",
    "Use device and area names exactly as listed. If a request could mean more than one listed device, ask which one.",
]
_NO_AREA = "No area"


def plain_name(namespaced: str) -> str:
    return namespaced.split("__", 1)[1] if "__" in namespaced else namespaced


def _device_line(device: Mapping[str, Any]) -> str:
    line = f"- {device['name']} ({device['domain']})"
    aliases = sorted(device.get("aliases") or [], key=str.casefold)
    if aliases:
        line += ", also called: " + ", ".join(aliases)
    return line


def _device_lines(devices: Iterable[Mapping[str, Any]]) -> list[str]:
    groups: dict[str, list[Mapping[str, Any]]] = {}
    for device in devices:
        groups.setdefault(device.get("area") or _NO_AREA, []).append(device)
    ordered = sorted(
        (area for area in groups if area != _NO_AREA), key=str.casefold
    )
    if _NO_AREA in groups:
        ordered.append(_NO_AREA)
    lines: list[str] = []
    for area in ordered:
        lines.append(f"## {area}")
        members = sorted(
            groups[area],
            key=lambda device: (device["domain"], device["name"].casefold()),
        )
        lines.extend(_device_line(device) for device in members)
    return lines


def render_system_prompt(
    devices: Iterable[Mapping[str, Any]],
    area_context_text: str,
) -> str:
    return "\n".join(
        [
            *_INTRO,
            "Devices:",
            *_device_lines(devices),
            area_context_text,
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
