from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

START_TIMER = "HassStartTimer"
TIMER_STATUS = "HassTimerStatus"
SET_TEMPERATURE = "HassClimateSetTemperature"
SET_VOLUME = "HassSetVolume"
LIGHT_SET = "HassLightSet"

HOUR_SECONDS = 3600


def success_speech(
    tool_name: str, args: Mapping[str, Any], data: Mapping[str, Any]
) -> str | None:
    suffix = tool_name.rsplit("__", 1)[-1]
    if suffix == START_TIMER:
        return _start_timer(args)
    if suffix == TIMER_STATUS:
        return _timer_status(args, data)
    if suffix == SET_TEMPERATURE:
        return _set_temperature(args, data)
    if suffix == SET_VOLUME:
        return _set_volume(args, data)
    if suffix == LIGHT_SET:
        return _set_brightness(args, data)
    return None


def _start_timer(args: Mapping[str, Any]) -> str | None:
    if args.get("conversation_command") is not None:
        return None
    hours = _component(args.get("hours"))
    minutes = _component(args.get("minutes"))
    seconds = _component(args.get("seconds"))
    if hours is None or minutes is None or seconds is None:
        return None
    duration = _duration(hours, minutes, seconds)
    if duration is None:
        return None
    name = _timer_name(args.get("name"))
    if name:
        return f"{_capitalise(name)} timer set for {duration}."
    return f"Timer set for {duration}."


def _timer_status(args: Mapping[str, Any], data: Mapping[str, Any]) -> str | None:
    slots = data.get("speech_slots")
    timers = slots.get("timers") if isinstance(slots, Mapping) else None
    if not isinstance(timers, list):
        return None
    if not timers:
        return _no_timers(args)
    if len(timers) == 1:
        return _timer_sentence(timers[0], single=True)
    lines = [_timer_sentence(timer, single=False) for timer in timers]
    if any(line is None for line in lines):
        return None
    return f"You have {len(timers)} timers. " + " ".join(lines)


def _no_timers(args: Mapping[str, Any]) -> str:
    name = _timer_name(args.get("name"))
    if name:
        return f"I couldn't find a {name} timer."
    area = args.get("area")
    if isinstance(area, str) and area.strip():
        return f"I couldn't find a timer in the {area.strip()}."
    return "You have no timers running."


def _timer_sentence(timer: Any, *, single: bool) -> str | None:
    if not isinstance(timer, Mapping):
        return None
    total = timer.get("total_seconds_left")
    if not _is_int(total):
        return None
    remaining = _remaining(total)
    if remaining is None:
        return None
    name = _timer_name(timer.get("name"))
    if timer.get("is_active") is False:
        return _paused_sentence(name, remaining, single=single)
    if name:
        return f"The {name} timer has {remaining} left."
    if single:
        return f"{remaining} left."
    return f"A timer has {remaining} left."


def _paused_sentence(name: str, remaining: str, *, single: bool) -> str:
    if name:
        return f"The {name} timer is paused with {remaining} left."
    if single:
        return f"The timer is paused with {remaining} left."
    return f"A timer is paused with {remaining} left."


def _set_temperature(args: Mapping[str, Any], data: Mapping[str, Any]) -> str | None:
    value = args.get("temperature")
    if not _targets_succeeded(data):
        return None
    if not _is_number(value) or not math.isfinite(value):
        return None
    return f"Set to {_temperature(value)}."


def _set_volume(args: Mapping[str, Any], data: Mapping[str, Any]) -> str | None:
    level = args.get("volume_level")
    if not _targets_succeeded(data):
        return None
    percent = _volume_percent(level)
    if percent is None:
        return None
    return f"Volume at {percent}."


def _volume_percent(value: Any) -> int | None:
    if _is_int(value):
        return value
    if isinstance(value, float) and math.isfinite(value) and 0.0 <= value <= 1.0:
        return round(value * 100)
    return None


def _set_brightness(args: Mapping[str, Any], data: Mapping[str, Any]) -> str | None:
    if args.get("color") is not None or args.get("temperature") is not None:
        return None
    brightness = args.get("brightness")
    if not _targets_succeeded(data) or not _is_int(brightness):
        return None
    return f"Brightness at {brightness} percent."


def _targets_succeeded(data: Mapping[str, Any]) -> bool:
    result = data.get("data")
    if not isinstance(result, Mapping):
        return False
    success = result.get("success")
    return isinstance(success, list) and bool(success) and not result.get("failed")


def _timer_name(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    name = value.strip()
    head, _, tail = name.rpartition(" ")
    if tail.casefold() == "timer":
        return head.strip()
    return name


def _remaining(total: int) -> str | None:
    if total <= 0:
        return None
    if total < HOUR_SECONDS:
        minutes, seconds = divmod(total, 60)
        return _duration(0, minutes, seconds)
    hours, minutes = divmod((total + 30) // 60, 60)
    return _duration(hours, minutes, 0)


def _duration(hours: int, minutes: int, seconds: int) -> str | None:
    parts = [
        _unit(count, singular, plural)
        for count, singular, plural in (
            (hours, "hour", "hours"),
            (minutes, "minute", "minutes"),
            (seconds, "second", "seconds"),
        )
        if count
    ]
    if not parts:
        return None
    if len(parts) == 1:
        return parts[0]
    return ", ".join(parts[:-1]) + f" and {parts[-1]}"


def _unit(count: int, singular: str, plural: str) -> str:
    return f"{count} {singular if count == 1 else plural}"


def _component(value: Any) -> int | None:
    if value is None:
        return 0
    if _is_int(value) and value >= 0:
        return value
    return None


def _temperature(value: float) -> str:
    rounded = round(float(value), 1)
    if rounded.is_integer():
        return str(int(rounded))
    return f"{rounded:.1f}"


def _capitalise(value: str) -> str:
    return value[:1].upper() + value[1:]


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)
