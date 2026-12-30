from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from .grounding import (
    GENERIC,
    GroundingEntity,
    GroundingHome,
    _is_satellite,
    labels,
    mentioned_area,
    OWN_SPEAKER_TOOLS,
    own_speaker,
    tokens,
)
from .name_resolver import _distinctive, ask_speech

Call = tuple[str, dict[str, Any]]

_QUERY = frozenset({"GetLiveContext", "GetDateTime", "HassTimerStatus"})
_NO_DURATION = frozenset(
    {"HassPauseTimer", "HassUnpauseTimer", "HassCancelTimer", "HassTimerStatus"}
)
_TARGET_KEYS = ("name", "area", "floor", "domain", "device_class")
_POWER_DOMAINS = frozenset({"light", "switch", "fan", "media_player"})
_MEDIA_TOOLS = frozenset(
    {
        "HassMediaNext",
        "HassMediaPrevious",
        "HassMediaPause",
        "HassMediaUnpause",
        "HassMediaPlayerMute",
        "HassMediaPlayerUnmute",
    }
)
_QUESTION = re.compile(
    r"^(?:hey |so |okay |ok |and )?(?:is|are|was|were|did|do|does|has|what|what's|whats|"
    r"how|how's|hows|which|when's|when is|when did|when will|where|who|got the time)\b"
)
_POLITE = re.compile(r"\b(?:can|could|would|will) you\b|\bdo me a favou?r\b|\bhow about\b")
_COMPOUND = re.compile(r"\band\b|\bthen\b|,")
_ASIDE = re.compile(r"^\w+,\s+|,?\s+(?:please|thanks|thank you)[.!?]*$")
_UNMUTE = re.compile(r"\bunmute\b|\boff (?:of )?mute\b|\bun-mute\b|\bsound back\b")
_MUTE = re.compile(r"\bmute\b|\bsilence\b")
_RESUME = re.compile(
    r"\bresume\b|\bunpause\b|\bkeep playing\b|\bback up\b|\bcontinue\b|\bpick (?:it )?back up\b"
)
_RESTART = re.compile(r"\bstart\b.*\btimer\b.*\bagain\b")
_DURATION = re.compile(r"\b(?:hour|minute|second)s?\b")
_PAUSE = re.compile(r"\bpause\b")
_NEXT = re.compile(r"\bskip\b|\bnext\b")
_PREVIOUS = re.compile(
    r"\bprevious\b|\bgo back\b|\bback (?:a|one) (?:song|track)\b|\blast (?:song|track)\b"
)
_VOLUME = re.compile(r"\bvolume\b|\blouder\b|\bquieter\b|\bsound\b")
_UP = re.compile(r"\b(?:turn|crank|bump|bring|volume|sound)\b.*\bup\b|\blouder\b|\braise\b")
_DOWN = re.compile(r"\b(?:turn|bring|volume|sound)\b.*\bdown\b|\bquieter\b|\blower\b")
_ABSOLUTE = re.compile(r"\bto \d|\bpercent$")
_AMOUNT = re.compile(r"\bto\b|\bby\b|\bpercent\b")
_NUMBER = re.compile(r"\b(\d{1,3})\b")
_TIMER = re.compile(r"\btimers?\b")
_CLOCK = re.compile(
    r"\bwhat time is it\b|\bwhat time it is\b|\bgot the time\b|"
    r"\bwhat(?:'s| is) the (?:time|date|day)\b|\btoday's date\b|\bwhat day is it\b|"
    r"\bdate is (?:it )?today\b"
)
_HEAT = re.compile(r"\bheat\b|\bheating\b|\bthermostat\b|\btemperature\b|\bdegrees\b|\bin the house\b|\bac\b")
_LIGHTISH = re.compile(
    r"\blights?\b|\blamps?\b|\bbright\w*\b|\bdim\w*\b|\bpercent\b|\bvolume\b|\btimer\b|\bminutes?\b"
)
_COMMAND = re.compile(
    r"^(?:(?:hey|please|okay|ok|just|now|go ahead and|(?:can|could|would|will) you)\s+)*"
    r"(?:please\s+)?(turn|switch|shut|flip|cut|kill|set|make|put|get|bump|drop|change)\b"
)
_COMMAND_FILLER = frozenset(
    "can could would will you me my now hey okay ok just switch shut flip kill cut "
    "put set in here room go ahead and back again".split()
)
_OFF = re.compile(r"\boff\b")
_ON = re.compile(r"\bon\b")


@dataclass(frozen=True)
class Guarded:
    calls: list[Call]
    speech: str | None = None
    applied: tuple[str, ...] = ()
    options: tuple[GroundingEntity, ...] = ()


def _bare(name: str) -> str:
    return name.split("__")[-1]


def _entity(home: GroundingHome, name: Any) -> GroundingEntity | None:
    if not isinstance(name, str):
        return None
    needle = name.casefold().strip()
    found = [e for e in home.entities if needle in labels(e)]
    return found[0] if len(found) == 1 else None


def _known(home: GroundingHome, name: str) -> bool:
    needle = name.casefold().strip()
    return any(needle in labels(e) for e in home.entities)


def _words(entity: GroundingEntity) -> set[str]:
    return {t for label in labels(entity) for t in tokens(label.replace("_", " "))}


def _type_fits(entity: GroundingEntity, said: set[str]) -> bool:
    words = _words(entity)
    if said & {"lamp", "lamps", "light", "lights"}:
        return entity.domain == "light" or (
            entity.domain == "switch"
            and any("lamp" in w or "light" in w or w == "tree" for w in words)
        )
    if said & {"tv", "television", "speaker", "player", "media"}:
        return entity.domain == "media_player"
    if "fan" in said:
        return entity.domain == "fan" or "fan" in words
    return True


def _spoken_entity(utterance: str, home: GroundingHome) -> GroundingEntity | None:
    said = {re.sub(r"'s$", "", t) for t in tokens(utterance)} - GENERIC - {"room"}
    areas = {t for area in home.areas for t in tokens(area)}
    owners: dict[str, list[GroundingEntity]] = {}
    for entity in home.entities:
        if entity.domain not in _POWER_DOMAINS or _is_satellite(entity, home):
            continue
        for word in (_words(entity) - GENERIC - areas) & said:
            owners.setdefault(word, []).append(entity)
    unique = {o[0].entity_id: o[0] for o in owners.values() if len(o) == 1}
    if len(unique) != 1:
        return None
    entity = next(iter(unique.values()))
    return entity if _type_fits(entity, set(tokens(utterance))) else None


def _sole(home: GroundingHome, domain: str) -> GroundingEntity | None:
    found = [e for e in home.entities if e.domain == domain]
    return found[0] if len(found) == 1 else None


def _is_question(text: str) -> bool:
    return bool(_QUESTION.search(text)) and not _POLITE.search(text)


def _question_call(
    text: str, home: GroundingHome, args: dict[str, Any], full: dict[str, str]
) -> Call | None:
    if _TIMER.search(text):
        name = full.get("HassTimerStatus")
        return (name, {}) if name else None
    if _CLOCK.search(text):
        name = full.get("GetDateTime")
        return (name, {}) if name else None
    name = full.get("GetLiveContext")
    if name is None:
        return None
    target = _entity(home, args.get("name")) or _spoken_entity(text, home)
    if target is not None:
        return name, {"name": target.name}
    room = mentioned_area(text, home)
    return name, ({"area": room} if room else {})


def _opposite(bare: str, text: str) -> str | None:
    if bare in {"HassMediaPlayerMute", "HassMediaPlayerUnmute"}:
        if _UNMUTE.search(text):
            return "HassMediaPlayerUnmute"
        return "HassMediaPlayerMute" if _MUTE.search(text) else None
    if bare in _MEDIA_TOOLS:
        if _PREVIOUS.search(text):
            return "HassMediaPrevious"
        if _NEXT.search(text):
            return "HassMediaNext"
        if _RESUME.search(text):
            return "HassMediaUnpause"
        return "HassMediaPause" if _PAUSE.search(text) else None
    if bare in {"HassStartTimer", "HassPauseTimer", "HassUnpauseTimer"}:
        if not _TIMER.search(text) or _NUMBER.search(text):
            return None
        if _RESUME.search(text) or (
            _RESTART.search(text) and not _DURATION.search(text)
        ):
            return "HassUnpauseTimer"
        return "HassPauseTimer" if _PAUSE.search(text) else None
    if bare in {"HassTurnOn", "HassTurnOff"}:
        off, on = _OFF.search(text), _ON.search(text)
        if off and not on:
            return "HassTurnOff"
        if on and not off:
            return "HassTurnOn"
    return None


def _volume_call(
    bare: str, args: dict[str, Any], text: str, home: GroundingHome
) -> dict[str, Any] | None:
    if bare not in {"HassTurnOn", "HassTurnOff", "HassSetVolumeRelative"}:
        return None
    target = _entity(home, args.get("name"))
    if target is None or target.domain != "media_player":
        return None
    if _ON.search(text) or _OFF.search(text):
        return None
    up, down = _UP.search(text), _DOWN.search(text)
    if bool(up) == bool(down):
        return None
    number = _NUMBER.search(text)
    if _ABSOLUTE.search(text):
        return None
    if bare == "HassSetVolumeRelative" and not number:
        current = args.get("volume_step")
        if isinstance(current, int) and (current > 0) == bool(up):
            return None
    if number:
        step: Any = int(number[1]) if up else -int(number[1])
    else:
        step = "up" if up else "down"
    return {"name": target.name, "volume_step": step}


def _spoken_player(text: str, home: GroundingHome) -> GroundingEntity | None:
    own = own_speaker(text, home)
    if own is not None:
        return own
    room = mentioned_area(text, home)
    said = f" {text} "
    found = [
        e
        for e in home.entities
        if e.domain == "media_player"
        and not _is_satellite(e, home)
        and any(f" {' '.join(tokens(label))} " in said for label in labels(e))
        and (room is None or e.area is None or room.casefold() == e.area.casefold())
    ]
    return found[0] if len(found) == 1 else None


def _wrong_room(
    entity: GroundingEntity | None, text: str, home: GroundingHome
) -> str | None:
    room = mentioned_area(text, home)
    if entity is None or room is None or entity.area is None:
        return None
    if room.casefold() == entity.area.casefold():
        return None
    said = set(tokens(text))
    if set(tokens(room)) & _words(entity) or (_words(entity) - GENERIC) & said:
        return None
    return room


def _which_lamp(text: str, home: GroundingHome) -> tuple[GroundingEntity, ...]:
    said = tokens(text)
    if "lamp" not in said:
        return ()
    lamps = [
        e
        for e in home.entities
        if e.domain in {"light", "switch"} and "lamp" in " ".join(labels(e))
    ]
    areas = {t for area in home.areas for t in tokens(area)}
    if set(_distinctive(said, None, home)) - areas - _COMMAND_FILLER:
        return ()
    room = mentioned_area(text, home)
    if room is not None:
        lamps = [e for e in lamps if (e.area or "").casefold() == room.casefold()]
    return tuple(lamps) if len(lamps) > 1 else ()


def _phrase_calls(
    text: str, home: GroundingHome, full: dict[str, str]
) -> list[Call]:
    if _is_question(text):
        call = (
            _question_call(text, home, {}, full)
            if _CLOCK.search(text)
            or (_TIMER.search(text) and re.search(r"\bleft\b|\blong\b|\bmuch\b", text))
            else None
        )
        return [call] if call else []
    if _COMPOUND.search(text):
        return []
    command = _COMMAND.search(text)
    thermostat = _sole(home, "climate")
    number = _NUMBER.search(text)
    if (
        thermostat
        and number
        and 45 <= int(number[1]) <= 90
        and _HEAT.search(text)
        and not _LIGHTISH.search(text)
        and command
        and "HassClimateSetTemperature" in full
    ):
        args = {"name": thermostat.name, "temperature": int(number[1])}
        return [(full["HassClimateSetTemperature"], args)]
    relative = full.get("HassSetVolumeRelative")
    player = _spoken_player(text, home) if command and "volume" in text else None
    up, down = _UP.search(text), _DOWN.search(text)
    amount = number or _AMOUNT.search(text)
    if relative and player and not amount and bool(up) != bool(down):
        step = "up" if up else "down"
        return [(relative, {"name": player.name, "volume_step": step})]
    target = _spoken_entity(text, home)
    wanted = "HassTurnOff" if _OFF.search(text) else "HassTurnOn"
    if (
        target
        and wanted in full
        and bool(_OFF.search(text)) != bool(_ON.search(text))
        and command
        and command[1] in {"turn", "switch", "shut", "flip"}
        and not _NUMBER.search(text)
        and not re.search(r"\bdon't\b|\bnot\b|\bnever\b", text)
    ):
        return [(full[wanted], {"name": target.name})]
    return []


def guard_calls(
    calls: list[Call],
    utterance: str,
    home: GroundingHome,
    offered: Iterable[str],
) -> Guarded:
    full = {_bare(name): name for name in offered}
    text = " ".join(tokens(utterance.replace(",", " , "))) if utterance else ""
    raw = utterance.casefold()
    compound = bool(_COMPOUND.search(_ASIDE.sub("", raw)))
    if not calls:
        added = _phrase_calls(text if not compound else raw, home, full)
        return Guarded(added, applied=("phrase",) if added else ())
    if _is_question(text):
        bad = [c for c in calls if _bare(c[0]) not in _QUERY]
        broken = any(
            set(a) - ({"name", "area", "domain"} if _bare(n) != "GetDateTime" else set())
            for n, a in calls
            if _bare(n) in {"GetLiveContext", "GetDateTime"}
        )
        if bad or broken:
            call = _question_call(text, home, calls[0][1], full)
            if call is not None:
                return Guarded([call], applied=("question",))
    lamps = _which_lamp(text, home) if len(calls) == 1 else ()
    if lamps and _bare(calls[0][0]) not in _QUERY:
        return Guarded(list(calls), ask_speech(lamps), ("which_lamp",), lamps)

    out: list[Call] = []
    applied: list[str] = []
    for name, original in calls:
        args = dict(original)
        bare = _bare(name)
        if bare in _NO_DURATION:
            kept = {
                k: v
                for k, v in args.items()
                if k in {"name", "area"} or k.startswith("start_")
            }
            if kept != args:
                args, _ = kept, applied.append("extra_arguments")
        if bare == "GetLiveContext":
            entity = _entity(home, args.get("name"))
            domains = args.get("domain")
            domains = [domains] if isinstance(domains, str) else domains
            if entity is not None and domains and entity.domain not in domains:
                args["domain"] = entity.domain
                applied.append("query_domain")
        own = own_speaker(utterance, home) if bare in OWN_SPEAKER_TOOLS else None
        if own is not None and not compound:
            wanted = {k: v for k, v in args.items() if k not in _TARGET_KEYS}
            wanted["name"] = own.name
            if wanted != args:
                args = wanted
                applied.append("own_speaker")
        if not compound:
            swapped = _opposite(bare, text)
            if swapped and swapped != bare and swapped in full:
                bare, name = swapped, full[swapped]
                if "Timer" in bare:
                    args = {k: v for k, v in args.items() if k in {"name", "area"}}
                applied.append("opposite")
            volume = _volume_call(bare, args, text, home)
            if volume and "HassSetVolumeRelative" in full:
                changed = bare != "HassSetVolumeRelative" or args != volume
                bare, name, args = (
                    "HassSetVolumeRelative",
                    full["HassSetVolumeRelative"],
                    volume,
                )
                if changed:
                    applied.append("volume")
            if bare in {"HassLightSet", "HassFanSetSpeed"}:
                heat = _phrase_calls(text, home, full)
                if heat and _bare(heat[0][0]) == "HassClimateSetTemperature":
                    out.append(heat[0])
                    applied.append("temperature")
                    continue
        entity = _entity(home, args.get("name"))
        if bare in {"HassTurnOn", "HassTurnOff"}:
            if (
                isinstance(args.get("name"), str)
                and not compound
                and not _known(home, args["name"])
            ):
                spoken = _spoken_entity(text, home)
                if spoken is not None:
                    entity = spoken
                    args = {"name": spoken.name}
                    applied.append("name")
            domain = args.get("domain")
            listed = [domain] if isinstance(domain, str) else domain
            if (
                entity is not None
                and listed
                and entity.domain in _POWER_DOMAINS
                and entity.domain not in listed
                and _type_fits(entity, set(tokens(text)))
                and (_words(entity) - GENERIC) & set(tokens(text))
            ):
                args["domain"] = [entity.domain]
                applied.append("domain")
        if bare not in _QUERY and not compound and "Vacuum" not in bare:
            room = _wrong_room(entity, text, home)
            if room is not None:
                return Guarded(
                    [],
                    f"I can't find that in the {room}.",
                    (*applied, "wrong_room"),
                )
        out.append((name, args))
    return Guarded(out, applied=tuple(applied))
