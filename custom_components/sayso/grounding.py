from __future__ import annotations

import difflib
import re
from dataclasses import dataclass

from .const import (
    DOMAIN_PLURALS,
    ERROR_AREA_HAS_NO_DOMAIN,
    ERROR_CHOOSE,
    ERROR_DID_YOU_MEAN,
    ERROR_NOT_UNDERSTOOD,
)

_TOKEN_RE = re.compile(r"[a-z0-9']+")

GENERIC = {
    "the",
    "tv",
    "light",
    "lights",
    "lamp",
    "switch",
    "plug",
    "fan",
    "speaker",
    "volume",
}

NOUN = {
    "light": "light",
    "lights": "light",
    "lamp": "light",
    "lamps": "light",
    "tv": "media_player",
    "fan": "fan",
    "volume": "media_player",
}

_ALWAYS_GROUNDED = {"GetLiveContext", "GetDateTime"}

OWN_SPEAKER_TOOLS = frozenset({"HassSetVolume", "HassSetVolumeRelative"})
_OWN_SPEAKER = re.compile(
    r"\byour volume\b|\b(?:turn|bring) yourself (?:up|down)\b|"
    r"(?:\bthe|\bturn|\bset) speaker(?: volume)?\b"
)

_KIND_GARAGE_GATE_DOOR = frozenset({"garage", "gate", "door"})
_KIND_WINDOW_TREATMENTS = frozenset({"blind", "shade", "curtain", "shutter"})
_KIND_TV = frozenset({"tv", "receiver", "projector"})
_KIND_SPEAKER = frozenset({"speaker", "receiver"})
_NON_DEVICE_DOMAINS = frozenset({"todo", "calendar"})
_WHOLE_HOME_DOMAINS = frozenset({"vacuum", "lawn_mower"})
_GENERIC_TOOL_BASENAMES = frozenset(
    {"HassTurnOn", "HassTurnOff", "HassSetPosition", "HassStopMoving"}
)
_SWITCH_VERB_PREV = frozenset(
    {"please", "and", "then", "to", "you", "just", "can", "could"}
)
_SWITCH_NOUN_BEFORE = frozenset({"the", "a", "my", "our", "this", "that"})

_TYPE_MAP: dict[str, tuple[tuple[str, frozenset[str] | None], ...]] = {}
for _w in (
    "light",
    "lights",
    "lamp",
    "lamps",
    "bulb",
    "bulbs",
    "chandelier",
    "lighting",
):
    _TYPE_MAP[_w] = (("light", None),)
for _w in (
    "switch",
    "switches",
    "plug",
    "plugs",
    "outlet",
    "outlets",
    "socket",
    "sockets",
):
    _TYPE_MAP[_w] = (("switch", None),)
for _w in ("fan", "fans"):
    _TYPE_MAP[_w] = (("fan", None),)
for _w in ("lock", "locks", "deadbolt", "deadbolts"):
    _TYPE_MAP[_w] = (("lock", None),)
for _w in ("cover", "covers"):
    _TYPE_MAP[_w] = (("cover", None),)
for _w in (
    "blind",
    "blinds",
    "shade",
    "shades",
    "curtain",
    "curtains",
    "drape",
    "drapes",
    "shutter",
    "shutters",
):
    _TYPE_MAP[_w] = (("cover", _KIND_WINDOW_TREATMENTS),)
for _w in ("window", "windows"):
    _TYPE_MAP[_w] = (("cover", frozenset({"window"})),)
for _w in ("awning", "awnings"):
    _TYPE_MAP[_w] = (("cover", frozenset({"awning"})),)
for _w in ("gate", "gates"):
    _TYPE_MAP[_w] = (("cover", frozenset({"gate"})),)
for _w in ("door", "doors"):
    _TYPE_MAP[_w] = (("cover", _KIND_GARAGE_GATE_DOOR),)
for _w in ("garage", "garages"):
    _TYPE_MAP[_w] = (("cover", frozenset({"garage"})),)
_TYPE_MAP["garage door"] = (("cover", frozenset({"garage"})),)
_TYPE_MAP["garage doors"] = (("cover", frozenset({"garage"})),)
_TYPE_MAP["damper"] = (("cover", frozenset({"damper"})),)
for _w in ("vacuum", "vacuums"):
    _TYPE_MAP[_w] = (("vacuum", None),)
for _w in ("climate", "thermostat", "thermostats", "ac", "temperature", "heating"):
    _TYPE_MAP[_w] = (("climate", None),)
_TYPE_MAP["air conditioner"] = (("climate", None),)
_TYPE_MAP["water heater"] = (("water_heater", None),)
for _w in ("heater", "heaters"):
    _TYPE_MAP[_w] = (("climate", None), ("water_heater", None))
for _w in ("tv", "tvs", "television", "televisions", "telly"):
    _TYPE_MAP[_w] = (("media_player", _KIND_TV),)
for _w in ("speaker", "speakers"):
    _TYPE_MAP[_w] = (("media_player", _KIND_SPEAKER),)
for _w in ("radio", "stereo", "music", "volume", "media", "player", "players"):
    _TYPE_MAP[_w] = (("media_player", None),)
for _w in ("valve", "valves"):
    _TYPE_MAP[_w] = (("valve", None),)
for _w in ("humidifier", "humidifiers"):
    _TYPE_MAP[_w] = (("humidifier", None),)
for _w in ("mower", "mowers", "lawnmower", "lawnmowers"):
    _TYPE_MAP[_w] = (("lawn_mower", None),)
_TYPE_MAP["lawn mower"] = (("lawn_mower", None),)
for _w in ("scene", "scenes"):
    _TYPE_MAP[_w] = (("scene", None),)
for _w in ("button", "buttons"):
    _TYPE_MAP[_w] = (("button", None),)
for _w in (
    "timer",
    "timers",
    "alarm",
    "alarms",
    "list",
    "lists",
    "oven",
    "ovens",
    "stove",
    "stoves",
    "microwave",
    "microwaves",
    "fridge",
    "fridges",
    "freezer",
    "freezers",
    "dishwasher",
    "dishwashers",
    "washer",
    "washers",
    "dryer",
    "dryers",
    "kettle",
    "kettles",
    "camera",
    "cameras",
    "doorbell",
    "doorbells",
    "printer",
    "printers",
    "phone",
    "phones",
    "computer",
    "computers",
):
    _TYPE_MAP[_w] = ()
_TYPE_MAP["washing machine"] = ()
_TYPE_MAP["washing machines"] = ()
_TYPE_MAP["coffee maker"] = ()
_TYPE_MAP["coffee makers"] = ()

_TYPE_KEYS_SORTED = sorted(
    _TYPE_MAP.keys(),
    key=lambda k: (len(k.split()), len(k)),
    reverse=True,
)

_TOOL_DOMAIN = {
    "HassSetPosition": "cover",
    "HassStopMoving": "cover",
    "HassClimateSetTemperature": "climate",
    "HassFanSetSpeed": "fan",
    "HassLightSet": "light",
    "HassMediaPause": "media_player",
    "HassMediaUnpause": "media_player",
    "HassMediaNext": "media_player",
    "HassMediaPrevious": "media_player",
    "HassMediaPlayerMute": "media_player",
    "HassMediaPlayerUnmute": "media_player",
    "HassMediaSearchAndPlay": "media_player",
    "HassSetVolume": "media_player",
    "HassSetVolumeRelative": "media_player",
    "HassVacuumCleanArea": "vacuum",
    "HassVacuumStart": "vacuum",
    "HassVacuumReturnToBase": "vacuum",
    "HassHumidifierMode": "humidifier",
    "HassHumidifierSetpoint": "humidifier",
    "HassLawnMowerDock": "lawn_mower",
    "HassLawnMowerStartMowing": "lawn_mower",
    "HassListAddItem": "todo",
    "HassListCompleteItem": "todo",
    "HassListRemoveItem": "todo",
    "get_items": "todo",
    "get_events": "calendar",
    "play_media": "media_player",
    "search_media": "media_player",
}


@dataclass(frozen=True)
class GroundingEntity:
    entity_id: str
    name: str
    aliases: tuple[str, ...]
    domain: str
    area: str | None
    device_id: str | None
    device_class: str | None = None


@dataclass(frozen=True)
class GroundingHome:
    entities: tuple[GroundingEntity, ...]
    areas: dict[str, tuple[str, ...]]
    satellite_area: str | None
    satellite_device_id: str | None


@dataclass(frozen=True)
class Clarification:
    speech: str
    options: tuple[GroundingEntity, ...]


def tokens(s: str) -> list[str]:
    return _TOKEN_RE.findall(s.casefold())


def labels(entity: GroundingEntity) -> set[str]:
    values = [entity.name, *entity.aliases]
    return {v.casefold().strip() for v in values}


def word_ratio(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a, b).ratio()


def support(label: str, utterance: str, generic_only: float = 1.0) -> float:
    ut = tokens(utterance)
    d = [t for t in tokens(label) if t not in GENERIC]
    u = [t for t in ut if t not in GENERIC and t not in NOUN] or [""]
    if not d:
        return generic_only if any(t in ut for t in tokens(label)) else 0.0
    scores = []
    for t in d:
        best = max(
            (r for r in (word_ratio(t, x) for x in u) if r >= 0.6),
            default=0.0,
        )
        scores.append(best)
    return sum(scores) / len(scores)


def mentioned_area(utterance: str, home: GroundingHome) -> str | None:
    ut = tokens(utterance)
    best: tuple[int, str] | None = None
    for area, aliases in home.areas.items():
        for w in (area.casefold(), *(a.casefold() for a in aliases)):
            ws = [p for p in re.split(r"[^a-z0-9']+", w) if p]
            if not ws:
                continue
            n = len(ws)
            for i, tok in enumerate(ut):
                if ut[i : i + n] == ws and (best is None or n > best[0]):
                    best = (n, area)
    return best[1] if best else None


def _phrase_in_utterance(phrase: str, ut_tokens: list[str]) -> bool:
    ws = [p for p in re.split(r"[^a-z0-9']+", phrase.casefold()) if p]
    if not ws:
        return False
    n = len(ws)
    for i in range(len(ut_tokens) - n + 1):
        if ut_tokens[i : i + n] == ws:
            return True
    return False


def _area_uttered(area: str, utterance: str, home: GroundingHome) -> bool:
    if (
        home.satellite_area is not None
        and area.casefold() == home.satellite_area.casefold()
    ):
        return True
    ut = tokens(utterance)
    names = [area.casefold(), *(a.casefold() for a in home.areas.get(area, ()))]
    return any(_phrase_in_utterance(w, ut) for w in names)


def drop_unspoken_area(
    tool_name: str, args: dict, utterance: str, home: GroundingHome
) -> dict:
    name = args.get("name")
    area = args.get("area")
    if not isinstance(name, str) or not isinstance(area, str):
        return args
    needle = name.casefold().strip()
    matches = [e for e in home.entities if needle in labels(e)]
    if len(matches) != 1:
        return args
    entity = matches[0]
    if entity.area is not None and area.casefold() == entity.area.casefold():
        return args
    ut = tokens(utterance)
    names = [area.casefold(), *(a.casefold() for a in home.areas.get(area, ()))]
    if any(_phrase_in_utterance(w, ut) for w in names):
        return args
    return {k: v for k, v in args.items() if k != "area"}


def call_domain(tool_name: str, args: dict) -> str | None:
    prefix = tool_name.split("__")[0] if "__" in tool_name else "intent"
    if prefix != "intent":
        return prefix
    domain = args.get("domain")
    if isinstance(domain, list):
        if len(domain) == 1 and isinstance(domain[0], str):
            return domain[0]
        return None
    if isinstance(domain, str):
        return domain
    return None


def _matches_dom(entity: GroundingEntity, dom: str | None) -> bool:
    if dom is None or entity.domain == dom:
        return True
    name = entity.name.casefold()
    return (
        dom == "light"
        and entity.domain == "switch"
        and ("lamp" in name or "light" in name)
    )


def _pool(utterance: str, home: GroundingHome, dom: str | None, room: str | None):
    pool = [e for e in home.entities if _matches_dom(e, dom)]
    if home.satellite_device_id is not None:
        pool = [e for e in pool if e.device_id != home.satellite_device_id]
    if room is not None:
        room_cf = room.casefold()
        pool = [e for e in pool if (e.area or "").casefold() == room_cf]
    return pool


def _phrase_score(label: str, utterance: str) -> float:
    ut = tokens(utterance)
    d = " ".join(t for t in tokens(label) if t not in GENERIC)
    if not d:
        return 0.0
    n = len(d.split())
    best = 0.0
    for i, tok in enumerate(ut):
        if tok not in NOUN:
            continue
        for k in (n, n + 1):
            if i - k < 0:
                continue
            w = " ".join(ut[i - k : i])
            if not w[:1] or w[:1] != d[:1]:
                continue
            r = word_ratio(d, w)
            best = max(best, r)
    return best


def _score(entity: GroundingEntity, utterance: str, home: GroundingHome, room):
    base = 0.0
    for l in labels(entity):
        s = max(support(l, utterance, generic_only=0.3), _phrase_score(l, utterance))
        base = max(base, s)
    if (
        room is None
        and home.satellite_area is not None
        and entity.area == home.satellite_area
    ):
        base += 0.2
    return base


def _area_noun_match(
    entity: GroundingEntity, utterance: str, home: GroundingHome
) -> bool:
    if entity.area is None:
        return False
    room = mentioned_area(utterance, home)
    if room is None or room.casefold() != entity.area.casefold():
        return False
    nouns = [NOUN[t] for t in tokens(utterance) if t in NOUN]
    name_cf = entity.name.casefold()
    for nd in nouns:
        if nd == entity.domain:
            return True
        if (
            nd == "light"
            and entity.domain == "switch"
            and ("lamp" in name_cf or "light" in name_cf)
        ):
            return True
    return False


def _unique_word_spoken(
    entity: GroundingEntity, utterance: str, home: GroundingHome
) -> bool:
    if entity.domain in {"lock", "cover"}:
        return False
    areas = {t for area in home.areas for t in tokens(area)}
    words = {t for label in labels(entity) for t in tokens(label)}
    others = {
        t
        for other in home.entities
        if other.entity_id != entity.entity_id
        for label in labels(other)
        for t in tokens(label)
    }
    unique = {t for t in words - GENERIC - areas - others if len(t) > 3}
    return bool(unique & set(tokens(utterance)))


def _grounded_by_words(
    tool_name: str, args: dict, utterance: str, home: GroundingHome
) -> bool:
    bare = tool_name.split("__")[-1]
    if bare in _ALWAYS_GROUNDED or "Timer" in bare:
        return True
    name = args.get("name")
    if isinstance(name, str):
        needle = name.casefold().strip()
        matches = [e for e in home.entities if needle in labels(e)]
        if matches:
            first = matches[0]
            if max(support(l, utterance) for l in labels(first)) >= 0.5:
                return True
            if _unique_word_spoken(first, utterance, home):
                return True
            return _area_noun_match(first, utterance, home)
        for area_name, aliases in home.areas.items():
            names = {
                area_name.casefold().strip(),
                *(a.casefold().strip() for a in aliases),
            }
            if needle in names:
                return _area_uttered(area_name, utterance, home)
        return False
    area = args.get("area")
    if isinstance(area, str):
        return _area_uttered(area, utterance, home)
    return True


def _is_switch_verb(ut: list[str], i: int) -> bool:
    if ut[i] != "switch":
        return False
    n = len(ut)
    if i == 0:
        return True
    if ut[i - 1] in _SWITCH_VERB_PREV:
        return True
    if i + 1 < n and ut[i + 1] in ("on", "off"):
        if ut[i - 1] not in _SWITCH_NOUN_BEFORE:
            return True
    if i + 1 < n and ut[i + 1] in _SWITCH_NOUN_BEFORE:
        k = i + 2
        while k < n and ut[k] not in ("on", "off"):
            k += 1
        if k < n:
            return True
    return False


def _type_mentions_in_text(text: str) -> list[str]:
    ut = tokens(text)
    n = len(ut)
    spans: list[tuple[int, int, str]] = []
    covered = [False] * n
    for key in _TYPE_KEYS_SORTED:
        key_toks = key.split()
        kn = len(key_toks)
        if kn > n:
            continue
        for i in range(n - kn + 1):
            if any(covered[i : i + kn]):
                continue
            if ut[i : i + kn] != key_toks:
                continue
            if kn == 1 and key == "switch" and _is_switch_verb(ut, i):
                continue
            for j in range(i, i + kn):
                covered[j] = True
            spans.append((i, i + kn, key))
    spans.sort(key=lambda s: s[0])
    collapsed: list[tuple[int, int, str]] = []
    for span in spans:
        if collapsed and span[0] <= collapsed[-1][1]:
            collapsed[-1] = span
        else:
            collapsed.append(span)
    return [key for _, _, key in collapsed]


def _type_domains_for_key(key: str) -> set[str]:
    return {dom for dom, _ in _TYPE_MAP.get(key, ())}


def _label_maps_to_domain(label: str, domain: str) -> bool:
    keys = _type_mentions_in_text(label)
    if not keys:
        return False
    return domain in _type_domains_for_key(keys[-1])


def _cover_kinds(entity: GroundingEntity) -> frozenset[str]:
    if entity.device_class:
        return frozenset({entity.device_class})
    kinds: set[str] = set()
    for label in labels(entity):
        for key in _type_mentions_in_text(label):
            for dom, word_kinds in _TYPE_MAP.get(key, ()):
                if dom == "cover" and word_kinds:
                    kinds.update(word_kinds)
    return frozenset(kinds)


def _media_implied_kinds(entity: GroundingEntity) -> frozenset[str]:
    kinds: set[str] = set()
    for label in labels(entity):
        for key in _type_mentions_in_text(label):
            for dom, word_kinds in _TYPE_MAP.get(key, ()):
                if dom == "media_player" and word_kinds:
                    kinds.update(word_kinds)
    return frozenset(kinds)


def _type_word_fits(key: str, target: GroundingEntity) -> bool:
    for domain, kinds in _TYPE_MAP.get(key, ()):
        if domain != target.domain:
            continue
        if target.domain == "cover":
            entity_kinds = _cover_kinds(target)
            if kinds is None:
                return bool(entity_kinds)
            if not entity_kinds:
                return False
            return bool(kinds & entity_kinds)
        if kinds is None:
            return True
        if target.domain == "media_player":
            if target.device_class:
                return target.device_class in kinds
            implied = _media_implied_kinds(target)
            if implied:
                return bool(kinds & implied)
            return True
        if target.device_class:
            return target.device_class in kinds
        return True
    return False


def _entity_rivals_target(other: GroundingEntity, target: GroundingEntity) -> bool:
    if other.entity_id == target.entity_id:
        return False
    if other.domain in _NON_DEVICE_DOMAINS:
        return False
    if _matches_dom(other, target.domain):
        return True
    if other.domain != "switch":
        return False
    for label in labels(other):
        if _label_maps_to_domain(label, target.domain):
            return True
    return False


def _single_domain(tool_name: str) -> str | None:
    basename = tool_name.split("__")[-1]
    if basename in _GENERIC_TOOL_BASENAMES:
        return None
    return _TOOL_DOMAIN.get(basename)


def _cover_is_garage_gate_door(target: GroundingEntity) -> bool:
    if target.device_class in _KIND_GARAGE_GATE_DOOR:
        return True
    for label in labels(target):
        for key in _type_mentions_in_text(label):
            for dom, kinds in _TYPE_MAP.get(key, ()):
                if dom == "cover" and kinds and kinds & _KIND_GARAGE_GATE_DOOR:
                    return True
    return False


def _is_satellite(entity: GroundingEntity, home: GroundingHome) -> bool:
    return (
        home.satellite_device_id is not None
        and entity.device_id is not None
        and entity.device_id == home.satellite_device_id
    )


def _sole_device_grounded(
    tool_name: str, args: dict, utterance: str, home: GroundingHome
) -> bool:
    name = args.get("name")
    if not isinstance(name, str):
        return False
    needle = name.casefold().strip()
    matches = [e for e in home.entities if needle in labels(e)]
    if len(matches) != 1:
        return False
    target = matches[0]
    if _is_satellite(target, home) or target.domain in _NON_DEVICE_DOMAINS:
        return False
    room = mentioned_area(utterance, home)
    candidates = [e for e in home.entities if not _is_satellite(e, home)]
    if target.domain in _WHOLE_HOME_DOMAINS:
        scope = candidates
    elif room is not None and target.area is not None:
        if room.casefold() != target.area.casefold():
            return False
        scope = [e for e in candidates if (e.area or "").casefold() == room.casefold()]
    else:
        scope = candidates
    if target not in scope:
        return False
    if sum(1 for e in scope if e.domain == target.domain) != 1:
        return False
    for other in scope:
        if _entity_rivals_target(other, target):
            return False
    effective = _type_mentions_in_text(utterance)
    basename = tool_name.split("__")[-1]
    if target.domain == "lock":
        if basename != "HassTurnOn" or not effective:
            return False
    elif target.domain == "cover":
        if not effective:
            return False
        if _cover_is_garage_gate_door(target):
            if basename != "HassTurnOff":
                return False
        elif basename not in {
            "HassTurnOn",
            "HassTurnOff",
            "HassSetPosition",
            "HassStopMoving",
        }:
            return False
    if effective:
        return any(_type_word_fits(key, target) for key in effective)
    if target.domain in {"lock", "cover"}:
        return False
    ut = tokens(utterance)
    for other in home.entities:
        if other is target:
            continue
        if any(_phrase_in_utterance(label, ut) for label in labels(other)):
            return False
    return _single_domain(tool_name) == target.domain


def own_speaker(utterance: str, home: GroundingHome) -> GroundingEntity | None:
    text = " ".join(tokens(utterance))
    if not _OWN_SPEAKER.search(text):
        return None
    players = [e for e in home.entities if e.domain == "media_player"]
    own = [e for e in players if _is_satellite(e, home)]
    if len(own) != 1:
        return None
    room = mentioned_area(utterance, home)
    if room is not None and room.casefold() != (home.satellite_area or "").casefold():
        return None
    spoken = text.split()
    if any(
        _phrase_in_utterance(label, spoken)
        for player in players
        if player is not own[0]
        for label in labels(player)
        if set(tokens(label)) - {"speaker"}
    ):
        return None
    return own[0]


def _own_speaker_grounded(
    tool_name: str, args: dict, utterance: str, home: GroundingHome
) -> bool:
    if tool_name.split("__")[-1] not in OWN_SPEAKER_TOOLS:
        return False
    own = own_speaker(utterance, home)
    return own is not None and args.get("name") == own.name


def is_grounded(
    tool_name: str, args: dict, utterance: str, home: GroundingHome
) -> bool:
    return (
        _grounded_by_words(tool_name, args, utterance, home)
        or _sole_device_grounded(tool_name, args, utterance, home)
        or _own_speaker_grounded(tool_name, args, utterance, home)
    )


def clarify(
    tool_name: str, args: dict, utterance: str, home: GroundingHome
) -> Clarification:
    nouns = [NOUN[t] for t in tokens(utterance) if t in NOUN]
    dom = nouns[-1] if nouns else call_domain(tool_name, args)
    room = mentioned_area(utterance, home)
    pool = _pool(utterance, home, dom, room)
    if not pool:
        if dom is None:
            plural = "devices"
        else:
            plural = DOMAIN_PLURALS.get(dom, f"{dom.replace('_', ' ')}s")
        speech = ERROR_AREA_HAS_NO_DOMAIN.format(
            area=room.casefold() if room else "home", domains=plural
        )
        return Clarification(speech=speech, options=())
    pool.sort(key=lambda e: e.name.casefold())
    scored = [(_score(e, utterance, home, room), e) for e in pool]
    scored.sort(key=lambda se: -se[0])
    if len(scored) == 1:
        return Clarification(
            speech=ERROR_DID_YOU_MEAN.format(name=scored[0][1].name),
            options=(scored[0][1],),
        )
    s1, e1 = scored[0]
    s2, e2 = scored[1]
    if s1 >= 0.5 and s1 - s2 >= 0.1:
        return Clarification(
            speech=ERROR_DID_YOU_MEAN.format(name=e1.name), options=(e1,)
        )
    if s1 >= 0.5 and s2 >= 0.5:
        speech = ERROR_CHOOSE.format(first=e1.name, second=e2.name)
        return Clarification(speech=speech, options=(e1, e2))
    return Clarification(speech=ERROR_NOT_UNDERSTOOD, options=())
