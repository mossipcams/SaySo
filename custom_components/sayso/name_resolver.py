from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from .completion import ToolCall
from .const import ERROR_CHOOSE
from .grounding import (
    GENERIC,
    NOUN,
    Clarification,
    GroundingEntity,
    GroundingHome,
    _matches_dom,
    _phrase_in_utterance,
    call_domain,
    clarify,
    drop_unspoken_area,
    is_grounded,
    labels,
    tokens,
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
class ResolvedCall:
    call: ToolCall
    args: dict[str, Any]
    old_name: str | None = None
    new_name: str | None = None
    phrase: str | None = None
    tier: str | None = None
    ask: tuple[GroundingEntity, ...] | None = None


def _basename(tool_name: str) -> str:
    return tool_name.split("__")[-1]


def _clauses(utterance: str, n: int) -> list[str] | None:
    parts = re.split(r"\band\b|,", utterance)
    return parts if len(parts) == n else None


def _domain_of(call: ToolCall, args: dict[str, Any]) -> str | None:
    dom = call_domain(call.name, args)
    if dom:
        return dom
    return _TOOL_DOMAIN.get(_basename(call.name))


def _match_exact_phrase(entity: GroundingEntity, ut: list[str]) -> str | None:
    best_phrase = None
    best_len = 0
    for phrase in labels(entity):
        if _phrase_in_utterance(phrase, ut):
            n = len(tokens(phrase))
            if n > best_len:
                best_len = n
                best_phrase = phrase
    return best_phrase


def _match_partial_run(
    entity: GroundingEntity, ut: list[str], home: GroundingHome
) -> tuple[int, str] | None:
    best_len = 0
    best_run = None
    area_tokens = _entity_area_tokens(entity, home)
    for phrase in labels(entity):
        label_tokens = set(tokens(phrase)) | area_tokens
        for n in range(len(ut), 1, -1):
            if n <= best_len:
                break
            for j in range(len(ut) - n + 1):
                seg = ut[j : j + n]
                if not any(t in NOUN for t in seg):
                    continue
                if all(t in label_tokens for t in seg) and n > best_len:
                    best_len = n
                    best_run = " ".join(seg)
    if best_len < 2 or best_run is None:
        return None
    return (best_len, best_run)


_STOP_VERBS = frozenset(
    {
        "turn",
        "on",
        "off",
        "please",
        "is",
        "are",
        "at",
        "to",
        "it",
        "its",
        "this",
        "that",
        "with",
        "for",
        "make",
        "do",
        "get",
        "go",
        "as",
        "a",
        "an",
        "the",
    }
)


def _label_tokens(entity: GroundingEntity) -> set[str]:
    toks: set[str] = set()
    for label in labels(entity):
        toks.update(tokens(label))
    return toks


def _entity_area_tokens(entity: GroundingEntity, home: GroundingHome) -> set[str]:
    if entity.area is None:
        return set()
    toks = set(tokens(entity.area))
    for alias in home.areas.get(entity.area, ()):
        toks.update(tokens(alias))
    return toks


def _same_name(entity: GroundingEntity, name: str) -> bool:
    return entity.name.casefold().strip() == name.casefold().strip()


def _area_tokens(home: GroundingHome) -> set[str]:
    toks: set[str] = set()
    for area, aliases in home.areas.items():
        toks.update(tokens(area))
        for alias in aliases:
            toks.update(tokens(alias))
    for entity in home.entities:
        if entity.area:
            toks.update(tokens(entity.area))
    return toks


def _distinctive(ut: list[str], dom: str | None, home: GroundingHome) -> list[str]:
    skip = GENERIC | _STOP_VERBS | set(NOUN)
    if dom == "vacuum":
        skip = skip | _area_tokens(home) | {"vacuum"}
    return [t for t in ut if t not in skip]


def _act(
    call: ToolCall,
    args: dict[str, Any],
    entity: GroundingEntity,
    tier: str,
    phrase: str | None,
) -> ResolvedCall:
    name = args.get("name")
    if not isinstance(name, str) or _same_name(entity, name):
        return ResolvedCall(call=call, args=dict(args))
    new_args = {**args, "name": entity.name}
    return ResolvedCall(
        call=call,
        args=new_args,
        old_name=name,
        new_name=entity.name,
        phrase=phrase,
        tier=tier,
    )


def _ask(
    call: ToolCall, args: dict[str, Any], owners: list[GroundingEntity]
) -> ResolvedCall:
    return ResolvedCall(call=call, args=dict(args), ask=tuple(owners))


def _resolve_one(
    call: ToolCall, args: dict[str, Any], utterance: str, home: GroundingHome
) -> ResolvedCall:
    name = args.get("name")
    if not isinstance(name, str):
        return ResolvedCall(call=call, args=dict(args))
    dom = _domain_of(call, args)
    if dom is None:
        return ResolvedCall(call=call, args=dict(args))
    ut = tokens(utterance)
    pool = [e for e in home.entities if _matches_dom(e, dom)]
    if not pool:
        return ResolvedCall(call=call, args=dict(args))

    exact: list[tuple[int, GroundingEntity, str]] = []
    for e in pool:
        phrase = _match_exact_phrase(e, ut)
        if phrase:
            exact.append((len(tokens(phrase)), e, phrase))
    if exact:
        top_len = max(n for n, _, _ in exact)
        top = [(e, p) for n, e, p in exact if n == top_len]
        if len(top) == 1:
            return _act(call, args, top[0][0], "exact", top[0][1])
        return _ask(call, args, [e for e, _ in top])

    partial: list[tuple[int, GroundingEntity, str]] = []
    for e in pool:
        match = _match_partial_run(e, ut, home)
        if match:
            partial.append((match[0], e, match[1]))
    if partial:
        top_len = max(n for n, _, _ in partial)
        owners = [(e, p) for n, e, p in partial if n == top_len]
        if any(_same_name(e, name) for e, _ in owners):
            return ResolvedCall(call=call, args=dict(args))
        if len(owners) == 1:
            return _act(call, args, owners[0][0], "partial", owners[0][1])
        uttered_nouns = {t for t in ut if t in NOUN}
        filtered = [
            (e, p)
            for e, p in owners
            if any(t in uttered_nouns for t in _label_tokens(e))
        ]
        if len(filtered) == 1:
            return _act(call, args, filtered[0][0], "partial", filtered[0][1])
        return ResolvedCall(call=call, args=dict(args))

    nouns = {NOUN[t] for t in ut if t in NOUN}
    if dom == "vacuum" and "vacuum" in ut:
        nouns.add("vacuum")
    if dom in nouns and not _distinctive(ut, dom, home) and len(pool) == 1:
        return _act(call, args, pool[0], "sole", None)

    return ResolvedCall(call=call, args=dict(args))


def ask_speech(owners: tuple) -> str:
    if len(owners) == 2:
        return ERROR_CHOOSE.format(first=owners[0].name, second=owners[1].name)
    return (
        "The "
        + ", the ".join(e.name for e in owners[:-1])
        + f" or the {owners[-1].name}?"
    )


def resolve_names(
    validated: list[tuple[ToolCall, dict[str, Any]]],
    utterance: str,
    home: GroundingHome,
) -> list[ResolvedCall]:
    if len(validated) == 0:
        return []
    if len(validated) == 1:
        return [_resolve_one(validated[0][0], dict(validated[0][1]), utterance, home)]
    parts = _clauses(utterance, len(validated))
    if parts is None:
        return [ResolvedCall(call=c, args=dict(a)) for c, a in validated]
    return [
        _resolve_one(c, dict(a), parts[i], home) for i, (c, a) in enumerate(validated)
    ]


@dataclass(frozen=True)
class CheckedCalls:
    validated: list[tuple[ToolCall, dict[str, Any]]]
    clarification: Clarification | None
    clarify_index: int | None
    area_dropped: tuple[dict[str, Any], ...]
    rename_records: tuple[dict[str, Any], ...]


def check_calls(
    validated: list[tuple[ToolCall, dict[str, Any]]],
    utterance: str,
    home: GroundingHome,
) -> CheckedCalls:
    normalized: list[tuple[ToolCall, dict[str, Any]]] = []
    area_dropped: list[dict[str, Any]] = []
    for call, args in validated:
        new_args = drop_unspoken_area(call.name, args, utterance, home)
        if new_args is not args:
            area_dropped.append(
                {"tool": call.name, "name": args.get("name"), "area": args.get("area")}
            )
        normalized.append((call, new_args))
    resolved = resolve_names(normalized, utterance, home)
    rename_records: list[dict[str, Any]] = []
    ask_index: int | None = None
    for i, rc in enumerate(resolved):
        if rc.new_name is not None:
            rename_records.append(
                {
                    "tool": rc.call.name,
                    "old_name": rc.old_name,
                    "new_name": rc.new_name,
                    "phrase": rc.phrase,
                    "tier": rc.tier,
                }
            )
        if rc.ask is not None and ask_index is None:
            ask_index = i
    checked = [(rc.call, rc.args) for rc in resolved]
    if ask_index is not None:
        owners = resolved[ask_index].ask or ()
        return CheckedCalls(
            checked,
            Clarification(speech=ask_speech(owners), options=owners),
            ask_index,
            tuple(area_dropped),
            tuple(rename_records),
        )
    for i, (call, args) in enumerate(checked):
        if not is_grounded(call.name, args, utterance, home):
            return CheckedCalls(
                checked,
                clarify(call.name, args, utterance, home),
                i,
                tuple(area_dropped),
                tuple(rename_records),
            )
    return CheckedCalls(checked, None, None, tuple(area_dropped), tuple(rename_records))
