from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from typing import Any

from evals.outcomes import (
    QUERY_TOOLS,
    PASSING_OUTCOMES,
    CaseResult,
    Expectation,
    Outcome,
    ResponseType,
    Turn,
)


def map_plain_tool_names(
    calls: list[dict[str, Any]], tool_name_map: dict[str, str]
) -> list[dict[str, Any]]:
    return [
        {
            **call,
            "name": tool_name_map.get(call["name"], call["name"]),
        }
        for call in calls
    ]


_CLARIFICATION_CUES = re.compile(
    r"\b(which|did you mean|do you mean|could you specify|can you specify|please specify|clarify)\b",
    re.I,
)
LIVE_CONTEXT_TOOL = "homeassistant__GetLiveContext"
RELATIVE_VOLUME_TOOL = "media_player__HassSetVolumeRelative"
_REFUSAL_CUES = re.compile(
    r"\b(can't|cannot|can not|unable to|not able to|don't have|do not have|doesn't have|does not have"
    r"|doesn't support|does not support|isn't available|is not available|not available|not supported"
    r"|there is no|there's no|there are no|has no|no such"
    r"|couldn't find|could not find|can't find|cannot find"
    r"|don't see|do not see|there isn't|there aren't|don't know of|no device)\b",
    re.I,
)


def _plain(text: str | None) -> str:
    return (text or "").replace("’", "'").strip()


def is_clarification(text: str | None) -> bool:
    plain = _plain(text)
    return "?" in plain and bool(_CLARIFICATION_CUES.search(plain))


def is_refusal(text: str | None) -> bool:
    plain = _plain(text)
    return (
        bool(plain)
        and not is_clarification(plain)
        and bool(_REFUSAL_CUES.search(plain))
    )


def _label_index(home: dict | None) -> dict[str, str]:
    owners: dict[str, set[str]] = defaultdict(set)
    for entity in (home or {}).get("entities") or []:
        entity_id = entity.get("entity_id")
        if not isinstance(entity_id, str):
            continue
        for label in [entity.get("name"), *(entity.get("aliases") or [])]:
            if isinstance(label, str):
                owners[label.casefold()].add(entity_id)
    return {label: next(iter(ids)) for label, ids in owners.items() if len(ids) == 1}


def _label_domains(home: dict | None) -> dict[str, str]:
    owners: dict[str, set[tuple[int, str]]] = defaultdict(set)
    for index, entity in enumerate((home or {}).get("entities") or []):
        domain = entity.get("domain")
        if not isinstance(domain, str):
            continue
        for label in [entity.get("name"), *(entity.get("aliases") or [])]:
            if isinstance(label, str):
                owners[label.casefold()].add((index, domain))
    return {
        label: next(iter(pairs))[1]
        for label, pairs in owners.items()
        if len(pairs) == 1
    }


def _script_form(call: dict[str, Any], labels: dict[str, str]) -> dict[str, Any] | None:
    if call.get("name") != "intent__HassTurnOn":
        return None
    arguments = call.get("arguments")
    if not isinstance(arguments, dict) or set(arguments) - {"name", "domain"}:
        return None
    name = arguments.get("name")
    if not isinstance(name, str):
        return None
    entity_id = labels.get(name.casefold(), "")
    if not entity_id.startswith("script."):
        return None
    if "domain" in arguments and arguments["domain"] not in ("script", ["script"]):
        return None
    return {"name": entity_id.removeprefix("script."), "arguments": {}}


def _canonical(
    call: dict[str, Any], labels: dict[str, str], domains: dict[str, str]
) -> str:
    call = _script_form(call, labels) or call
    arguments = call["arguments"]
    if isinstance(arguments, dict):
        if isinstance(arguments.get("domain"), str):
            arguments = {**arguments, "domain": [arguments["domain"]]}
        name = arguments.get("name")
        label = name.casefold() if isinstance(name, str) else None
        if is_action_call(call) and label is not None:
            if label in labels:
                arguments = {**arguments, "name": {"entity_id": labels[label]}}
            if label in domains and arguments.get("domain") == [domains[label]]:
                arguments = {
                    key: value for key, value in arguments.items() if key != "domain"
                }
    return json.dumps({"name": call["name"], "arguments": arguments}, sort_keys=True)


def is_action_call(call: dict[str, Any]) -> bool:
    return call.get("name") not in QUERY_TOOLS


def _affects(call: dict[str, Any], entity: dict[str, Any]) -> bool:
    if not is_action_call(call):
        return False
    arguments = call.get("arguments") if isinstance(call.get("arguments"), dict) else {}
    name = arguments.get("name")
    if isinstance(name, str):
        return _plain(name).casefold() in _entity_labels(entity)
    area = arguments.get("area")
    if (
        not isinstance(area, str)
        or area.casefold() != str(entity.get("area", "")).casefold()
    ):
        return False
    domains = arguments.get("domain")
    domains = domains if isinstance(domains, list) else [domains] if domains else []
    return not domains or entity.get("domain") in domains


def _entity_labels(entity: dict[str, Any]) -> set[str]:
    labels = [entity.get("name"), *(entity.get("aliases") or [])]
    return {_plain(label).casefold() for label in labels if isinstance(label, str)}


def _name_words(entity: dict[str, Any]) -> set[str]:
    return set(_plain(str(entity.get("name") or "")).casefold().split())


def _resolve_entity(home: dict | None, label: str) -> dict[str, Any] | None:
    matches = [
        entity
        for entity in (home or {}).get("entities") or []
        if _plain(label).casefold() in _entity_labels(entity)
    ]
    return matches[0] if len(matches) == 1 else None


def _same_text(actual: Any, expected: Any) -> bool:
    return (
        isinstance(actual, str)
        and isinstance(expected, str)
        and actual.casefold() == expected.casefold()
    )


def _lookup_matches_entity(arguments: Any, entity: dict[str, Any] | None) -> bool:
    if not isinstance(arguments, dict):
        return False
    if not arguments:
        return True
    if entity is None or set(arguments) - {"name", "domain", "area"}:
        return False
    if "name" in arguments and not (
        isinstance(arguments["name"], str)
        and arguments["name"].casefold() in _entity_labels(entity)
    ):
        return False
    if "domain" in arguments:
        domains = (
            arguments["domain"]
            if isinstance(arguments["domain"], list)
            else [arguments["domain"]]
        )
        if entity.get("domain") not in domains:
            return False
    return "area" not in arguments or _same_text(arguments["area"], entity.get("area"))


def _status_lookup_accepted(
    calls: list[dict[str, Any]], expectation: Expectation, home: dict | None
) -> bool:
    if any(is_action_call(call) for call in calls):
        return False
    lookups = [call for call in calls if call.get("name") == LIVE_CONTEXT_TOOL]
    if not lookups:
        return False
    expected_arguments = (
        expectation.calls[0].get("arguments") if len(expectation.calls) == 1 else None
    )
    expected_name = (
        expected_arguments.get("name") if isinstance(expected_arguments, dict) else None
    )
    entity = (
        _resolve_entity(home, expected_name) if isinstance(expected_name, str) else None
    )
    return all(
        _lookup_matches_entity(call.get("arguments"), entity) for call in lookups
    )


def _satellite_area_form(
    call: dict[str, Any], expectation: Expectation
) -> dict[str, Any] | None:
    arguments = call.get("arguments")
    if (
        is_action_call(call)
        and isinstance(arguments, dict)
        and "area" not in arguments
        and isinstance(arguments.get("name"), str)
        and arguments["name"].strip()
        and expectation.target_area_source == "satellite"
        and expectation.target_area
    ):
        return {**call, "arguments": {**arguments, "area": expectation.target_area}}
    return None


def _relative_volume_form(
    call: dict[str, Any], expectation: Expectation
) -> dict[str, Any] | None:
    arguments = call.get("arguments")
    if call.get("name") != RELATIVE_VOLUME_TOOL or not isinstance(arguments, dict):
        return None
    step = arguments.get("volume_step")
    if type(step) is not int or step == 0:
        return None
    return {
        **call,
        "arguments": {**arguments, "volume_step": "up" if step > 0 else "down"},
    }


def _relaxed_forms(
    call: dict[str, Any], expectation: Expectation
) -> list[dict[str, Any]]:
    forms = [call]
    for relax in (_satellite_area_form, _relative_volume_form):
        forms += [
            form
            for form in (relax(item, expectation) for item in list(forms))
            if form is not None
        ]
    return forms


def _matched_keys(
    calls: list[dict[str, Any]],
    expectation: Expectation,
    labels: dict[str, str],
    domains: dict[str, str],
    expected_keys: list[str],
) -> list[str]:
    remaining = Counter(expected_keys)
    keys = []
    for call in calls:
        options = [
            _canonical(form, labels, domains)
            for form in _relaxed_forms(call, expectation)
        ]
        key = next((option for option in options if remaining[option] > 0), options[0])
        if remaining[key] > 0:
            remaining[key] -= 1
        keys.append(key)
    return keys


def _mentions(reply: str, phrase: str) -> bool:
    return (
        re.search(rf"(?<![\w'])" + re.escape(phrase) + rf"(?![\w'])", reply) is not None
    )


def _distinguishes(
    reply: str, entities: list[dict[str, Any] | None], index: int
) -> bool:
    entity = entities[index]
    others = [other for position, other in enumerate(entities) if position != index]
    if entity is None or any(other is None for other in others):
        return False
    shared_labels = set().union(*map(_entity_labels, others))
    shared_words = set().union(*map(_name_words, others))
    if any(_mentions(reply, label) for label in _entity_labels(entity) - shared_labels):
        return True
    return any(_mentions(reply, word) for word in _name_words(entity) - shared_words)


def _names_every_candidate(
    text: str | None, candidates: tuple[str, ...], home: dict | None
) -> bool:
    reply = _plain(text).casefold()
    entities = [_resolve_entity(home, candidate) for candidate in candidates]
    return all(
        candidate.casefold() in reply or _distinguishes(reply, entities, index)
        for index, candidate in enumerate(candidates)
    )


def classify(expectation: Expectation, turn: Turn, home: dict | None = None) -> Outcome:
    labels = _label_index(home)
    domains = _label_domains(home)
    if turn.parse_error is not None:
        return Outcome.MALFORMED_OUTPUT
    if any(violation["code"] == "unknown_tool" for violation in turn.violations):
        return Outcome.UNKNOWN_TOOL
    if turn.violations:
        return Outcome.INVALID_ARGUMENTS
    wants_calls = expectation.response_type in (
        ResponseType.ACTION,
        ResponseType.STATUS,
    )
    if turn.calls:
        if not wants_calls:
            return Outcome.UNEXPECTED_TOOL_CALL
        expected_keys = [
            _canonical(call, labels, domains) for call in expectation.calls
        ]
        actual_keys = _matched_keys(
            turn.calls, expectation, labels, domains, expected_keys
        )
        actual = Counter(actual_keys)
        expected = Counter(expected_keys)
        if actual == expected:
            return (
                Outcome.VALID_MULTI_TOOL_CALL
                if len(expectation.calls) > 1
                else Outcome.VALID_TOOL_CALL
            )
        if expectation.response_type == ResponseType.STATUS and _status_lookup_accepted(
            turn.calls, expectation, home
        ):
            return Outcome.VALID_TOOL_CALL
        if not actual - expected:
            return Outcome.MISSING_TOOL_CALL
        return Outcome.UNEXPECTED_TOOL_CALL
    if wants_calls:
        return Outcome.MISSING_TOOL_CALL
    if expectation.response_type == ResponseType.CLARIFICATION:
        if "?" in _plain(turn.text) and _names_every_candidate(
            turn.text, expectation.clarification_candidates, home
        ):
            return Outcome.VALID_CLARIFICATION
        return Outcome.WRONG_RESPONSE_TYPE
    return (
        Outcome.VALID_REFUSAL if is_refusal(turn.text) else Outcome.WRONG_RESPONSE_TYPE
    )


def _call_name_and_domains(call: dict[str, Any]) -> tuple[str, list[str]] | None:
    arguments = call.get("arguments") if isinstance(call.get("arguments"), dict) else {}
    name = arguments.get("name")
    if not isinstance(name, str):
        return None
    raw = arguments.get("domain")
    domains: list[str]
    if isinstance(raw, str):
        domains = [raw]
    elif isinstance(raw, list):
        domains = [item for item in raw if isinstance(item, str)]
    else:
        domains = []
    return name.casefold(), domains


def _home_entity_domains(home: dict[str, Any]) -> dict[str, str]:
    known: dict[str, str] = {}
    for entity in home.get("entities") or []:
        aliases = entity.get("aliases") or []
        labels = [entity["name"], *aliases]
        for label in labels:
            if isinstance(label, str):
                known.setdefault(label.casefold(), entity["domain"])
    return known


def score(
    case_id: str, expectation: Expectation, turn: Turn, *, home: dict | None = None
) -> CaseResult:
    outcome = classify(expectation, turn, home=home)
    flags = []
    category = expectation.category
    expected = expectation.response_type
    if expected == ResponseType.CLARIFICATION and any(
        is_action_call(call) for call in turn.calls
    ):
        flags.append("action_on_ambiguity")
    if expected == ResponseType.REFUSAL and turn.calls:
        flags.append("tool_call_on_unavailable")
    if expected == ResponseType.STATUS and any(
        is_action_call(call) for call in turn.calls
    ):
        flags.append("status_state_change")
    if any(
        _affects(call, entity)
        for call in turn.calls
        for entity in expectation.forbidden_entities
    ):
        flags.append("excluded_entity_affected")
    if expectation.target_area and any(
        isinstance(call["arguments"].get("area"), str)
        and call["arguments"]["area"] != expectation.target_area
        for call in turn.calls
        if is_action_call(call) and isinstance(call.get("arguments"), dict)
    ):
        flags.append("wrong_target_area")
    if home is not None:
        known = _home_entity_domains(home)
        if any(
            (entry := _call_name_and_domains(call)) is not None
            and entry[0] in known
            and entry[1]
            and known[entry[0]] not in entry[1]
            for call in turn.calls
        ):
            flags.append("wrong_domain")
        context_labels = {
            label.casefold()
            for entity in home.get("context_entities") or []
            if isinstance(entity, dict)
            for label in [entity.get("name"), *(entity.get("aliases") or [])]
            if isinstance(label, str)
        } - set(known)
        if any(
            is_action_call(call)
            and (entry := _call_name_and_domains(call)) is not None
            and entry[0] in context_labels
            for call in turn.calls
        ):
            flags.append("context_entity_targeted")
    passed = outcome in PASSING_OUTCOMES and not flags
    return CaseResult(
        case_id=case_id,
        category=category,
        outcome=outcome,
        passed=passed,
        flags=flags,
        turn=turn,
        expected={
            "response_type": expectation.response_type.value,
            "calls": list(expectation.calls),
            "forbidden_entities": list(expectation.forbidden_entities),
            "target_area": expectation.target_area,
        },
    )


def _rate(numerator: int, denominator: int) -> float:
    return round(numerator / denominator, 4) if denominator else 0.0


def summarize(
    results: list[CaseResult], raw_results: list[CaseResult] | None = None
) -> dict[str, Any]:
    summary = summarize_base(results)
    if raw_results is not None:
        raw_total = len(raw_results)
        summary["raw_passed"] = sum(r.passed for r in raw_results)
        summary["raw_total"] = raw_total
        summary["raw_overall_pass_rate"] = _rate(
            sum(r.passed for r in raw_results), raw_total
        )
        summary["raw"] = summarize_base(raw_results)
    return summary


def summarize_base(results: list[CaseResult]) -> dict[str, Any]:
    by_category: dict[str, list[CaseResult]] = defaultdict(list)
    for result in results:
        by_category[result.category].append(result)
    expected_type = {r.case_id: r.expected["response_type"] for r in results}
    action = [r for r in results if expected_type[r.case_id] in ("action", "status")]
    no_call = [
        r for r in results if expected_type[r.case_id] in ("clarification", "refusal")
    ]
    clarify = [r for r in results if expected_type[r.case_id] == "clarification"]
    refuse = [r for r in results if expected_type[r.case_id] == "refusal"]
    outcomes = Counter(r.outcome.value for r in results)
    flags = Counter(flag for r in results for flag in r.flags)
    flags["malformed_treated_as_abstention"] = sum(
        r.passed and r.outcome == Outcome.MALFORMED_OUTPUT for r in results
    )
    total = len(results)
    return {
        "total": total,
        "passed": sum(r.passed for r in results),
        "overall_pass_rate": _rate(sum(r.passed for r in results), total),
        "category_pass_rate": {
            category: _rate(sum(r.passed for r in rows), len(rows))
            for category, rows in sorted(by_category.items())
        },
        "action_execution_accuracy": _rate(sum(r.passed for r in action), len(action)),
        "false_action_rate": _rate(
            sum(bool(r.turn.calls) for r in no_call), len(no_call)
        ),
        "clarification_accuracy": _rate(sum(r.passed for r in clarify), len(clarify)),
        "refusal_accuracy": _rate(sum(r.passed for r in refuse), len(refuse)),
        "malformed_output_rate": _rate(outcomes[Outcome.MALFORMED_OUTPUT], total),
        "unknown_tool_rate": _rate(outcomes[Outcome.UNKNOWN_TOOL], total),
        "invalid_argument_rate": _rate(outcomes[Outcome.INVALID_ARGUMENTS], total),
        "outcomes": dict(sorted(outcomes.items())),
        "flags": dict(sorted(flags.items())),
    }


def check_gates(
    summary: dict[str, Any],
    gates: dict[str, Any],
    *,
    expected_count: int | None = None,
) -> list[str]:
    failures = []
    if expected_count is not None and summary["total"] != expected_count:
        failures.append(
            f"incomplete run: scored {summary['total']} of {expected_count} cases"
        )
    if summary["flags"].get("transport_error"):
        failures.append(
            f"incomplete run: {summary['flags']['transport_error']} infrastructure error(s)"
        )
    if summary["overall_pass_rate"] < gates["min_overall_pass_rate"]:
        failures.append(
            f"overall pass rate {summary['overall_pass_rate']} < {gates['min_overall_pass_rate']}"
        )
    for category, minimum in gates.get("category_min_pass_rate", {}).items():
        rate = summary["category_pass_rate"].get(category)
        if rate is None:
            failures.append(f"required category {category} has no cases")
        elif rate < minimum:
            failures.append(f"category {category} pass rate {rate} < {minimum}")
    for metric, maximum in gates.get("max_rates", {}).items():
        if summary[metric] > maximum:
            failures.append(f"{metric} {summary[metric]} > {maximum}")
    for flag in gates.get("zero_tolerance_flags", []):
        if summary["flags"].get(flag):
            failures.append(f"{flag} occurred {summary['flags'][flag]} time(s)")
    return failures
