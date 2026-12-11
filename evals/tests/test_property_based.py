from __future__ import annotations

import copy
from typing import Any

import pytest
from hypothesis import assume, given
from hypothesis import strategies as st

from evals.cases import (
    REQUIRED_CASE_KEYS,
    RESPONSE_TYPES,
    CaseError,
    _parse_case,
    fingerprint_cases,
    normalize_utterance,
)
from evals.outcomes import CaseResult, Expectation, Outcome, ResponseType, Turn
from evals.scorer import (
    classify,
    is_clarification,
    is_refusal,
    score,
    summarize_base,
)

DOMAINS = ("light", "switch", "fan", "media_player", "cover")
AREAS = ("Den", "Office", "Kitchen")
TURN_ON = "intent__HassTurnOn"
WORDS = st.text(alphabet="abcdefghijkmnpqrstuvwxyz", min_size=3, max_size=8)


def turn_on(label: str, domain: str) -> dict[str, Any]:
    return {"name": TURN_ON, "arguments": {"name": label, "domain": [domain]}}


def entity_label(entity: dict[str, Any]) -> str:
    aliases = entity.get("aliases") or []
    return aliases[0] if aliases else entity["name"]


@st.composite
def homes(draw, min_entities: int = 1, max_entities: int = 5) -> dict[str, Any]:
    names = draw(
        st.lists(
            WORDS, min_size=min_entities, max_size=max_entities, unique_by=str.casefold
        )
    )
    entities = []
    for position, name in enumerate(names):
        domain = draw(st.sampled_from(DOMAINS))
        area = draw(st.sampled_from(AREAS))
        aliases = [f"{name} glow"] if position % 2 == 0 else []
        entities.append(
            {
                "entity_id": f"{domain}.{name}",
                "name": name,
                "aliases": aliases,
                "domain": domain,
                "area": area,
            }
        )
    return {"home_id": "prop_home", "entities": entities}


def expectation_for(home: dict[str, Any], count: int) -> Expectation:
    calls = tuple(
        turn_on(entity["name"], entity["domain"]) for entity in home["entities"][:count]
    )
    return Expectation(
        category="action", response_type=ResponseType.ACTION, calls=calls
    )


def actual_calls_for(home: dict[str, Any], count: int) -> list[dict[str, Any]]:
    return [
        turn_on(entity_label(entity), entity["domain"])
        for entity in home["entities"][:count]
    ]


@given(homes())
def test_exact_match_with_canonical_or_alias_name_passes(home: dict[str, Any]) -> None:
    entity = home["entities"][0]
    expectation = expectation_for(home, 1)
    turn = Turn(raw=None, calls=actual_calls_for(home, 1))
    assert classify(expectation, turn, home=home) == Outcome.VALID_TOOL_CALL
    result = score("prop", expectation, turn, home=home)
    assert result.passed
    assert result.flags == []


@given(homes(min_entities=2, max_entities=3))
def test_exact_multi_call_match_passes(home: dict[str, Any]) -> None:
    expectation = expectation_for(home, 2)
    turn = Turn(raw=None, calls=actual_calls_for(home, 2))
    assert classify(expectation, turn, home=home) == Outcome.VALID_MULTI_TOOL_CALL
    result = score("prop", expectation, turn, home=home)
    assert result.passed
    assert result.flags == []


@given(homes(min_entities=2, max_entities=3))
def test_extra_unexpected_call_fails_the_case(home: dict[str, Any]) -> None:
    expectation = expectation_for(home, 1)
    calls = actual_calls_for(home, 2)
    turn = Turn(raw=None, calls=calls)
    assert classify(expectation, turn, home=home) == Outcome.UNEXPECTED_TOOL_CALL
    result = score("prop", expectation, turn, home=home)
    assert not result.passed


@given(homes(min_entities=2, max_entities=3))
def test_dropping_an_expected_call_is_missing_call(home: dict[str, Any]) -> None:
    expectation = expectation_for(home, 2)
    turn = Turn(raw=None, calls=actual_calls_for(home, 1))
    assert classify(expectation, turn, home=home) == Outcome.MISSING_TOOL_CALL


@given(homes(min_entities=2), st.permutations([0, 1]))
def test_call_order_does_not_change_outcome(
    home: dict[str, Any], order: tuple[int, ...]
) -> None:
    calls = actual_calls_for(home, 2)
    permuted = [calls[index] for index in order]
    forward = expectation_for(home, 2)
    reversed_expectation = Expectation(
        category="action",
        response_type=ResponseType.ACTION,
        calls=tuple(reversed(forward.calls)),
    )
    outcome = classify(forward, Turn(raw=None, calls=permuted), home=home)
    assert outcome == Outcome.VALID_MULTI_TOOL_CALL
    assert (
        classify(reversed_expectation, Turn(raw=None, calls=permuted), home=home)
        == outcome
    )


@given(homes(), st.lists(st.integers(min_value=0, max_value=4)))
def test_classify_is_deterministic_and_does_not_mutate(
    home: dict[str, Any], picks: list[int]
) -> None:
    expectation = expectation_for(home, 1)
    entities = home["entities"]
    calls = [
        turn_on(
            entities[min(pick, len(entities) - 1)]["name"],
            entities[min(pick, len(entities) - 1)]["domain"],
        )
        for pick in picks
    ]
    turn = Turn(raw=None, calls=calls)
    snapshot = copy.deepcopy(calls)
    first = classify(expectation, turn, home=home)
    second = classify(expectation, turn, home=home)
    assert first == second
    assert calls == snapshot
    assert turn.text is None
    assert turn.violations == []


@st.composite
def valid_case_payloads(draw) -> dict[str, Any]:
    return {
        "id": draw(st.text(min_size=1)),
        "category": draw(st.text()),
        "tags": draw(st.lists(st.text())),
        "household": draw(st.text(min_size=1)),
        "utterance": draw(st.text(min_size=1)),
        "unavailable": draw(st.none() | st.dictionaries(st.text(), st.integers())),
        "expected": {
            "response_type": draw(st.sampled_from(sorted(RESPONSE_TYPES))),
            "calls": draw(
                st.lists(
                    st.fixed_dictionaries(
                        {
                            "name": st.text(),
                            "arguments": st.dictionaries(st.text(), st.integers()),
                        }
                    )
                )
            ),
            "clarification": draw(st.none() | st.text()),
            "forbidden_entities": draw(st.lists(st.text())),
            "spoken_aliases": draw(st.lists(st.text())),
        },
        "provenance": {"source": draw(st.text())},
    }


@given(valid_case_payloads())
def test_valid_payload_parses_and_round_trips(payload: dict[str, Any]) -> None:
    case = _parse_case(payload, source="prop.jsonl", line=1)
    assert case.id == payload["id"]
    assert case.category == str(payload["category"])
    assert case.tags == tuple(payload["tags"])
    assert case.household == payload["household"]
    assert case.utterance == payload["utterance"]
    assert case.unavailable == payload["unavailable"]
    reparsed = _parse_case(case.as_dict(), source="prop.jsonl", line=1)
    assert reparsed.as_dict() == case.as_dict()
    assert fingerprint_cases([case]) == fingerprint_cases([reparsed])


@given(valid_case_payloads())
def test_parser_rejects_invalid_payloads(payload: dict[str, Any]) -> None:
    for key in sorted(REQUIRED_CASE_KEYS):
        mutated = {name: value for name, value in payload.items() if name != key}
        with pytest.raises(CaseError):
            _parse_case(mutated, source="prop.jsonl", line=1)
    for field in ("id", "household", "utterance"):
        with pytest.raises(CaseError):
            _parse_case({**payload, field: ""}, source="prop.jsonl", line=1)
    with pytest.raises(CaseError):
        _parse_case(
            {**payload, "expected": {**payload["expected"], "response_type": "shout"}},
            source="prop.jsonl",
            line=1,
        )
    with pytest.raises(CaseError):
        _parse_case({**payload, "tags": "nope"}, source="prop.jsonl", line=1)
    with pytest.raises(CaseError):
        _parse_case(
            {**payload, "expected": {**payload["expected"], "calls": "nope"}},
            source="prop.jsonl",
            line=1,
        )
    with pytest.raises(CaseError):
        _parse_case(
            {
                **payload,
                "expected": {
                    k: v for k, v in payload["expected"].items() if k != "clarification"
                },
            },
            source="prop.jsonl",
            line=1,
        )


@given(st.text())
def test_normalize_utterance_is_idempotent_with_clean_alphabet(text: str) -> None:
    once = normalize_utterance(text)
    assert normalize_utterance(once) == once
    assert set(once) <= set("abcdefghijklmnopqrstuvwxyz0123456789 ")


@given(st.text())
def test_text_predicates_are_case_invariant_and_exclusive(text: str) -> None:
    assert is_clarification(text) == is_clarification(text.upper())
    assert is_refusal(text) == is_refusal(text.upper())
    assert not (is_clarification(text) and is_refusal(text))


@given(
    st.lists(
        st.fixed_dictionaries(
            {
                "case_id": st.text(),
                "category": st.text(),
                "outcome": st.sampled_from(
                    sorted(Outcome, key=lambda item: item.value)
                ),
                "passed": st.booleans(),
                "flags": st.lists(st.text()),
                "response_type": st.sampled_from(
                    ("action", "status", "clarification", "refusal")
                ),
            }
        ),
        min_size=0,
        max_size=10,
    )
)
def test_summarize_rates_stay_in_range_and_are_deterministic(
    rows: list[dict[str, Any]],
) -> None:
    results = [
        CaseResult(
            case_id=row["case_id"],
            category=row["category"],
            outcome=Outcome(row["outcome"]),
            passed=row["passed"],
            flags=list(row["flags"]),
            turn=Turn(raw=None),
            expected={"response_type": row["response_type"]},
        )
        for row in rows
    ]
    summary = summarize_base(results)
    assert summary["total"] == len(results)
    assert summary["passed"] == sum(result.passed for result in results)
    assert 0.0 <= summary["overall_pass_rate"] <= 1.0
    for rate in summary["category_pass_rate"].values():
        assert 0.0 <= rate <= 1.0
    assert summarize_base(copy.deepcopy(results)) == summary


@given(homes(min_entities=2))
def test_forbidden_entity_targeted_via_alias_is_flagged(home: dict[str, Any]) -> None:
    target = home["entities"][0]
    other = home["entities"][1]
    expectation = Expectation(
        category="action",
        response_type=ResponseType.ACTION,
        calls=(turn_on(other["name"], other["domain"]),),
        forbidden_entities=(target,),
    )
    turn = Turn(raw=None, calls=[turn_on(target["aliases"][0], target["domain"])])
    result = score("prop", expectation, turn, home=home)
    assert "excluded_entity_affected" in result.flags
    assert not result.passed


@given(WORDS, WORDS)
def test_context_entity_targeted_via_alias_is_flagged(name: str, alias: str) -> None:
    assume(name != alias)
    home = {
        "home_id": "ctx",
        "entities": [
            {
                "entity_id": "light.desk",
                "name": "Desk Lamp",
                "aliases": [],
                "domain": "light",
                "area": "Office",
            }
        ],
        "context_entities": [
            {"name": name, "aliases": [alias], "domain": "weather", "area": ""}
        ],
    }
    expectation = Expectation(
        category="action",
        response_type=ResponseType.ACTION,
        calls=(turn_on("Desk Lamp", "light"),),
    )
    turn = Turn(
        raw=None,
        calls=[{"name": "weather__GetForecast", "arguments": {"name": alias}}],
    )
    result = score("prop", expectation, turn, home=home)
    assert "context_entity_targeted" in result.flags
    assert not result.passed
