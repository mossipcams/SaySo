from __future__ import annotations

from typing import Any

import pytest

from evals.outcomes import Expectation, Outcome, ResponseType, Turn
from evals.scorer import score
from evals.tests.test_property_based import TURN_ON, turn_on

LAMP = {
    "entity_id": "light.desk_lamp",
    "name": "Desk Lamp",
    "aliases": ["desk glow", "LAMPY"],
    "domain": "light",
    "area": "Office",
}


def _score(
    calls: list[dict[str, Any]],
    forbidden: list[dict[str, Any]],
) -> Any:
    expectation = Expectation(
        category="action",
        response_type=ResponseType.ACTION,
        calls=tuple(calls),
        forbidden_entities=tuple(forbidden),
    )
    turn = Turn(raw=None, calls=list(calls))
    return score("affects", expectation, turn)


@pytest.mark.parametrize("name", ["DESK LAMP", "desk glow", "Lampy"])
def test_forbidden_entity_name_or_alias_match_is_flagged(name: str) -> None:
    call = turn_on(name, "light")
    result = _score([call], [LAMP])
    assert result.outcome == Outcome.VALID_TOOL_CALL
    assert result.flags == ["excluded_entity_affected"]
    assert not result.passed


def test_non_forbidden_entity_name_is_not_flagged() -> None:
    call = turn_on("Ceiling Fan", "fan")
    result = _score([call], [LAMP])
    assert result.outcome == Outcome.VALID_TOOL_CALL
    assert result.flags == []
    assert result.passed


def test_query_tool_on_forbidden_name_is_not_flagged() -> None:
    call = {
        "name": "homeassistant__GetLiveContext",
        "arguments": {"name": "DESK LAMP"},
    }
    result = _score([call], [LAMP])
    assert result.outcome == Outcome.VALID_TOOL_CALL
    assert result.flags == []
    assert result.passed


@pytest.mark.parametrize(
    "arguments",
    [
        {"area": "OFFICE", "domain": ["light"]},
        {"area": "Office", "domain": "light"},
    ],
)
def test_area_call_same_area_and_domain_is_flagged(
    arguments: dict[str, Any],
) -> None:
    call = {"name": TURN_ON, "arguments": arguments}
    result = _score([call], [LAMP])
    assert result.outcome == Outcome.VALID_TOOL_CALL
    assert result.flags == ["excluded_entity_affected"]
    assert not result.passed


def test_area_call_different_area_is_not_flagged() -> None:
    call = {"name": TURN_ON, "arguments": {"area": "Kitchen", "domain": ["light"]}}
    result = _score([call], [LAMP])
    assert result.outcome == Outcome.VALID_TOOL_CALL
    assert result.flags == []
    assert result.passed


def test_area_call_same_area_wrong_domain_is_not_flagged() -> None:
    call = {"name": TURN_ON, "arguments": {"area": "Office", "domain": ["fan"]}}
    result = _score([call], [LAMP])
    assert result.outcome == Outcome.VALID_TOOL_CALL
    assert result.flags == []
    assert result.passed


def test_area_call_without_domain_is_flagged() -> None:
    call = {"name": TURN_ON, "arguments": {"area": "office"}}
    result = _score([call], [LAMP])
    assert result.outcome == Outcome.VALID_TOOL_CALL
    assert result.flags == ["excluded_entity_affected"]
    assert not result.passed
