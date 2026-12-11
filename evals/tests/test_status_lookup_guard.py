from __future__ import annotations

from evals.outcomes import Outcome
from evals.tests.test_scorer_ha_equivalence import (
    _lookup,
    _score_turn,
    _status_expectation,
)


def test_status_lookup_plus_action_call_does_not_pass() -> None:
    result = _score_turn(
        _status_expectation(),
        (
            _lookup(name="Breakfast Bar Pendants"),
            {
                "name": "intent__HassTurnOff",
                "arguments": {"name": "Breakfast Bar Pendants"},
            },
        ),
    )
    assert not result.passed
    assert result.outcome == Outcome.UNEXPECTED_TOOL_CALL
    assert "status_state_change" in result.flags


def test_status_lookup_plus_action_call_on_other_entity_does_not_pass() -> None:
    result = _score_turn(
        _status_expectation(),
        (
            _lookup(name="Breakfast Bar Pendants"),
            {"name": "intent__HassTurnOff", "arguments": {"name": "Kitchen Pantry Light"}},
        ),
    )
    assert not result.passed
    assert result.outcome == Outcome.UNEXPECTED_TOOL_CALL
    assert "status_state_change" in result.flags


def test_status_action_only_turn_does_not_pass() -> None:
    result = _score_turn(
        _status_expectation(),
        ({"name": "intent__HassTurnOff", "arguments": {"name": "Breakfast Bar Pendants"}},),
    )
    assert not result.passed
    assert result.outcome == Outcome.UNEXPECTED_TOOL_CALL
    assert "status_state_change" in result.flags


def test_status_lookup_only_on_expected_entity_passes() -> None:
    result = _score_turn(_status_expectation(), (_lookup(name="Breakfast Bar Pendants"),))
    assert result.passed
    assert result.outcome == Outcome.VALID_TOOL_CALL
    assert result.flags == []


def test_status_lookup_on_wrong_entity_fails() -> None:
    result = _score_turn(
        _status_expectation(), (_lookup(name="Kitchen Pantry Light"),)
    )
    assert not result.passed
    assert result.outcome == Outcome.UNEXPECTED_TOOL_CALL
    assert result.flags == []