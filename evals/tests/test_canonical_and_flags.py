from __future__ import annotations

from typing import Any

from evals.outcomes import Expectation, Outcome, ResponseType, Turn
from evals.scorer import _canonical, classify, score

TURN_ON = "HassTurnOn"
LIVE_CONTEXT = "homeassistant__GetLiveContext"

HOME = {
    "entities": [
        {"entity_id": "media_player.tv", "name": "TV", "domain": "media_player"},
    ],
    "context_entities": [
        {"name": "TV", "domain": "sensor"},
        {"name": "Guest", "domain": "person", "aliases": ["visitor"]},
    ],
}


def make_case(
    call: dict[str, Any],
    response_type: ResponseType,
    *,
    actual: dict[str, Any] | None = None,
    target_area: str | None = None,
) -> tuple[Expectation, Turn]:
    expectation = Expectation(
        category="media",
        response_type=response_type,
        calls=(call,),
        target_area=target_area,
    )
    observed = call if actual is None else actual
    turn = Turn(raw={"calls": [observed]}, calls=[dict(observed)])
    return expectation, turn


def test_canonical_ignores_argument_key_order() -> None:
    labels: dict[str, str] = {}
    domains: dict[str, str] = {}
    first = {"name": TURN_ON, "arguments": {"name": "TV", "domain": ["media_player"]}}
    second = {"name": TURN_ON, "arguments": {"domain": ["media_player"], "name": "TV"}}
    assert _canonical(first, labels, domains) == _canonical(second, labels, domains)


def test_canonical_separates_changed_values() -> None:
    labels: dict[str, str] = {}
    domains: dict[str, str] = {}
    first = {"name": TURN_ON, "arguments": {"name": "TV", "domain": ["media_player"]}}
    changed = {"name": TURN_ON, "arguments": {"name": "TV", "domain": ["switch"]}}
    assert _canonical(first, labels, domains) != _canonical(changed, labels, domains)


def test_reordered_argument_keys_score_as_valid() -> None:
    expected_call = {
        "name": TURN_ON,
        "arguments": {"name": "TV", "domain": ["media_player"]},
    }
    actual_call = {
        "name": TURN_ON,
        "arguments": {"domain": ["media_player"], "name": "TV"},
    }
    expectation, turn = make_case(
        expected_call, ResponseType.ACTION, actual=actual_call
    )
    result = score("canonical-reorder", expectation, turn)
    assert result.outcome == Outcome.VALID_TOOL_CALL
    assert result.passed is True
    assert result.flags == []


def test_changed_argument_value_still_fails() -> None:
    expected_call = {
        "name": TURN_ON,
        "arguments": {"name": "TV", "domain": ["media_player"]},
    }
    actual_call = {"name": TURN_ON, "arguments": {"name": "TV", "domain": ["switch"]}}
    expectation, turn = make_case(
        expected_call, ResponseType.ACTION, actual=actual_call
    )
    result = score("canonical-value", expectation, turn)
    assert result.outcome == Outcome.UNEXPECTED_TOOL_CALL
    assert result.passed is False


def test_context_alias_colliding_with_known_entity_is_not_flagged() -> None:
    call = {"name": TURN_ON, "arguments": {"name": "TV", "domain": ["media_player"]}}
    expectation, turn = make_case(call, ResponseType.ACTION)
    result = score("context-collision", expectation, turn, home=HOME)
    assert result.outcome == Outcome.VALID_TOOL_CALL
    assert "context_entity_targeted" not in result.flags
    assert result.flags == []
    assert result.passed is True


def test_context_alias_without_collision_is_still_flagged() -> None:
    call = {"name": TURN_ON, "arguments": {"name": "Guest"}}
    expectation, turn = make_case(call, ResponseType.ACTION)
    result = score("context-alias", expectation, turn, home=HOME)
    assert "context_entity_targeted" in result.flags
    assert result.passed is False


def test_action_on_ambiguity_fires_for_action_call() -> None:
    call = {"name": TURN_ON, "arguments": {"name": "TV"}}
    expectation = Expectation(
        category="media", response_type=ResponseType.CLARIFICATION
    )
    turn = Turn(raw={"calls": [call]}, calls=[dict(call)])
    result = score("ambiguity-fires", expectation, turn, home=HOME)
    assert "action_on_ambiguity" in result.flags
    assert result.passed is False


def test_action_on_ambiguity_absent_for_text_clarification() -> None:
    expectation = Expectation(
        category="media",
        response_type=ResponseType.CLARIFICATION,
        clarification_candidates=("TV", "Guest"),
    )
    turn = Turn(
        raw="Which one? The TV or the Guest?", text="Which one? The TV or the Guest?"
    )
    result = score("ambiguity-text", expectation, turn, home=HOME)
    assert "action_on_ambiguity" not in result.flags
    assert result.outcome == Outcome.VALID_CLARIFICATION
    assert result.passed is True


def test_action_on_ambiguity_absent_for_plain_action_call() -> None:
    call = {"name": TURN_ON, "arguments": {"name": "TV", "domain": ["media_player"]}}
    expectation, turn = make_case(call, ResponseType.ACTION)
    result = score("ambiguity-action", expectation, turn, home=HOME)
    assert "action_on_ambiguity" not in result.flags
    assert result.passed is True


def test_status_state_change_fires_for_action_call() -> None:
    call = {"name": TURN_ON, "arguments": {"name": "TV"}}
    expectation = Expectation(
        category="media",
        response_type=ResponseType.STATUS,
        calls=({"name": LIVE_CONTEXT, "arguments": {"name": "TV"}},),
    )
    turn = Turn(raw={"calls": [call]}, calls=[dict(call)])
    result = score("status-fires", expectation, turn, home=HOME)
    assert "status_state_change" in result.flags
    assert result.passed is False


def test_status_state_change_absent_for_query_call() -> None:
    call = {"name": LIVE_CONTEXT, "arguments": {"name": "TV"}}
    expectation = Expectation(
        category="media",
        response_type=ResponseType.STATUS,
        calls=(call,),
    )
    turn = Turn(raw={"calls": [call]}, calls=[dict(call)])
    result = score("status-query", expectation, turn, home=HOME)
    assert "status_state_change" not in result.flags
    assert result.outcome == Outcome.VALID_TOOL_CALL
    assert result.passed is True


def test_wrong_target_area_fires_for_mismatched_area() -> None:
    call = {"name": TURN_ON, "arguments": {"name": "TV", "area": "Office"}}
    expectation, turn = make_case(call, ResponseType.ACTION, target_area="Kitchen")
    result = score("area-fires", expectation, turn, home=HOME)
    assert "wrong_target_area" in result.flags
    assert result.passed is False


def test_wrong_target_area_absent_for_matching_area() -> None:
    call = {"name": TURN_ON, "arguments": {"name": "TV", "area": "Kitchen"}}
    expectation, turn = make_case(call, ResponseType.ACTION, target_area="Kitchen")
    result = score("area-match", expectation, turn, home=HOME)
    assert "wrong_target_area" not in result.flags
    assert result.passed is True


def test_wrong_domain_fires_for_mismatched_domain() -> None:
    call = {"name": TURN_ON, "arguments": {"name": "TV", "domain": ["sensor"]}}
    expectation, turn = make_case(call, ResponseType.ACTION)
    result = score("domain-fires", expectation, turn, home=HOME)
    assert "wrong_domain" in result.flags
    assert result.passed is False


def test_wrong_domain_absent_for_matching_domain() -> None:
    call = {"name": TURN_ON, "arguments": {"name": "TV", "domain": ["media_player"]}}
    expectation, turn = make_case(call, ResponseType.ACTION)
    result = score("domain-match", expectation, turn, home=HOME)
    assert "wrong_domain" not in result.flags
    assert result.passed is True
