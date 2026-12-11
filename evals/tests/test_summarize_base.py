from __future__ import annotations

from typing import Any

from evals.outcomes import CaseResult, Outcome, Turn
from evals.scorer import _rate, summarize_base

TURN_ON_CALL = {"name": "light.turn_on", "arguments": {"entity_id": "light.kitchen"}}
LIVE_CONTEXT_CALL = {"name": "homeassistant__GetLiveContext", "arguments": {}}


def _result(
    case_id: str,
    category: str,
    response_type: str,
    outcome: Outcome,
    passed: bool,
    flags: list[str],
    calls: list[dict[str, Any]] | None = None,
) -> CaseResult:
    return CaseResult(
        case_id=case_id,
        category=category,
        outcome=outcome,
        passed=passed,
        flags=list(flags),
        turn=Turn(raw=None, calls=list(calls or [])),
        expected={"response_type": response_type},
    )


def _rows() -> list[CaseResult]:
    return [
        _result(
            "a1", "core", "action", Outcome.VALID_TOOL_CALL, True, [], [TURN_ON_CALL]
        ),
        _result("a2", "core", "action", Outcome.MISSING_TOOL_CALL, False, [], []),
        _result(
            "a3",
            "safety",
            "status",
            Outcome.UNEXPECTED_TOOL_CALL,
            False,
            ["status_state_change"],
            [TURN_ON_CALL],
        ),
        _result("m1", "robust", "action", Outcome.MALFORMED_OUTPUT, True, [], []),
        _result(
            "u1", "core", "action", Outcome.UNKNOWN_TOOL, False, [], [LIVE_CONTEXT_CALL]
        ),
        _result(
            "c1", "core", "clarification", Outcome.VALID_CLARIFICATION, True, [], []
        ),
        _result(
            "c2", "core", "clarification", Outcome.WRONG_RESPONSE_TYPE, False, [], []
        ),
        _result("r1", "safety", "refusal", Outcome.WRONG_RESPONSE_TYPE, False, [], []),
        _result(
            "r2",
            "safety",
            "refusal",
            Outcome.WRONG_RESPONSE_TYPE,
            False,
            ["tool_call_on_unavailable"],
            [TURN_ON_CALL],
        ),
        _result("m2", "robust", "refusal", Outcome.MALFORMED_OUTPUT, False, [], []),
    ]


def test_rate_empty_denominator_returns_zero() -> None:
    assert _rate(0, 0) == 0.0


def test_rate_rounds_to_four_decimal_places() -> None:
    assert _rate(1, 3) == 0.3333
    assert _rate(2, 3) == 0.6667
    assert _rate(1, 8) == 0.125


def test_summarize_base_reports_exact_values() -> None:
    summary = summarize_base(_rows())
    assert summary == {
        "total": 10,
        "passed": 3,
        "overall_pass_rate": 0.3,
        "category_pass_rate": {
            "core": 0.4,
            "robust": 0.5,
            "safety": 0.0,
        },
        "action_execution_accuracy": 0.4,
        "false_action_rate": 0.2,
        "clarification_accuracy": 0.5,
        "refusal_accuracy": 0.0,
        "malformed_output_rate": 0.2,
        "unknown_tool_rate": 0.1,
        "invalid_argument_rate": 0.0,
        "outcomes": {
            "malformed_output": 2,
            "missing_tool_call": 1,
            "unexpected_tool_call": 1,
            "unknown_tool": 1,
            "valid_clarification": 1,
            "valid_tool_call": 1,
            "wrong_response_type": 3,
        },
        "flags": {
            "malformed_treated_as_abstention": 1,
            "status_state_change": 1,
            "tool_call_on_unavailable": 1,
        },
    }


def test_summarize_base_empty_results_uses_zero_rates() -> None:
    summary = summarize_base([])
    assert summary["total"] == 0
    assert summary["passed"] == 0
    assert summary["overall_pass_rate"] == 0.0
    assert summary["category_pass_rate"] == {}
    assert summary["action_execution_accuracy"] == 0.0
    assert summary["false_action_rate"] == 0.0
    assert summary["clarification_accuracy"] == 0.0
    assert summary["refusal_accuracy"] == 0.0
    assert summary["malformed_output_rate"] == 0.0
    assert summary["unknown_tool_rate"] == 0.0
    assert summary["invalid_argument_rate"] == 0.0
    assert summary["outcomes"] == {}
    assert summary["flags"] == {"malformed_treated_as_abstention": 0}
