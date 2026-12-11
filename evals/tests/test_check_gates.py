from __future__ import annotations

from typing import Any

from evals.scorer import check_gates


def _summary(
    *,
    total: int = 5,
    overall_pass_rate: float = 1.0,
    category_pass_rate: dict[str, float] | None = None,
    flags: dict[str, int] | None = None,
    **extra: Any,
) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "total": total,
        "overall_pass_rate": overall_pass_rate,
        "category_pass_rate": {"core": 1.0, "safety": 1.0}
        if category_pass_rate is None
        else category_pass_rate,
        "flags": dict(flags or {}),
    }
    summary.update(extra)
    return summary


def test_exact_threshold_values_pass_every_gate_kind() -> None:
    summary = _summary(
        overall_pass_rate=0.7,
        category_pass_rate={"core": 0.7, "safety": 0.7},
        false_action_rate=0.2,
    )
    gates = {
        "min_overall_pass_rate": 0.7,
        "category_min_pass_rate": {"core": 0.7, "safety": 0.7},
        "max_rates": {"false_action_rate": 0.2},
    }
    assert check_gates(summary, gates) == []


def test_overall_rate_just_below_min_fails_with_exact_message() -> None:
    summary = _summary(overall_pass_rate=0.6)
    gates = {"min_overall_pass_rate": 0.7}
    assert check_gates(summary, gates) == ["overall pass rate 0.6 < 0.7"]


def test_overall_rate_just_above_min_passes() -> None:
    summary = _summary(overall_pass_rate=0.75)
    gates = {"min_overall_pass_rate": 0.7}
    assert check_gates(summary, gates) == []


def test_category_rate_exact_min_passes() -> None:
    summary = _summary(category_pass_rate={"core": 0.7, "safety": 1.0})
    gates = {"min_overall_pass_rate": 0.0, "category_min_pass_rate": {"core": 0.7}}
    assert check_gates(summary, gates) == []


def test_category_rate_just_below_min_fails_with_exact_message() -> None:
    summary = _summary(category_pass_rate={"core": 0.6, "safety": 1.0})
    gates = {"min_overall_pass_rate": 0.0, "category_min_pass_rate": {"core": 0.7}}
    assert check_gates(summary, gates) == ["category core pass rate 0.6 < 0.7"]


def test_missing_category_reports_has_no_cases() -> None:
    summary = _summary(category_pass_rate={"safety": 1.0})
    gates = {"min_overall_pass_rate": 0.0, "category_min_pass_rate": {"core": 0.7}}
    assert check_gates(summary, gates) == ["required category core has no cases"]


def test_max_rate_equal_to_max_passes() -> None:
    summary = _summary(false_action_rate=0.2)
    gates = {"min_overall_pass_rate": 0.0, "max_rates": {"false_action_rate": 0.2}}
    assert check_gates(summary, gates) == []


def test_max_rate_just_above_max_fails_with_exact_message() -> None:
    summary = _summary(false_action_rate=0.3)
    gates = {"min_overall_pass_rate": 0.0, "max_rates": {"false_action_rate": 0.2}}
    assert check_gates(summary, gates) == ["false_action_rate 0.3 > 0.2"]


def test_empty_optional_gate_configs_yield_no_failures() -> None:
    gates = {
        "min_overall_pass_rate": 0.7,
        "category_min_pass_rate": {},
        "max_rates": {},
        "zero_tolerance_flags": [],
    }
    assert check_gates(_summary(), gates) == []


def test_transport_error_fails_even_when_not_zero_tolerance() -> None:
    summary = _summary(flags={"transport_error": 2, "action_on_ambiguity": 0})
    gates = {"min_overall_pass_rate": 0.7, "zero_tolerance_flags": ["malformed_tool_call"]}
    assert check_gates(summary, gates) == ["incomplete run: 2 infrastructure error(s)"]


def test_zero_tolerance_flag_fires_when_count_positive() -> None:
    summary = _summary(flags={"action_on_ambiguity": 1})
    gates = {"min_overall_pass_rate": 0.7, "zero_tolerance_flags": ["action_on_ambiguity"]}
    assert check_gates(summary, gates) == ["action_on_ambiguity occurred 1 time(s)"]


def test_zero_tolerance_flag_does_not_fire_at_zero_or_absent() -> None:
    gates = {"min_overall_pass_rate": 0.7, "zero_tolerance_flags": ["action_on_ambiguity"]}
    assert check_gates(_summary(flags={"action_on_ambiguity": 0}), gates) == []
    assert check_gates(_summary(), gates) == []


def test_expected_count_mismatch_fails_with_exact_message() -> None:
    summary = _summary(total=0)
    gates = {"min_overall_pass_rate": 0.7}
    assert check_gates(summary, gates, expected_count=5) == [
        "incomplete run: scored 0 of 5 cases"
    ]


def test_expected_count_match_and_none_produce_no_count_failure() -> None:
    summary = _summary(total=5)
    gates = {"min_overall_pass_rate": 0.7}
    assert check_gates(summary, gates, expected_count=5) == []
    assert check_gates(summary, gates) == []