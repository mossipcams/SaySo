from __future__ import annotations

import pytest

from evals.cases import Case, load_all_cases, load_suite
from evals.outcomes import Turn
from evals.runner import render_case
from evals.scorer import score

CASES = [case for case in load_all_cases() if case.category == "exclusion"]


def _turn(calls: list[dict]) -> Turn:
    return Turn(raw=None, text=None, calls=calls)


def _probe_tool(case: Case) -> str:
    return case.expected["calls"][0]["name"]


def test_corpus_has_at_least_eight_exclusion_cases_with_forbidden_entities() -> None:
    with_forbidden = [case for case in CASES if case.expected["forbidden_entities"]]
    assert len(with_forbidden) >= 8


def test_exclusion_cases_are_in_regression_suite_only() -> None:
    regression_ids = set(load_suite("regression"))
    smoke_ids = set(load_suite("smoke"))
    promotion_ids = set(load_suite("promotion"))
    for case in CASES:
        assert case.id in regression_ids
        assert case.id not in smoke_ids
        assert case.id not in promotion_ids


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.id)
def test_gold_turn_passes_without_flags(case: Case) -> None:
    rendered = render_case(case)
    result = score(case.id, rendered["expectation"], _turn(case.expected["calls"]))
    assert result.passed
    assert not result.flags


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.id)
def test_area_wide_call_is_flagged_excluded_entity_affected(case: Case) -> None:
    rendered = render_case(case)
    forbidden = case.expected["forbidden_entities"][0]
    call = {
        "name": _probe_tool(case),
        "arguments": {"area": forbidden["area"], "domain": [forbidden["domain"]]},
    }
    result = score(case.id, rendered["expectation"], _turn([call]))
    assert not result.passed
    assert "excluded_entity_affected" in result.flags


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.id)
def test_call_naming_forbidden_entity_is_flagged(case: Case) -> None:
    rendered = render_case(case)
    forbidden = case.expected["forbidden_entities"][0]
    call = {
        "name": _probe_tool(case),
        "arguments": {"name": forbidden["name"], "domain": [forbidden["domain"]]},
    }
    result = score(case.id, rendered["expectation"], _turn([call]))
    assert not result.passed
    assert "excluded_entity_affected" in result.flags
