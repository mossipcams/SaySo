from __future__ import annotations

import json
from pathlib import Path

import pytest

from evals.cases import Case, load_all_cases
from evals.outcomes import Outcome, Turn
from evals.runner import PINNED_DATE_LINE, load_home, render_case
from evals.scorer import map_plain_tool_names, score

CASE_ID = "realistic_eval_20260908_ordinary_01"
FIXTURE = Path(__file__).resolve().parent / "fixtures" / "compact_goldens.jsonl"


def _cases() -> dict[str, Case]:
    return {case.id: case for case in load_all_cases()}


def _case() -> Case:
    return _cases()[CASE_ID]


def _fixture_rows() -> list[dict]:
    return [json.loads(line) for line in FIXTURE.read_text(encoding="utf-8").splitlines()]


def test_pinned_date_line_is_sentence_format() -> None:
    assert PINNED_DATE_LINE == (
        "The current time and date is 12:00 PM on Thursday January 01, 2026"
    )


@pytest.mark.parametrize("row", _fixture_rows(), ids=lambda row: row["case_id"])
def test_compact_render_matches_trained_fixture(row: dict) -> None:
    rendered = render_case(_cases()[row["case_id"]], prompt_format="compact")
    assert rendered["messages"] == row["messages"]
    assert rendered["tools"] == row["tools"]


def test_compact_render_shape() -> None:
    case = _case()
    rendered = render_case(case, prompt_format="compact")
    system = rendered["messages"][0]
    assert system["role"] == "system"
    content = system["content"]
    assert content.startswith("You are 'Al', a helpful AI Assistant")
    assert "\nDevices:\n" in content
    assert "Area context:" not in content
    assert "satellite_area:" not in content
    assert content.endswith(f"\n{PINNED_DATE_LINE}\nUser instruction:")
    assert rendered["messages"][1:] == [{"role": "user", "content": case.utterance}]


def test_compact_tools_are_plain_sorted_strict() -> None:
    rendered = render_case(_case(), prompt_format="compact")
    tools = rendered["tools"]
    assert tools
    names = [tool["function"]["name"] for tool in tools]
    assert names == sorted(names)
    assert all("__" not in name for name in names)
    assert all(tool["function"]["strict"] is True for tool in tools)


def test_scorer_maps_plain_call_and_scores_correct() -> None:
    case = _case()
    rendered = render_case(case, prompt_format="compact")
    expected_name = case.expected["calls"][0]["name"]
    plain_name = expected_name.split("__", 1)[1]
    turn = Turn(
        raw=None,
        text=None,
        calls=[
            {
                "name": plain_name,
                "arguments": dict(case.expected["calls"][0]["arguments"]),
            }
        ],
    )
    mapped = map_plain_tool_names(turn.calls, rendered["tool_name_map"])
    assert mapped[0]["name"] == expected_name
    mapped_turn = Turn(raw=None, text=None, calls=mapped)
    result = score(
        case.id,
        rendered["expectation"],
        mapped_turn,
        home=load_home(case.household),
    )
    assert result.outcome == Outcome.VALID_TOOL_CALL
    assert result.passed


def test_unknown_plain_name_left_unchanged() -> None:
    rendered = render_case(_case(), prompt_format="compact")
    calls = [{"name": "NoSuchTool", "arguments": {}}]
    assert map_plain_tool_names(calls, rendered["tool_name_map"]) == calls


def test_sayso_render_unchanged_without_option() -> None:
    case = _case()
    default = render_case(case)
    explicit = render_case(case, prompt_format="sayso")
    assert default == explicit
