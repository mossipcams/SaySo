from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from evals.adapters.in_memory import InMemoryAdapter
from evals.cases import Case, load_all_cases, select_cases
from evals.runner import evaluate, load_home, render_case

AREA_MARKER = "\nArea context:\n"
CASE_ID = "realistic_eval_20260908_ordinary_01"
FIXTURE = Path(__file__).resolve().parent / "fixtures" / "compact_area_goldens.jsonl"


def _cases() -> dict[str, Case]:
    return {case.id: case for case in load_all_cases()}


def _fixture_rows() -> list[dict[str, Any]]:
    return [json.loads(line) for line in FIXTURE.read_text(encoding="utf-8").splitlines()]


@pytest.mark.parametrize("row", _fixture_rows(), ids=lambda row: row["case_id"])
def test_compact_area_render_matches_trained_fixture(row: dict[str, Any]) -> None:
    rendered = render_case(_cases()[row["case_id"]], prompt_format="compact_area")
    assert rendered["messages"] == row["messages"]
    assert rendered["tools"] == row["tools"]


@pytest.mark.parametrize("row", _fixture_rows(), ids=lambda row: row["case_id"])
def test_compact_area_row_carries_household_satellite_area(row: dict[str, Any]) -> None:
    system = row["messages"][0]["content"]
    satellite = load_home(row["household"])["satellite_area"]
    assert system.count(AREA_MARKER) == 1
    block = system.split(AREA_MARKER, 1)[1]
    assert block.startswith(f"satellite_area: {satellite}\n")


@pytest.mark.parametrize("row", _fixture_rows(), ids=lambda row: row["case_id"])
def test_compact_area_is_compact_text_plus_area_block(row: dict[str, Any]) -> None:
    case = _cases()[row["case_id"]]
    compact = render_case(case, prompt_format="compact")
    head, marker, _block = row["messages"][0]["content"].partition(AREA_MARKER)
    assert marker == AREA_MARKER
    assert head == compact["messages"][0]["content"]
    assert row["tools"] == compact["tools"]
    assert row["messages"][1:] == compact["messages"][1:]


def test_compact_area_renders_every_promotion_case() -> None:
    cases = select_cases(suite="promotion")
    assert cases
    for case in cases:
        rendered = render_case(case, prompt_format="compact_area")
        system = rendered["messages"][0]["content"]
        assert system.count(AREA_MARKER) == 1, case.id
        assert rendered["messages"][-1] == {"role": "user", "content": case.utterance}


def test_evaluate_compact_area_inlines_tools_before_area_block() -> None:
    case = _cases()[CASE_ID]
    seen: dict[str, Any] = {}

    def ask(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any]:
        seen["messages"] = messages
        seen["tools"] = tools
        return {"choices": [{"message": {"role": "assistant", "content": "ok"}}]}

    evaluate([case], InMemoryAdapter(ask), prompt_format="compact_area")

    system = seen["messages"][0]["content"]
    assert seen["tools"] == []
    assert system.index("List of tools: [") < system.index("\nArea context:\n")
    assert system.split(AREA_MARKER, 1)[1].startswith("satellite_area: ")
