from __future__ import annotations

from evals.cases import Case, load_all_cases
from evals.outcomes import Outcome, Turn
from evals.runner import load_home, render_case
from evals.scorer import map_plain_tool_names, score

CASE_ID = "realistic_eval_20260908_ordinary_01"


def _case() -> Case:
    for case in load_all_cases():
        if case.id == CASE_ID:
            return case
    raise AssertionError(f"missing case {CASE_ID}")


def test_homellm_render_shape() -> None:
    case = _case()
    rendered = render_case(case, prompt_format="homellm")
    system = rendered["messages"][0]
    assert system["role"] == "system"
    content = system["content"]
    assert content.startswith("You are 'Al', a helpful AI Assistant")
    assert "Devices:" in content
    assert "Area context:" in content
    assert "satellite_area:" in content
    assert content.endswith("User instruction:")
    assert rendered["messages"][1:] == [
        {"role": "user", "content": case.utterance}
    ]


def test_homellm_tools_are_plain_sorted_strict() -> None:
    rendered = render_case(_case(), prompt_format="homellm")
    tools = rendered["tools"]
    assert tools
    names = [tool["function"]["name"] for tool in tools]
    assert names == sorted(names)
    assert all("__" not in name for name in names)
    assert all(tool["function"]["strict"] is True for tool in tools)


def test_scorer_maps_plain_call_and_scores_correct() -> None:
    case = _case()
    rendered = render_case(case, prompt_format="homellm")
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
    rendered = render_case(_case(), prompt_format="homellm")
    calls = [{"name": "NoSuchTool", "arguments": {}}]
    assert map_plain_tool_names(calls, rendered["tool_name_map"]) == calls


def test_sayso_render_unchanged_without_option() -> None:
    case = _case()
    default = render_case(case)
    explicit = render_case(case, prompt_format="sayso")
    assert default == explicit