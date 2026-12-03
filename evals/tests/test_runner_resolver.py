from __future__ import annotations

import pytest

from evals import runner
from evals.adapters.in_memory import InMemoryAdapter
from evals.cases import Case
from evals.runner import evaluate
from evals.scorer import summarize

HOME = {
    "home_id": "fake_home",
    "entities": [
        {
            "entity_id": "light.attic_floor_lamp",
            "name": "Attic Nook Floor Lamp",
            "domain": "light",
            "area": "Attic",
            "aliases": [],
        },
        {
            "entity_id": "light.attic_ceiling_light",
            "name": "Attic Nook Ceiling Light",
            "domain": "light",
            "area": "Attic",
            "aliases": [],
        },
        {
            "entity_id": "light.zorbo_lamp",
            "name": "Zorbo Lamp",
            "domain": "light",
            "area": "Living Room",
            "aliases": ["Zorbo Lamp"],
        },
        {
            "entity_id": "light.zorbo_ceiling_light",
            "name": "Zorbo Ceiling Light",
            "domain": "light",
            "area": "Living Room",
            "aliases": ["Zorbo Lamp"],
        },
    ],
    "areas": ["Living Room", "Attic"],
    "area_aliases": {},
    "satellite_area": None,
    "sayso_entity_area": None,
    "context_entities": [],
}


def _case(expected: dict, utterance: str) -> Case:
    return Case(
        id="fake_case",
        category="ordinary",
        tags=(),
        household="fake_home",
        utterance=utterance,
        unavailable=None,
        expected=expected,
        provenance={},
        source="test",
    )


def _completion(tool: str, **args) -> dict:
    text = ", ".join(f"{k}={v!r}" for k, v in args.items())
    return {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": f"[{tool}({text})]",
                }
            }
        ]
    }


@pytest.fixture(autouse=True)
def fake_home(monkeypatch):
    monkeypatch.setattr(runner, "load_home", lambda home_id: HOME)


def test_resolver_fixes_wrong_neighbour_pick() -> None:
    expected = {
        "response_type": "action",
        "calls": [
            {
                "name": "intent__HassTurnOn",
                "arguments": {
                    "name": "Attic Nook Floor Lamp",
                    "domain": ["light"],
                },
            }
        ],
        "forbidden_entities": [],
        "clarification": None,
    }
    case = _case(expected, "turn on the attic nook lamp")

    def ask(messages, tools):
        return _completion(
            "intent__HassTurnOn",
            name="Attic Nook Ceiling Light",
            domain=["light"],
        )

    raw_results: list = []
    [result] = evaluate([case], InMemoryAdapter(ask), raw_results=raw_results)

    assert result.turn.calls[0]["arguments"]["name"] == "Attic Nook Floor Lamp"
    assert result.passed
    assert not raw_results[0].passed
    assert (
        raw_results[0].turn.calls[0]["arguments"]["name"]
        == "Attic Nook Ceiling Light"
    )


def test_shared_alias_pick_becomes_clarification() -> None:
    expected = {
        "response_type": "clarification",
        "calls": [],
        "forbidden_entities": [],
        "clarification": {
            "candidates": ["Zorbo Lamp", "Zorbo Ceiling Light"],
        },
    }
    case = _case(expected, "turn on the zorbo lamp")

    def ask(messages, tools):
        return _completion(
            "intent__HassTurnOn", name="Zorbo Ceiling Light", domain=["light"]
        )

    raw_results: list = []
    [result] = evaluate([case], InMemoryAdapter(ask), raw_results=raw_results)

    assert result.turn.calls == []
    text = result.turn.text
    assert text is not None
    assert "?" in text
    assert "Zorbo Lamp" in text
    assert "Zorbo Ceiling Light" in text
    assert result.passed
    assert not raw_results[0].passed


def test_raw_and_resolved_metrics_reported() -> None:
    expected = {
        "response_type": "action",
        "calls": [
            {
                "name": "intent__HassTurnOn",
                "arguments": {
                    "name": "Attic Nook Floor Lamp",
                    "domain": ["light"],
                },
            }
        ],
        "forbidden_entities": [],
        "clarification": None,
    }
    case = _case(expected, "turn on the attic nook lamp")

    def ask(messages, tools):
        return _completion(
            "intent__HassTurnOn",
            name="Attic Nook Ceiling Light",
            domain=["light"],
        )

    raw_results: list = []
    results = evaluate([case], InMemoryAdapter(ask), raw_results=raw_results)
    summary = summarize(results, raw_results=raw_results)

    assert summary["passed"] == 1
    assert summary["raw_passed"] == 0
    assert summary["raw_total"] == 1
    assert summary["raw_overall_pass_rate"] == 0.0
    assert summary["raw"]["passed"] == 0
    assert summary["category_pass_rate"]["ordinary"] == 1.0
    assert summary["raw"]["category_pass_rate"]["ordinary"] == 0.0


def test_turn_with_violation_returned_unchanged() -> None:
    from evals.outcomes import Turn
    from evals.runner import _resolved_turn

    turn = Turn(
        raw={},
        text="on it",
        calls=[
            {
                "name": "intent__HassTurnOn",
                "arguments": {"name": "Attic Nook Ceiling Light", "domain": ["light"]},
            }
        ],
        violations=[{"code": "invalid_argument", "message": "bad arg"}],
    )

    assert _resolved_turn(turn, "turn on the attic nook lamp", HOME) is turn
