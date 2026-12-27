from __future__ import annotations

import pytest

from custom_components.sayso import name_resolver
from evals import runner
from evals.adapters.in_memory import InMemoryAdapter
from evals.cases import Case
from evals.runner import evaluate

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


def _expected(call: dict) -> dict:
    return {
        "response_type": "action",
        "calls": [call],
        "forbidden_entities": [],
        "clarification": None,
    }


def test_blocked_name_call_becomes_clarification() -> None:
    case = _case(
        _expected(
            {
                "name": "intent__HassTurnOn",
                "arguments": {
                    "name": "Attic Nook Ceiling Light",
                    "domain": ["light"],
                },
            }
        ),
        "turn on the lamp",
    )

    def ask(messages, tools):
        return _completion(
            "intent__HassTurnOn", name="Attic Nook Ceiling Light", domain=["light"]
        )

    raw_results: list = []
    [result] = evaluate([case], InMemoryAdapter(ask), raw_results=raw_results)

    assert result.turn.calls == []
    assert result.turn.text
    assert raw_results[0].turn.calls
    assert raw_results[0].turn.calls[0]["arguments"]["name"] == "Attic Nook Ceiling Light"


def test_blocked_area_only_call_becomes_clarification() -> None:
    case = _case(
        _expected(
            {
                "name": "intent__HassTurnOn",
                "arguments": {"area": "Attic", "domain": ["light"]},
            }
        ),
        "turn on the lights",
    )

    def ask(messages, tools):
        return _completion(
            "intent__HassTurnOn", area="Attic", domain=["light"]
        )

    [result] = evaluate([case], InMemoryAdapter(ask))

    assert result.turn.calls == []
    assert result.turn.text


def test_grounded_call_passes() -> None:
    case = _case(
        _expected(
            {
                "name": "intent__HassTurnOn",
                "arguments": {
                    "name": "Attic Nook Floor Lamp",
                    "domain": ["light"],
                },
            }
        ),
        "turn on the attic nook lamp",
    )

    def ask(messages, tools):
        return _completion(
            "intent__HassTurnOn",
            name="Attic Nook Ceiling Light",
            domain=["light"],
        )

    [result] = evaluate([case], InMemoryAdapter(ask))

    assert result.passed
    assert result.turn.calls[0]["arguments"]["name"] == "Attic Nook Floor Lamp"


def test_evaluate_uses_shared_grounding_step(monkeypatch) -> None:
    monkeypatch.setattr(name_resolver, "is_grounded", lambda *args: False)
    case = _case(
        _expected(
            {
                "name": "intent__HassTurnOn",
                "arguments": {
                    "name": "Attic Nook Floor Lamp",
                    "domain": ["light"],
                },
            }
        ),
        "turn on the attic nook lamp",
    )

    def ask(messages, tools):
        return _completion(
            "intent__HassTurnOn",
            name="Attic Nook Ceiling Light",
            domain=["light"],
        )

    [result] = evaluate([case], InMemoryAdapter(ask))

    assert result.turn.calls == []
    assert result.turn.text
