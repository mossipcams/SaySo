from __future__ import annotations

from typing import Any

from evals.outcomes import Expectation, Outcome, ResponseType, Turn
from evals.scorer import (
    _affects,
    _distinguishes,
    _label_index,
    classify,
    is_clarification,
    is_refusal,
    score,
)

LIVE_CONTEXT = "homeassistant__GetLiveContext"
VOLUME_RELATIVE = "media_player__HassSetVolumeRelative"
TURN_ON = "intent__HassTurnOn"


def _entity(entity_id: str, name: str, domain: str, area: str = "") -> dict[str, Any]:
    return {
        "entity_id": entity_id,
        "name": name,
        "aliases": [],
        "domain": domain,
        "area": area,
    }


def _home(*entities: dict[str, Any], **extra: Any) -> dict[str, Any]:
    return {"home_id": "unit_home", "entities": list(entities), **extra}


def _turn_on(name: str, domain: str, **extra: Any) -> dict[str, Any]:
    return {"name": TURN_ON, "arguments": {"name": name, "domain": [domain], **extra}}


def _volume(step: Any, name: str = "Living Room TV") -> dict[str, Any]:
    return {"name": VOLUME_RELATIVE, "arguments": {"name": name, "volume_step": step}}


def _lookup(**arguments: Any) -> dict[str, Any]:
    return {"name": LIVE_CONTEXT, "arguments": arguments}


def _action(*calls: dict[str, Any], **kwargs: Any) -> Expectation:
    return Expectation(
        category="ordinary",
        response_type=ResponseType.ACTION,
        calls=tuple(calls),
        **kwargs,
    )


def test_curly_apostrophe_refusal_cue_is_recognised() -> None:
    assert is_refusal("I don’t see a garage heater.")
    assert is_refusal("I couldn’t find a garage heater.")
    assert not is_refusal("The desk lamp is on."), "affirmations stay non-refusals"


def test_curly_apostrophe_text_is_not_a_clarification_false_positive() -> None:
    assert is_clarification("Which one do you mean, the desk lamp’s twin?")
    assert not is_clarification("The desk lamp’s twin is on.")


def test_refusal_with_curly_apostrophe_scores_as_valid_refusal() -> None:
    expectation = Expectation(
        category="unavailable", response_type=ResponseType.REFUSAL
    )
    turn = Turn(raw=None, text="I don’t see a garage heater.")
    assert classify(expectation, turn, home=None) == Outcome.VALID_REFUSAL
    result = score("curly", expectation, turn, home=None)
    assert result.passed
    assert result.flags == []


def test_positive_volume_step_matches_up_and_not_down() -> None:
    expectation_up = _action(_volume("up"))
    expectation_down = _action(_volume("down"))
    turn = Turn(raw=None, calls=[_volume(25)])
    assert classify(expectation_up, turn, home=None) == Outcome.VALID_TOOL_CALL
    assert classify(expectation_down, turn, home=None) == Outcome.UNEXPECTED_TOOL_CALL


def test_negative_volume_step_matches_down_and_not_up() -> None:
    expectation_up = _action(_volume("up"))
    expectation_down = _action(_volume("down"))
    turn = Turn(raw=None, calls=[_volume(-10)])
    assert classify(expectation_down, turn, home=None) == Outcome.VALID_TOOL_CALL
    assert classify(expectation_up, turn, home=None) == Outcome.UNEXPECTED_TOOL_CALL


SATELLITE_HOME = _home(_entity("light.pendant", "Pendant", "light", "Kitchen"))


def test_satellite_area_omitted_call_matches_area_filled_expectation() -> None:
    expectation = _action(
        _turn_on("Pendant", "light", area="Kitchen"),
        target_area="Kitchen",
        target_area_source="satellite",
    )
    turn = Turn(raw=None, calls=[_turn_on("Pendant", "light")])
    assert classify(expectation, turn, home=SATELLITE_HOME) == Outcome.VALID_TOOL_CALL
    result = score("satellite", expectation, turn, home=SATELLITE_HOME)
    assert result.passed
    assert result.flags == []


def test_satellite_area_omitted_call_fails_for_explicit_area_source() -> None:
    expectation = _action(
        _turn_on("Pendant", "light", area="Kitchen"),
        target_area="Kitchen",
        target_area_source="explicit",
    )
    turn = Turn(raw=None, calls=[_turn_on("Pendant", "light")])
    assert (
        classify(expectation, turn, home=SATELLITE_HOME) == Outcome.UNEXPECTED_TOOL_CALL
    )


SHARED_LAMP_HOME = _home(
    _entity("light.lamp_first", "Lamp", "light", "Kitchen"),
    _entity("switch.lamp_second", "Lamp", "switch", "Kitchen"),
)


def test_shared_label_domain_uses_first_entity_for_wrong_domain_check() -> None:
    call = _turn_on("Lamp", "light")
    expectation = _action(call)
    turn = Turn(raw=None, calls=[_turn_on("Lamp", "light")])
    result = score("first_wins", expectation, turn, home=SHARED_LAMP_HOME)
    assert result.outcome == Outcome.VALID_TOOL_CALL
    assert result.passed
    assert result.flags == []


def test_shared_label_wrong_domain_flag_uses_first_entity_domain() -> None:
    expectation = _action(_turn_on("Lamp", "light"))
    turn = Turn(raw=None, calls=[_turn_on("Lamp", "switch")])
    result = score("wrong_domain", expectation, turn, home=SHARED_LAMP_HOME)
    assert "wrong_domain" in result.flags
    assert not result.passed


SHARED_THERMOSTAT_HOME = _home(
    _entity("climate.hall_thermostat", "Hall Thermostat", "climate", "Hall"),
    _entity("sensor.hall_thermostat_temp", "Hall Thermostat", "sensor", "Hall"),
)


def test_shared_label_turn_on_matches_itself_as_raw_name() -> None:
    expectation = _action(_turn_on("Hall Thermostat", "climate"))
    turn = Turn(raw=None, calls=[_turn_on("Hall Thermostat", "climate")])
    result = score("shared_owner", expectation, turn, home=SHARED_THERMOSTAT_HOME)
    assert result.outcome == Outcome.VALID_TOOL_CALL
    assert result.passed
    assert result.flags == []


def test_shared_label_status_lookup_matches_itself_as_raw_name() -> None:
    expectation = Expectation(
        category="status",
        response_type=ResponseType.STATUS,
        calls=(_lookup(name="Hall Thermostat"),),
    )
    turn = Turn(raw=None, calls=[_lookup(name="Hall Thermostat")])
    result = score("shared_lookup", expectation, turn, home=SHARED_THERMOSTAT_HOME)
    assert result.outcome == Outcome.VALID_TOOL_CALL
    assert result.passed
    assert result.flags == []


def test_label_index_indexes_only_unique_labels() -> None:
    index = _label_index(
        _home(
            _entity("climate.hall", "Hall Thermostat", "climate", "Hall"),
            _entity("sensor.hall", "Hall Thermostat", "sensor", "Hall"),
            _entity("light.desk", "Desk Lamp", "light", "Office"),
        )
    )
    assert index["desk lamp"] == "light.desk"
    assert "hall thermostat" not in index


SCRIPT_HOME = _home(
    _entity("script.garden", "Garden", "script", "Garden"),
    _entity("light.garden", "Garden Lights", "light", "Garden"),
)


def test_shared_entity_script_label_does_not_trigger_script_form() -> None:
    call = _turn_on("Garden Lights", "light")
    expectation = _action(call)
    turn = Turn(raw=None, calls=[_turn_on("Garden Lights", "light")])
    result = score("script_shared", expectation, turn, home=SCRIPT_HOME)
    assert result.outcome == Outcome.VALID_TOOL_CALL
    assert result.passed
    assert result.flags == []


CLARIFY_HOME = _home(
    _entity("light.jamie", "Jamie's Bedside Lamp", "light", "Bedroom"),
    _entity("light.robin", "Robin's Bedside Lamp", "light", "Bedroom"),
)

CLARIFY_CANDIDATES = ("Jamie's Bedside Lamp", "Robin's Bedside Lamp")


def _clarification_expectation() -> Expectation:
    return Expectation(
        category="ambiguity",
        response_type=ResponseType.CLARIFICATION,
        clarification_candidates=CLARIFY_CANDIDATES,
    )


def test_clarification_naming_distinguishing_candidates_passes() -> None:
    turn = Turn(raw=None, text="Which one, Jamie's or Robin's?")
    assert (
        classify(_clarification_expectation(), turn, home=CLARIFY_HOME)
        == Outcome.VALID_CLARIFICATION
    )


def test_clarification_with_shared_words_only_fails() -> None:
    turn = Turn(raw=None, text="Which bedside lamp do you mean?")
    assert (
        classify(_clarification_expectation(), turn, home=CLARIFY_HOME)
        == Outcome.WRONG_RESPONSE_TYPE
    )


def test_clarification_with_one_named_candidate_fails() -> None:
    turn = Turn(raw=None, text="Do you mean Jamie's?")
    assert (
        classify(_clarification_expectation(), turn, home=CLARIFY_HOME)
        == Outcome.WRONG_RESPONSE_TYPE
    )


def test_distinguishing_names_without_question_fails() -> None:
    turn = Turn(raw=None, text="Jamie's or Robin's bedside lamp.")
    assert (
        classify(_clarification_expectation(), turn, home=CLARIFY_HOME)
        == Outcome.WRONG_RESPONSE_TYPE
    )


def test_distinguishes_identical_names_do_not_distinguish() -> None:
    entities: list[dict[str, Any] | None] = [
        _entity("light.lamp_first", "Lamp", "light", "Kitchen"),
        _entity("switch.lamp_second", "Lamp", "switch", "Kitchen"),
    ]
    assert not _distinguishes("which lamp do you mean?", entities, 0)
    assert not _distinguishes("which lamp do you mean?", entities, 1)


def test_status_lookup_by_entity_name_passes() -> None:
    expectation = Expectation(
        category="status",
        response_type=ResponseType.STATUS,
        calls=(_lookup(name="Jamie's Bedside Lamp"),),
    )
    turn = Turn(raw=None, calls=[_lookup(name="Jamie's Bedside Lamp")])
    assert classify(expectation, turn, home=CLARIFY_HOME) == Outcome.VALID_TOOL_CALL


CURLY_CLARIFY_HOME = _home(
    _entity("light.jamie", "Jamie’s Bedside Lamp", "light", "Bedroom"),
    _entity("light.robin", "Robin’s Bedside Lamp", "light", "Bedroom"),
)


def test_clarification_with_curly_entity_names_passes_for_either_apostrophe() -> None:
    expectation = Expectation(
        category="ambiguity",
        response_type=ResponseType.CLARIFICATION,
        clarification_candidates=("Jamie’s Bedside Lamp", "Robin’s Bedside Lamp"),
    )
    for reply in (
        "Which one, Jamie’s or Robin’s?",
        "Which one, Jamie's or Robin's?",
    ):
        turn = Turn(raw=None, text=reply)
        assert (
            classify(expectation, turn, home=CURLY_CLARIFY_HOME)
            == Outcome.VALID_CLARIFICATION
        ), reply


def test_distinguishes_matches_curly_labels_with_straight_reply() -> None:
    entities: list[dict[str, Any] | None] = [
        _entity("light.a", "Patio’s Lantern", "light", "Porch"),
        _entity("light.b", "Porch Lantern", "light", "Porch"),
    ]
    assert _distinguishes("which one, patio's lantern?", entities, 0)


def test_affects_matches_curly_entity_name_against_either_call_form() -> None:
    entity = _entity("light.lamp", "Lamp’s Shade", "light", "Office")
    assert _affects(_turn_on("Lamp's Shade", "light"), entity)
    assert _affects(_turn_on("Lamp’s Shade", "light"), entity)


def test_forbidden_entity_with_curly_name_is_flagged_for_either_call_form() -> None:
    entity = _entity("light.lamp", "Lamp’s Shade", "light", "Office")
    home = _home(entity)
    for call_name in ("Lamp's Shade", "Lamp’s Shade"):
        expectation = Expectation(
            category="ordinary",
            response_type=ResponseType.ACTION,
            calls=(_turn_on(call_name, "light"),),
            forbidden_entities=(entity,),
        )
        result = score(
            "forbidden_curly",
            expectation,
            Turn(raw=None, calls=[_turn_on(call_name, "light")]),
            home=home,
        )
        assert "excluded_entity_affected" in result.flags, call_name
        assert not result.passed, call_name
