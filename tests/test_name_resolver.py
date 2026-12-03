from __future__ import annotations

import json
from pathlib import Path

from custom_components.sayso.completion import ToolCall
from custom_components.sayso.grounding import GroundingEntity, GroundingHome
from custom_components.sayso.name_resolver import _TOOL_DOMAIN, resolve_names


def _entity(entity_id, name, domain, area=None, device_id=None, aliases=()):
    return GroundingEntity(
        entity_id=entity_id,
        name=name,
        aliases=tuple(aliases),
        domain=domain,
        area=area,
        device_id=device_id,
    )


def _call(name="HassTurnOn", args=None, call_id="c1"):
    return ToolCall(id=call_id, name=name, arguments=args or {})


def _home(entities):
    return GroundingHome(
        entities=tuple(entities),
        areas={},
        satellite_area=None,
        satellite_device_id=None,
    )


def test_alias_override():
    ent_neighbour = _entity("switch.neighbour_lamp", "Neighbour Lamp", "switch")
    ent_zorbo = _entity(
        "switch.zorbo_lamp", "Zorbo Lamp", "switch", aliases=("Zorbo Lamp",)
    )
    home = _home([ent_neighbour, ent_zorbo])
    call = _call("HassTurnOn", {"name": "Neighbour Lamp", "domain": ["light"]})
    [r] = resolve_names([(call, dict(call.arguments))], "turn on the zorbo lamp", home)
    assert r.old_name == "Neighbour Lamp"
    assert r.new_name == "Zorbo Lamp"
    assert r.tier == "exact"
    assert r.args["name"] == "Zorbo Lamp"
    assert r.ask is None


def test_shared_alias_ask():
    nook = _entity(
        "light.attic_nook_lamp", "Attic Nook Lamp", "light", aliases=("Zorbo Lamp",)
    )
    bench = _entity("light.bench_lamp", "Bench Lamp", "light", aliases=("Zorbo Lamp",))
    home = _home([nook, bench])
    call = _call("HassTurnOn", {"name": "Bench Lamp", "domain": ["light"]})
    [r] = resolve_names([(call, dict(call.arguments))], "turn on the zorbo lamp", home)
    assert r.ask is not None
    assert {e.name for e in r.ask} == {"Attic Nook Lamp", "Bench Lamp"}
    assert r.args["name"] == "Bench Lamp"
    assert r.tier is None


def test_name_already_right_unchanged():
    ent = _entity("switch.zorbo_lamp", "Zorbo Lamp", "switch")
    home = _home([ent])
    call = _call("HassTurnOn", {"name": "Zorbo Lamp"})
    [r] = resolve_names([(call, dict(call.arguments))], "turn on the zorbo lamp", home)
    assert r.old_name is None
    assert r.new_name is None
    assert r.ask is None
    assert r.args["name"] == "Zorbo Lamp"


def test_no_hit_unchanged():
    ent = _entity("switch.zorbo_lamp", "Zorbo Lamp", "switch")
    ent2 = _entity("light.other_light", "Other Light", "light")
    home = _home([ent, ent2])
    call = _call("HassTurnOn", {"name": "Gutched Light"})
    [r] = resolve_names([(call, dict(call.arguments))], "turn on the thermostat", home)
    assert r.old_name is None
    assert r.ask is None
    assert r.args["name"] == "Gutched Light"


def _home_with_areas(entities, areas):
    return GroundingHome(
        entities=tuple(entities),
        areas=areas,
        satellite_area=None,
        satellite_device_id=None,
    )


def test_vacuum_area_not_room_filtered():
    ent = _entity("vacuum.zorbo_vacuum", "Zorbo Vacuum", "vacuum", area="Bedroom")
    home = _home_with_areas([ent], {"Mudroom": (), "Bedroom": ()})
    call = _call("vacuum__HassVacuumCleanArea", {"name": "Wrong Vacuum"})
    [r] = resolve_names([(call, dict(call.arguments))], "vacuum the mudroom", home)
    assert r.new_name == "Zorbo Vacuum"
    assert r.tier == "sole"
    assert r.ask is None
    assert r.args["name"] == "Zorbo Vacuum"


def test_vacuum_fan_area_token_blocks_sole():
    ent = _entity("fan.zorbo_fan", "Zorbo Fan", "fan", area="Bedroom")
    home = _home_with_areas([ent], {"Mudroom": (), "Bedroom": ()})
    call = _call("HassTurnOn", {"name": "Wrong Fan", "domain": ["fan"]})
    [r] = resolve_names([(call, dict(call.arguments))], "turn on the mudroom fan", home)
    assert r.old_name is None
    assert r.ask is None
    assert r.args["name"] == "Wrong Fan"


def test_partial_name():
    ent = _entity("switch.zorbo_floor_lamp", "Zorbo Floor Lamp", "switch")
    home = _home([ent])
    call = _call("HassTurnOn", {"name": "Gutched Lamp", "domain": ["light"]})
    [r] = resolve_names([(call, dict(call.arguments))], "turn on the floor lamp", home)
    assert r.tier == "partial"
    assert r.args["name"] == "Zorbo Floor Lamp"


def test_sole_device():
    ent = _entity("fan.zorbo_fan", "Zorbo Fan", "fan")
    home = _home([ent])
    call = _call("HassTurnOn", {"name": "Wrong Fan", "domain": ["fan"]})
    [r] = resolve_names([(call, dict(call.arguments))], "turn on the fan", home)
    assert r.tier == "sole"
    assert r.args["name"] == "Zorbo Fan"


def test_lamp_vs_light_shared_phrase_asks():
    lamp = _entity("light.zorbo_lamp", "Zorbo Lamp", "light", aliases=("Zorbo Lamp",))
    light = _entity(
        "light.zorbo_ceiling_light",
        "Zorbo Ceiling Light",
        "light",
        aliases=("Zorbo Lamp",),
    )
    home = _home([lamp, light])
    call = _call("HassTurnOn", {"name": "Zorbo Ceiling Light", "domain": ["light"]})
    [r] = resolve_names([(call, dict(call.arguments))], "turn on the zorbo lamp", home)
    assert r.ask is not None
    assert {e.name for e in r.ask} == {"Zorbo Lamp", "Zorbo Ceiling Light"}
    assert r.args["name"] == "Zorbo Ceiling Light"


def test_partial_tie_lamp_not_light():
    floor = _entity("light.attic_floor_lamp", "Attic Nook Floor Lamp", "light")
    ceiling = _entity("light.attic_ceiling_light", "Attic Nook Ceiling Light", "light")
    home = _home([floor, ceiling])
    call = _call(
        "HassTurnOn", {"name": "Attic Nook Ceiling Light", "domain": ["light"]}
    )
    [r] = resolve_names(
        [(call, dict(call.arguments))], "turn on the attic nook lamp", home
    )
    assert r.tier == "partial"
    assert r.args["name"] == "Attic Nook Floor Lamp"
    assert r.ask is None


def test_partial_run_without_noun_unchanged():
    ent = _entity("light.attic_lamp", "Attic Nook Lamp", "light")
    home = _home([ent])
    call = _call("HassTurnOn", {"name": "Wrong Lamp", "domain": ["light"]})
    [r] = resolve_names(
        [(call, dict(call.arguments))], "turn on the attic nook heater", home
    )
    assert r.old_name is None
    assert r.ask is None
    assert r.args["name"] == "Wrong Lamp"


def test_multi_call_ambiguous_split_unchanged():
    ent = _entity("switch.zorbo_lamp", "Zorbo Lamp", "switch")
    home = _home([ent])
    calls = [
        (
            _call("HassTurnOn", {"name": "Neighbour Lamp"}, "c1"),
            {"name": "Neighbour Lamp"},
        ),
        (
            _call("HassTurnOn", {"name": "Neighbour Lamp"}, "c2"),
            {"name": "Neighbour Lamp"},
        ),
    ]
    results = resolve_names(
        calls,
        "turn on zorbo lamp and turn on zorbo fan and rattle the thermostat",
        home,
    )
    assert all(r.old_name is None and r.ask is None for r in results)
    assert results[0].args["name"] == "Neighbour Lamp"
    assert results[1].args["name"] == "Neighbour Lamp"


def test_partial_keeps_model_pick_covered_by_area():
    reading = _entity("light.reading_lamp", "Reading Lamp", "light", area="Bedroom")
    floor = _entity(
        "light.bedroom_floor_lamp", "Bedroom Floor Lamp", "light", area="Bedroom"
    )
    home = _home_with_areas([reading, floor], {"Bedroom": ()})
    call = _call("HassTurnOn", {"name": "Reading Lamp", "domain": ["light"]})
    [r] = resolve_names(
        [(call, dict(call.arguments))], "turn on the bedroom lamp", home
    )
    assert r.old_name is None
    assert r.new_name is None
    assert r.tier is None
    assert r.ask is None
    assert r.args["name"] == "Reading Lamp"


def test_partial_equal_area_coverage_tie_unchanged():
    reading = _entity("light.reading_lamp", "Reading Lamp", "light", area="Bedroom")
    floor = _entity(
        "light.bedroom_floor_lamp", "Bedroom Floor Lamp", "light", area="Bedroom"
    )
    home = _home_with_areas([reading, floor], {"Bedroom": ()})
    call = _call("HassTurnOn", {"name": "Wrong Lamp", "domain": ["light"]})
    [r] = resolve_names(
        [(call, dict(call.arguments))], "turn on the bedroom lamp", home
    )
    assert r.old_name is None
    assert r.new_name is None
    assert r.ask is None
    assert r.args["name"] == "Wrong Lamp"


def test_partial_area_token_selects_unique_candidate():
    reading = _entity("light.reading_lamp", "Reading Lamp", "light", area="Bedroom")
    kitchen = _entity("light.kitchen_strip", "Kitchen Strip", "light", area="Kitchen")
    home = _home_with_areas([reading, kitchen], {"Bedroom": (), "Kitchen": ()})
    call = _call("HassTurnOn", {"name": "Wrong Lamp", "domain": ["light"]})
    [r] = resolve_names(
        [(call, dict(call.arguments))], "turn on the bedroom lamp", home
    )
    assert r.tier == "partial"
    assert r.new_name == "Reading Lamp"
    assert r.args["name"] == "Reading Lamp"


def test_tool_domain_matches_schema_tool_names():
    schemas = Path(__file__).resolve().parents[1] / "schemas"
    full_names: set[str] = set()
    for artifact in ("ha-2026.11.1-tools.json", "sayso-tool-schema-v2.json"):
        data = json.loads((schemas / artifact).read_text())
        full_names.update(
            t["function"]["name"] if "function" in t else t["name"]
            for t in data["tools"]
        )
    basenames = {name.split("__")[-1] for name in full_names}
    assert set(_TOOL_DOMAIN) <= basenames
    assert "HassTurnOn" not in _TOOL_DOMAIN
    assert "HassTurnOff" not in _TOOL_DOMAIN
    for name in full_names:
        prefix, sep, basename = name.partition("__")
        if sep and prefix not in ("intent", "homeassistant", "llm", "assist_satellite"):
            if basename in _TOOL_DOMAIN:
                assert _TOOL_DOMAIN[basename] == prefix
