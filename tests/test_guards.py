from __future__ import annotations

import pytest

from custom_components.sayso.grounding import GroundingEntity, GroundingHome, is_grounded
from custom_components.sayso.guards import guard_calls

OFFERED = [
    f"intent__{name}"
    for name in (
        "HassTurnOn",
        "HassTurnOff",
        "HassLightSet",
        "HassClimateSetTemperature",
        "HassMediaPause",
        "HassMediaUnpause",
        "HassMediaNext",
        "HassMediaPrevious",
        "HassMediaPlayerMute",
        "HassMediaPlayerUnmute",
        "HassSetVolume",
        "HassSetVolumeRelative",
        "HassStartTimer",
        "HassPauseTimer",
        "HassUnpauseTimer",
        "HassTimerStatus",
        "HassVacuumCleanArea",
    )
] + ["homeassistant__GetLiveContext", "llm__GetDateTime"]


def _entity(
    entity_id: str, name: str, area: str | None, device_id: str | None = None
) -> GroundingEntity:
    return GroundingEntity(
        entity_id=entity_id,
        name=name,
        aliases=(),
        domain=entity_id.split(".")[0],
        area=area,
        device_id=device_id,
    )


HOME = GroundingHome(
    entities=(
        _entity("switch.shelf_lamp", "Shelf lamp", "Living Room"),
        _entity("switch.side_lamp", "Side table lamp", "Living Room"),
        _entity("switch.christmas_tree", "Christmas tree", "Living Room"),
        _entity("light.nightstand", "Nightstand", "Bedroom"),
        _entity("media_player.tv", "TV", "Living Room"),
        _entity("media_player.party", "Party Time", None),
        _entity("media_player.satellite", "Satellite", "Living Room", "sat"),
        _entity("climate.thermostat", "Thermostat", "Hallway"),
        _entity("vacuum.roomba", "Roomba", "Living Room"),
    ),
    areas={"Living Room": (), "Bedroom": (), "Hallway": ()},
    satellite_area="Living Room",
    satellite_device_id="sat",
)


def _run(utterance: str, tool: str | None, **args):
    calls = [(f"intent__{tool}", args)] if tool else []
    result = guard_calls(calls, utterance, HOME, OFFERED)
    return [(n.split("__")[-1], a) for n, a in result.calls], result


@pytest.mark.parametrize(
    ("utterance", "tool", "args", "expected"),
    [
        (
            "Take the TV off mute",
            "HassMediaPlayerMute",
            {"name": "TV"},
            ("HassMediaPlayerUnmute", {"name": "TV"}),
        ),
        (
            "Turn the TV up",
            "HassTurnOn",
            {"name": "TV"},
            ("HassSetVolumeRelative", {"name": "TV", "volume_step": "up"}),
        ),
        ("Start the timer back up", "HassStartTimer", {}, ("HassUnpauseTimer", {})),
        ("Pause the timer", "HassPauseTimer", {"minutes": 1}, ("HassPauseTimer", {})),
        (
            "Turn off the shelf lamp",
            "HassTurnOff",
            {"name": "Shelf lamp", "domain": ["light"]},
            ("HassTurnOff", {"name": "Shelf lamp", "domain": ["switch"]}),
        ),
        (
            "How bright is the nightstand?",
            "HassLightSet",
            {"name": "Nightstand", "brightness": 50},
            ("GetLiveContext", {"name": "Nightstand"}),
        ),
        (
            "Set the heat to 70",
            None,
            {},
            ("HassClimateSetTemperature", {"name": "Thermostat", "temperature": 70}),
        ),
    ],
)
def test_repairs(utterance, tool, args, expected):
    calls, result = _run(utterance, tool, **args)
    assert calls == [expected]
    assert result.applied


@pytest.mark.parametrize("utterance", ["Turn off the lamp", "Turn on the lamp"])
def test_vague_lamp_asks(utterance):
    _, result = _run(utterance, "HassTurnOff", name="Shelf lamp")
    assert result.speech == "The Shelf lamp or the Side table lamp?"
    assert [e.name for e in result.options] == ["Shelf lamp", "Side table lamp"]


@pytest.mark.parametrize(
    "utterance",
    ["Turn off the bedroom TV", "hey, turn off the TV in the bedroom", "Turn off the bedroom TV, please"],
)
def test_other_room_is_refused(utterance):
    calls, result = _run(utterance, "HassTurnOff", name="TV")
    assert calls == []
    assert "Bedroom" in result.speech


@pytest.mark.parametrize(
    ("utterance", "tool", "args"),
    [
        ("Turn off the TV", "HassTurnOff", {"name": "TV"}),
        (
            "Can you turn on the nightstand?",
            "HassTurnOn",
            {"name": "Nightstand", "domain": ["light"]},
        ),
        (
            "Have the Roomba clean the bedroom",
            "HassVacuumCleanArea",
            {"name": "Roomba", "area": "Bedroom"},
        ),
        ("Set a 20 minute timer", "HassStartTimer", {"minutes": 20}),
        ("Mute the TV", "HassMediaPlayerMute", {"name": "TV"}),
    ],
)
def test_correct_calls_are_untouched(utterance, tool, args):
    calls, result = _run(utterance, tool, **args)
    assert calls == [(tool, args)]
    assert not result.applied
    assert result.speech is None


@pytest.mark.parametrize(
    "utterance",
    [
        "I'm so tired tonight",
        "It is 70 degrees outside today",
        "The Christmas tree looks nice",
        "Don't turn on the Christmas tree",
        "I think the thermostat guy is coming Tuesday",
        "Nice TV",
        "Turn the TV volume down to twenty percent",
        "Turn the TV volume up by ten",
    ],
)
def test_talk_never_becomes_an_action(utterance):
    calls, _ = _run(utterance, None)
    assert calls == []


@pytest.mark.parametrize(
    ("utterance", "tool", "args", "expected"),
    [
        (
            "Turn your volume down to seventy percent.",
            "HassSetVolume",
            {"name": "TV", "domain": ["media_player"], "volume_level": 70},
            ("HassSetVolume", {"name": "Satellite", "volume_level": 70}),
        ),
        (
            "Turn the speaker volume down to 75.",
            "HassSetVolume",
            {"volume_level": 75},
            ("HassSetVolume", {"name": "Satellite", "volume_level": 75}),
        ),
        (
            "Turn your volume up.",
            "HassSetVolumeRelative",
            {"name": "TV", "volume_step": "up"},
            ("HassSetVolumeRelative", {"name": "Satellite", "volume_step": "up"}),
        ),
        (
            "Turn the TV volume down.",
            None,
            {},
            ("HassSetVolumeRelative", {"name": "TV", "volume_step": "down"}),
        ),
        ("Start the timer up again.", "HassStartTimer", {}, ("HassUnpauseTimer", {})),
    ],
)
def test_volume_and_timer_wording(utterance, tool, args, expected):
    calls, result = _run(utterance, tool, **args)
    assert calls == [expected]
    assert result.applied


@pytest.mark.parametrize(
    ("utterance", "tool", "args"),
    [
        (
            "Turn the Party Time speaker volume down to 20",
            "HassSetVolume",
            {"name": "Party Time", "volume_level": 20},
        ),
        (
            "Set the speaker volume in the bedroom to 20",
            "HassSetVolume",
            {"name": "TV", "volume_level": 20},
        ),
        (
            "Turn the TV volume up by ten",
            "HassSetVolumeRelative",
            {"name": "TV", "volume_step": 10},
        ),
        (
            "Start the ten minute timer again",
            "HassStartTimer",
            {"minutes": 10},
        ),
    ],
)
def test_wording_that_must_not_be_rewritten(utterance, tool, args):
    _, result = _run(utterance, tool, **args)
    assert not {"own_speaker", "volume", "opposite"} & set(result.applied)


def test_own_speaker_passes_grounding_only_for_volume():
    args = {"name": "Satellite", "volume_level": 70}
    assert is_grounded("m__HassSetVolume", args, "turn your volume down to 70", HOME)
    assert not is_grounded(
        "m__HassSetVolume", args | {"name": "TV"}, "turn your volume down to 70", HOME
    )
    assert not is_grounded(
        "i__HassTurnOff", {"name": "Satellite"}, "turn your volume down", HOME
    )


@pytest.mark.parametrize(
    ("utterance", "tool", "args"),
    [
        ("Take the TV off mute", "HassMediaPlayerMute", {"name": "TV"}),
        ("Turn your volume up", "HassSetVolumeRelative", {"volume_step": "up"}),
        ("Set the heat to 70", None, {}),
        ("Turn the TV volume down", None, {}),
        ("How bright is the nightstand?", "HassLightSet", {"name": "Nightstand"}),
    ],
)
def test_guarding_twice_changes_nothing_more(utterance, tool, args):
    _, first = _run(utterance, tool, **args)
    second = guard_calls(first.calls, utterance, HOME, OFFERED)
    assert second.calls == first.calls
    assert not second.applied
