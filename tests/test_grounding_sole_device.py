from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st

from custom_components.sayso.grounding import (
    GroundingEntity,
    GroundingHome,
    _grounded_by_words,
    is_grounded,
)

_SPECS = {
    "light": ("light", None, "intent__HassTurnOn", "turn on the light", "Hue"),
    "switch": ("switch", None, "intent__HassTurnOn", "turn on the switch", "Kasa"),
    "fan": ("fan", None, "intent__HassTurnOn", "turn on the fan", "Dyson"),
    "lock": ("lock", None, "intent__HassTurnOn", "lock the lock", "Schlage"),
    "cover": ("blinds", "blind", "intent__HassTurnOn", "open the blinds", "Somfy"),
    "vacuum": ("vacuum", None, "vacuum__HassVacuumStart", "start the vacuum", "Roomba"),
    "climate": (
        "thermostat",
        None,
        "climate__HassClimateSetTemperature",
        "set the thermostat",
        "Ecobee",
    ),
    "media_player": (
        "tv",
        "tv",
        "media_player__HassMediaPause",
        "pause the tv",
        "Sonos",
    ),
    "valve": ("valve", None, "intent__HassTurnOn", "open the valve", "Moen"),
    "humidifier": (
        "humidifier",
        None,
        "humidifier__HassHumidifierMode",
        "run the humidifier",
        "Levoit",
    ),
    "water_heater": (
        "heater",
        None,
        "intent__HassTurnOn",
        "turn on the heater",
        "Rheem",
    ),
    "lawn_mower": (
        "mower",
        None,
        "lawn_mower__HassLawnMowerStartMowing",
        "start the mower",
        "Husqvarna",
    ),
    "scene": ("scene", None, "intent__HassTurnOn", "activate the scene", None),
    "button": ("button", None, "intent__HassTurnOn", "press the button", "Flic"),
}

_NAME_STYLES = ("contains", "plain", "brand")
_ROOM_LAYOUTS = ("same_room", "different_rooms", "no_room_in_utterance")


def _entity(entity_id, name, domain, area=None, device_id=None, device_class=None):
    return GroundingEntity(
        entity_id=entity_id,
        name=name,
        aliases=(),
        domain=domain,
        area=area,
        device_id=device_id,
        device_class=device_class,
    )


def _home(entities, satellite_device_id=None):
    return GroundingHome(
        entities=tuple(entities),
        areas={"Kitchen": (), "Bedroom": (), "Living Room": ()},
        satellite_area=None,
        satellite_device_id=satellite_device_id,
    )


def _name_for(domain, style):
    word, _, _, _, brand = _SPECS[domain]
    if style == "contains":
        return f"Kitchen {word.capitalize()}"
    if style == "brand" and brand:
        return brand
    return "Kitchen Thing"


@given(
    domain=st.sampled_from(sorted(_SPECS)),
    style=st.sampled_from(_NAME_STYLES),
)
@settings(max_examples=60)
def test_single_device_with_type_word_is_allowed(domain, style):
    word, device_class, tool, utterance, _ = _SPECS[domain]
    name = _name_for(domain, style)
    home = _home(
        [_entity(f"{domain}.one", name, domain, "Kitchen", device_class=device_class)]
    )
    assert is_grounded(tool, {"name": name}, utterance, home) is True


@given(
    domain=st.sampled_from(sorted(_SPECS)),
    style=st.sampled_from(_NAME_STYLES),
    layout=st.sampled_from(_ROOM_LAYOUTS),
)
@settings(max_examples=90)
def test_two_devices_matches_today(domain, style, layout):
    word, device_class, tool, utterance, _ = _SPECS[domain]
    first = _entity(
        f"{domain}.one",
        _name_for(domain, style),
        domain,
        "Kitchen",
        device_class=device_class,
    )
    second = _entity(
        f"{domain}.two",
        f"Bedroom {word.capitalize()}",
        domain,
        "Bedroom",
        device_class=device_class,
    )
    home = _home([first, second])
    if layout == "same_room":
        second = _entity(
            f"{domain}.two",
            f"Other {word.capitalize()}",
            domain,
            "Kitchen",
            device_class=device_class,
        )
        home = _home([first, second])
        utterance = f"turn on the {word} in the kitchen"
    elif layout == "different_rooms":
        utterance = f"turn on the {word}"
    else:
        second = _entity(
            f"{domain}.two",
            f"Other {word.capitalize()}",
            domain,
            "Kitchen",
            device_class=device_class,
        )
        home = _home([first, second])
        utterance = f"turn on the {word}"
    assert is_grounded(
        tool, {"name": first.name}, utterance, home
    ) == _grounded_by_words(tool, {"name": first.name}, utterance, home)
    if domain == "lock" and style == "brand":
        assert is_grounded(tool, {"name": first.name}, utterance, home) is False
    if domain == "cover" and style == "brand":
        assert is_grounded(tool, {"name": first.name}, utterance, home) is False


@given(
    domain=st.sampled_from(sorted(_SPECS)),
    style=st.sampled_from(_NAME_STYLES),
)
@settings(max_examples=60)
def test_today_passing_still_passes(domain, style):
    word, device_class, tool, _, _ = _SPECS[domain]
    name = _name_for(domain, style)
    home = _home(
        [_entity(f"{domain}.one", name, domain, "Kitchen", device_class=device_class)]
    )
    utterance = f"turn on the {name}"
    assert _grounded_by_words(tool, {"name": name}, utterance, home) is True
    assert is_grounded(tool, {"name": name}, utterance, home) is True


def test_blinds_word_does_not_fit_garage_door():
    home = _home(
        [_entity("cover.garage", "Garage", "cover", "Kitchen", device_class="garage")]
    )
    assert (
        is_grounded("intent__HassTurnOff", {"name": "Garage"}, "close the blinds", home)
        is False
    )


def test_close_garage_door_phrase_fits_garage_cover():
    home = _home(
        [_entity("cover.garage", "Main", "cover", "Kitchen", device_class="garage")]
    )
    assert (
        is_grounded(
            "intent__HassTurnOff", {"name": "Main"}, "close the garage door", home
        )
        is True
    )


def test_tv_word_does_not_fit_speaker():
    home = _home(
        [
            _entity(
                "media_player.speaker",
                "Speaker",
                "media_player",
                device_class="speaker",
            )
        ]
    )
    assert (
        is_grounded(
            "media_player__HassMediaPause", {"name": "Speaker"}, "pause the tv", home
        )
        is False
    )


def test_unknown_class_media_player_fits_tv_word():
    home = _home([_entity("media_player.living", "Living Room", "media_player")])
    assert (
        is_grounded(
            "media_player__HassMediaPause",
            {"name": "Living Room"},
            "pause the tv",
            home,
        )
        is True
    )


def test_fan_light_is_a_light_not_a_fan():
    home = _home([_entity("fan.ceil", "Ceiling", "fan")])
    assert (
        is_grounded(
            "intent__HassTurnOn", {"name": "Ceiling"}, "turn on the fan light", home
        )
        is False
    )


def test_pause_roomba_with_media_tool_on_only_tv():
    home = _home(
        [
            _entity("media_player.tv", "TV", "media_player", device_class="tv"),
            _entity("vacuum.roomba", "Roomba", "vacuum"),
        ]
    )
    assert (
        is_grounded(
            "media_player__HassMediaPause", {"name": "TV"}, "pause the Roomba", home
        )
        is False
    )


def test_wrong_room_blocks_even_when_only_device_in_home():
    home = _home([_entity("light.kitchen", "Kitchen Pendant", "light", "Kitchen")])
    assert (
        is_grounded(
            "intent__HassTurnOn",
            {"name": "Kitchen Pendant"},
            "turn on the light in the bedroom",
            home,
        )
        is False
    )


def test_light_in_garage_area_name_not_blocked_by_cover_words():
    home = _home(
        [
            _entity("light.garage", "Garage Light", "light", "Garage"),
            _entity(
                "cover.garage", "Garage Door", "cover", "Garage", device_class="garage"
            ),
        ],
    )
    home = GroundingHome(
        entities=home.entities,
        areas={"Kitchen": (), "Garage": (), "Bedroom": ()},
        satellite_area=None,
        satellite_device_id=None,
    )
    assert (
        is_grounded(
            "intent__HassTurnOn",
            {"name": "Garage Light"},
            "turn on the light in the garage",
            home,
        )
        is True
    )


def test_satellite_own_device_blocked():
    home = _home(
        [
            _entity(
                "media_player.sat",
                "Satellite Speaker",
                "media_player",
                device_id="sat1",
                device_class="speaker",
            )
        ],
        satellite_device_id="sat1",
    )
    assert (
        is_grounded(
            "media_player__HassMediaPause",
            {"name": "Satellite Speaker"},
            "pause the speaker",
            home,
        )
        is False
    )


def test_satellite_does_not_count_against_other_media_player():
    home = _home(
        [
            _entity(
                "media_player.sat",
                "Satellite",
                "media_player",
                device_id="sat1",
                device_class="speaker",
            ),
            _entity(
                "media_player.tv",
                "Living TV",
                "media_player",
                device_class="tv",
            ),
        ],
        satellite_device_id="sat1",
    )
    assert (
        is_grounded(
            "media_player__HassMediaPause",
            {"name": "Living TV"},
            "pause the tv",
            home,
        )
        is True
    )


def test_unlock_blocked():
    home = _home([_entity("lock.front", "Front", "lock")])
    assert (
        is_grounded("intent__HassTurnOff", {"name": "Front"}, "unlock the lock", home)
        is False
    )


def test_garage_opening_blocked_and_closing_allowed():
    home = _home(
        [_entity("cover.garage", "Garage Entry Door", "cover", device_class="garage")]
    )
    assert (
        is_grounded(
            "intent__HassTurnOn", {"name": "Garage Entry Door"}, "open the garage", home
        )
        is False
    )
    assert (
        is_grounded(
            "intent__HassTurnOff",
            {"name": "Garage Entry Door"},
            "close the garage",
            home,
        )
        is True
    )


def test_cover_set_position_allowed_for_blind():
    home = _home([_entity("cover.bed", "Bedroom", "cover", device_class="blind")])
    assert (
        is_grounded(
            "intent__HassSetPosition",
            {"name": "Bedroom"},
            "set the blinds to fifty percent",
            home,
        )
        is True
    )


def test_switch_named_porch_light_blocks_only_light():
    home = _home(
        [
            _entity("light.kitchen", "Kitchen Pendant", "light"),
            _entity("switch.porch", "Porch Light", "switch"),
        ]
    )
    assert (
        is_grounded(
            "intent__HassTurnOn", {"name": "Kitchen Pendant"}, "turn on the light", home
        )
        is False
    )


def test_ceiling_fan_light_switch_not_rival_of_fan():
    home = _home(
        [
            _entity("fan.living", "Living Fan", "fan"),
            _entity("switch.ceil", "Ceiling Fan Light", "switch"),
        ]
    )
    assert (
        is_grounded(
            "intent__HassTurnOn", {"name": "Living Fan"}, "turn on the fan", home
        )
        is True
    )


def test_lights_named_while_media_tool_targets_only_tv():
    home = _home(
        [
            _entity("light.living", "Living Room Lights", "light"),
            _entity("media_player.tv", "TV", "media_player", device_class="tv"),
        ]
    )
    assert (
        is_grounded(
            "media_player__HassMediaPause", {"name": "TV"}, "pause the lights", home
        )
        is False
    )


def test_only_device_in_said_room_allowed():
    home = _home(
        [
            _entity("light.kitchen", "Kitchen Pendant", "light", "Kitchen"),
            _entity("light.bedroom", "Bedroom Pendant", "light", "Bedroom"),
        ]
    )
    assert (
        is_grounded(
            "intent__HassTurnOn",
            {"name": "Kitchen Pendant"},
            "turn on the light in the kitchen",
            home,
        )
        is True
    )


def test_switch_verb_does_not_count_as_type_word():
    home = _home([_entity("switch.one", "Kitchen Outlet", "switch")])
    assert (
        is_grounded(
            "intent__HassTurnOff",
            {"name": "Kitchen Outlet"},
            "switch off",
            home,
        )
        is False
    )


def test_switch_noun_still_counts_in_phrase():
    home = _home([_entity("switch.outlet", "Hall", "switch")])
    assert (
        is_grounded("intent__HassTurnOn", {"name": "Hall"}, "turn the switch on", home)
        is True
    )


def test_generic_tool_domain_argument_ignored_for_sole_path():
    home = _home([_entity("media_player.tv", "TV", "media_player", device_class="tv")])
    assert (
        is_grounded(
            "intent__HassTurnOff",
            {"name": "TV", "domain": ["media_player"]},
            "turn it off",
            home,
        )
        is False
    )


def test_unknown_cover_generic_word_blocked_for_sole_rule():
    home = _home([_entity("cover.myq", "MyQ", "cover")])
    assert (
        is_grounded("intent__HassTurnOn", {"name": "MyQ"}, "open the cover", home)
        is False
    )
    home = _home([_entity("cover.bed", "Bedroom", "cover", device_class="blind")])
    assert (
        is_grounded("intent__HassTurnOn", {"name": "Bedroom"}, "open the blinds", home)
        is True
    )


def test_non_device_type_words_block_wrong_domain():
    home = _home(
        [_entity("media_player.tv", "Frame", "media_player", device_class="tv")]
    )
    assert (
        is_grounded(
            "media_player__HassMediaPause", {"name": "Frame"}, "pause the timer", home
        )
        is False
    )
    assert (
        is_grounded(
            "media_player__HassMediaPause", {"name": "Frame"}, "pause the tv", home
        )
        is True
    )
    home = _home([_entity("climate.eco", "Ecobee", "climate")])
    assert (
        is_grounded(
            "climate__HassClimateSetTemperature",
            {"name": "Ecobee"},
            "set the oven to 350",
            home,
        )
        is False
    )


def test_switch_off_phrases_are_not_type_words():
    home = _home([_entity("switch.heat", "Kasa", "switch")])
    assert (
        is_grounded(
            "intent__HassTurnOff",
            {"name": "Kasa"},
            "hey switch off the heater",
            home,
        )
        is False
    )
    assert (
        is_grounded(
            "intent__HassTurnOff",
            {"name": "Kasa"},
            "switch the heater off",
            home,
        )
        is False
    )
    home = _home([_entity("switch.hall", "Hall", "switch")])
    assert (
        is_grounded("intent__HassTurnOn", {"name": "Hall"}, "turn the switch on", home)
        is True
    )


def test_light_and_scene_names_do_not_rival_only_tv():
    home = _home(
        [
            _entity("media_player.tv", "TV", "media_player", device_class="tv"),
            _entity("light.back", "Living Room TV Backlight", "light"),
            _entity("scene.time", "TV Time", "scene"),
        ]
    )
    assert (
        is_grounded(
            "media_player__HassMediaPause", {"name": "TV"}, "pause the tv", home
        )
        is True
    )
    home = _home(
        [
            _entity("light.kitchen", "Kitchen Pendant", "light"),
            _entity("switch.porch", "Porch Light", "switch"),
        ]
    )
    assert (
        is_grounded(
            "intent__HassTurnOn", {"name": "Kitchen Pendant"}, "turn on the light", home
        )
        is False
    )


def test_sensor_lock_battery_not_rival_of_lock():
    home = _home(
        [
            _entity("lock.front", "Front Door", "lock"),
            _entity("sensor.bat", "Front Door Lock Battery", "sensor"),
        ]
    )
    assert (
        is_grounded("intent__HassTurnOn", {"name": "Front Door"}, "lock the lock", home)
        is True
    )
