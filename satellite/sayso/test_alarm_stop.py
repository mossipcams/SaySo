from __future__ import annotations

import sys
import time
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest

from satellite.sayso.alarm_stop import is_alarm_stop, ringing_timer_name_words
from satellite.sayso.test_events import (
    _EventType,
    _FakeMpvMediaPlayer,
    _LVAEvent,
    _PipelineShape,
    _install_v221,
    _sounds,
    _stub_thinking_led,
)


_INCIDENT_STOPS = (
    "Stop. Cancel.",
    "Stop the timer.",
    "In the timer.",
    "the timer.",
    "Coda, in the timer.",
    "Coda, stop the timer that's running.",
    "Stop the timer that's running currently.",
    "Shut off the timer that's going off.",
    "shut up",
    "Koda, shut up",
    "That's enough",
    "That\u2019s enough",
)

_REJECT_STOPS = (
    "turn off the living room TV",
    "set a three minute timer",
    "stop the music",
    "how long is left on the timer",
    "is the timer running",
)

_NOT_RINGING_STOPS = ("cancel the egg timer",)


@pytest.mark.parametrize("text", _INCIDENT_STOPS)
def test_incident_stop_phrases_match(text: str) -> None:
    assert is_alarm_stop(text) is True


@pytest.mark.parametrize("text", _REJECT_STOPS + _NOT_RINGING_STOPS)
def test_non_stop_phrases_do_not_match(text: str) -> None:
    assert is_alarm_stop(text) is False


def test_stop_phrase_with_ringing_timer_name() -> None:
    state = SimpleNamespace(
        timers=SimpleNamespace(
            ringing_timers=lambda: ["1"],
            timers={"1": SimpleNamespace(name="rice")},
        )
    )
    assert is_alarm_stop("cancel the rice timer", ringing_timer_name_words(state)) is True


def test_cancel_named_timer_not_ringing() -> None:
    state = SimpleNamespace(
        timers=SimpleNamespace(
            ringing_timers=lambda: ["1"],
            timers={"1": SimpleNamespace(name="kitchen")},
        )
    )
    assert is_alarm_stop("cancel the egg timer", ringing_timer_name_words(state)) is False


def _alarm_state(*, ringing: bool = True, timer_name: str = "kitchen"):
    timer_alarm = SimpleNamespace(
        ringing=ringing,
        stop_ringing=Mock(),
    )
    alarm_player = SimpleNamespace(duck=Mock(), unduck=Mock())
    timers = SimpleNamespace(
        ringing_timers=lambda: ["t1"] if ringing else [],
        timers={"t1": SimpleNamespace(name=timer_name)},
    )
    return SimpleNamespace(
        muted=False,
        timer_alarm=timer_alarm,
        alarm_player=alarm_player,
        timers=timers,
        tts_player=_FakeMpvMediaPlayer(),
    )


def _lva_unduck(self, owner: str = "conversation") -> None:
    alarm_player = getattr(self.state, "alarm_player", None)
    if alarm_player is not None:
        alarm_player.unduck(owner)


def _lva_tts_finished(self, pipeline_ended: bool = False) -> None:
    _lva_unduck(self)


def _bind_pipeline_duck(protocol, satellite) -> None:
    satellite.duck = lambda owner="conversation": protocol.duck(satellite, owner)

    def _unduck(owner: str = "conversation") -> None:
        alarm_player = getattr(satellite.state, "alarm_player", None)
        if alarm_player is not None:
            alarm_player.unduck(owner)

    satellite.unduck = _unduck


def _install_alarm_handlers(
    monkeypatch, sounds, wake_hook=None, *, aec_gate_ms=0.0, timer=None
):
    original_event = Mock()
    original_stop = Mock(side_effect=_lva_unduck)
    pipeline_attrs = {
        "handle_voice_event": original_event,
        "stop_listening": original_stop,
        "_tts_finished": _lva_tts_finished,
    }
    pipeline_cls = type("StandardPipeline", (_PipelineShape,), dict(pipeline_attrs))
    verification_cls = type(
        "WakeWordVerificationPipeline", (_PipelineShape,), dict(pipeline_attrs)
    )
    model = ModuleType("aioesphomeapi.model")
    model.VoiceAssistantEventType = _EventType
    events = ModuleType("linux_voice_assistant.events")
    events.LVAEvent = _LVAEvent
    standard = ModuleType("linux_voice_assistant.pipeline.standard")
    standard.StandardPipeline = pipeline_cls
    verification = ModuleType("linux_voice_assistant.pipeline.wake_word_verification")
    verification.WakeWordVerificationPipeline = verification_cls
    monkeypatch.setitem(sys.modules, "aioesphomeapi.model", model)
    monkeypatch.setitem(sys.modules, "linux_voice_assistant.events", events)
    monkeypatch.setitem(sys.modules, "linux_voice_assistant.pipeline.standard", standard)
    monkeypatch.setitem(
        sys.modules, "linux_voice_assistant.pipeline.wake_word_verification", verification
    )
    monkeypatch.setattr("satellite.sayso.events.threading.Timer", timer or Mock())
    from satellite.sayso.events import install_voice_handlers

    protocol = type(
        "VoiceSatelliteProtocol",
        (),
        {"handle_message": Mock(), "send_messages": Mock()},
    )
    install_voice_handlers(protocol, sounds, wake_hook, aec_gate_ms=aec_gate_ms)
    return pipeline_cls, original_event, original_stop


def _wakeup_satellite(monkeypatch, tmp_path, wake_hook=None):
    sounds = _sounds(tmp_path)
    protocol, original_event, original_stop = _install_alarm_handlers(
        monkeypatch, sounds, wake_hook
    )
    state = _alarm_state()
    satellite = SimpleNamespace(
        state=state,
        _pipeline_active=False,
        _tts_played=False,
        _connection=SimpleNamespace(send_messages=Mock()),
        _emit=Mock(),
        _start_audio_streaming=Mock(),
        handle_audio=Mock(),
        _sayso_vetoed=False,
    )
    _bind_pipeline_duck(protocol, satellite)
    return protocol, satellite, state, original_stop, original_event, wake_hook


def test_wake_alone_never_stops_ringing(monkeypatch, tmp_path) -> None:
    protocol, satellite, state, *_ = _wakeup_satellite(monkeypatch, tmp_path)
    protocol.wakeup(satellite, SimpleNamespace(wake_word="Koda"))
    state.timer_alarm.stop_ringing.assert_not_called()


def test_wake_ducks_alarm_silent(monkeypatch, tmp_path) -> None:
    protocol, satellite, state, *_ = _wakeup_satellite(monkeypatch, tmp_path)
    protocol.wakeup(satellite, SimpleNamespace(wake_word="Koda"))
    state.alarm_player.duck.assert_any_call("conversation", factor=0.0)
    assert state.alarm_player.duck.call_count >= 1


def test_stop_phrase_while_ringing_aborts_without_chime_or_thinking(
    monkeypatch, tmp_path
) -> None:
    start, stop = _stub_thinking_led(monkeypatch)
    wake_hook = MagicMock()
    protocol, satellite, state, original_stop, original_event, _ = _wakeup_satellite(
        monkeypatch, tmp_path, wake_hook
    )
    satellite._pipeline_active = True
    protocol.handle_voice_event(
        satellite,
        _EventType.VOICE_ASSISTANT_STT_END,
        {"text": "Koda, stop the timer"},
    )
    state.timer_alarm.stop_ringing.assert_called_once_with(report_idle=False)
    original_stop.assert_called_once_with(satellite)
    original_event.assert_not_called()
    assert satellite._sayso_vetoed is True
    assert len(state.tts_player.play_calls) == 0
    start.assert_not_called()
    stop.assert_called()
    wake_hook.rearm.assert_called_once_with()


def test_stop_phrase_while_not_ringing_is_normal_turn(
    monkeypatch, tmp_path
) -> None:
    start, _ = _stub_thinking_led(monkeypatch)
    wake_hook = MagicMock()
    protocol, satellite, state, original_stop, original_event, _ = _wakeup_satellite(
        monkeypatch, tmp_path, wake_hook
    )
    state.timer_alarm.ringing = False
    protocol.handle_voice_event(
        satellite,
        _EventType.VOICE_ASSISTANT_STT_END,
        {"text": "Koda, stop the timer"},
    )
    state.timer_alarm.stop_ringing.assert_not_called()
    original_stop.assert_not_called()
    original_event.assert_called()
    assert len(state.tts_player.play_calls) == 1
    start.assert_called_once()


def test_vetoed_run_drops_later_events(monkeypatch, tmp_path) -> None:
    protocol, satellite, state, _, original_event, _ = _wakeup_satellite(
        monkeypatch, tmp_path
    )
    satellite._sayso_vetoed = True
    protocol.handle_voice_event(satellite, _EventType.VOICE_ASSISTANT_ERROR, {})
    original_event.assert_not_called()


@pytest.mark.parametrize("text", _REJECT_STOPS)
def test_non_stop_transcript_continues_turn(monkeypatch, tmp_path, text: str) -> None:
    protocol, satellite, state, original_stop, _, _ = _wakeup_satellite(
        monkeypatch, tmp_path
    )
    protocol.handle_voice_event(
        satellite,
        _EventType.VOICE_ASSISTANT_STT_END,
        {"text": text},
    )
    state.timer_alarm.stop_ringing.assert_not_called()
    original_stop.assert_not_called()
    assert len(state.tts_player.play_calls) == 1


def _satellite_with_alarm(monkeypatch, tmp_path, wake_hook=None):
    sounds = _sounds(tmp_path)
    protocol, _, _ = _install_alarm_handlers(monkeypatch, sounds, wake_hook)
    state = _alarm_state()
    satellite = SimpleNamespace(
        state=state,
        _pipeline_active=False,
        _tts_played=False,
        _connection=SimpleNamespace(send_messages=Mock()),
        _emit=Mock(),
        _start_audio_streaming=Mock(),
        handle_audio=Mock(),
        _chime_rearm_pending=False,
    )
    _bind_pipeline_duck(protocol, satellite)
    protocol.wakeup(satellite, SimpleNamespace(wake_word="Koda"))
    state.alarm_player.duck.assert_called()
    state.alarm_player.duck.reset_mock()
    return protocol, satellite, state


def test_tts_finished_wrapper_does_not_unduck(monkeypatch, tmp_path) -> None:
    sounds = _sounds(tmp_path)
    bare_tts_finished = Mock()
    pipeline_attrs = {
        "handle_voice_event": Mock(),
        "stop_listening": Mock(side_effect=_lva_unduck),
        "_tts_finished": bare_tts_finished,
    }
    pipeline_cls = type("StandardPipeline", (_PipelineShape,), dict(pipeline_attrs))
    verification_cls = type(
        "WakeWordVerificationPipeline", (_PipelineShape,), dict(pipeline_attrs)
    )
    model = ModuleType("aioesphomeapi.model")
    model.VoiceAssistantEventType = _EventType
    events = ModuleType("linux_voice_assistant.events")
    events.LVAEvent = _LVAEvent
    standard = ModuleType("linux_voice_assistant.pipeline.standard")
    standard.StandardPipeline = pipeline_cls
    verification = ModuleType("linux_voice_assistant.pipeline.wake_word_verification")
    verification.WakeWordVerificationPipeline = verification_cls
    monkeypatch.setitem(sys.modules, "aioesphomeapi.model", model)
    monkeypatch.setitem(sys.modules, "linux_voice_assistant.events", events)
    monkeypatch.setitem(sys.modules, "linux_voice_assistant.pipeline.standard", standard)
    monkeypatch.setitem(
        sys.modules, "linux_voice_assistant.pipeline.wake_word_verification", verification
    )
    from satellite.sayso.events import install_voice_handlers

    protocol = type(
        "VoiceSatelliteProtocol",
        (),
        {"handle_message": Mock(), "send_messages": Mock()},
    )
    install_voice_handlers(protocol, sounds)
    state = _alarm_state()
    satellite = SimpleNamespace(
        state=state,
        _pipeline_active=False,
        _connection=SimpleNamespace(),
        _emit=Mock(),
    )
    _bind_pipeline_duck(protocol, satellite)
    pipeline_cls._tts_finished(satellite)
    bare_tts_finished.assert_called_once()
    state.alarm_player.unduck.assert_not_called()


def test_audible_again_after_tts_finished(monkeypatch, tmp_path) -> None:
    protocol, satellite, state = _satellite_with_alarm(monkeypatch, tmp_path)
    protocol._tts_finished(satellite)
    state.alarm_player.unduck.assert_called_with("conversation")


def test_audible_again_after_pipeline_error(monkeypatch, tmp_path) -> None:
    protocol, satellite, state = _satellite_with_alarm(monkeypatch, tmp_path)
    protocol.handle_voice_event(satellite, _EventType.VOICE_ASSISTANT_ERROR, {})
    state.alarm_player.unduck.assert_called_with("conversation")


def test_audible_again_after_empty_transcript(monkeypatch, tmp_path) -> None:
    protocol, satellite, state = _satellite_with_alarm(monkeypatch, tmp_path)
    protocol.handle_voice_event(
        satellite,
        _EventType.VOICE_ASSISTANT_STT_END,
        {"text": "   "},
    )
    state.alarm_player.unduck.assert_called_with("conversation")


def test_audible_again_after_stop_listening(monkeypatch, tmp_path) -> None:
    protocol, satellite, state = _satellite_with_alarm(monkeypatch, tmp_path)
    protocol.stop_listening(satellite)
    state.alarm_player.unduck.assert_called_with("conversation")


def test_audible_again_after_rejected_wake(monkeypatch, tmp_path) -> None:
    sounds = _sounds(tmp_path)
    model = ModuleType("aioesphomeapi.model")
    model.VoiceAssistantEventType = _EventType
    api_pb2 = ModuleType("aioesphomeapi.api_pb2")
    api_pb2.VoiceAssistantRequest = lambda **kw: ("request", kw)
    events = ModuleType("linux_voice_assistant.events")
    events.LVAEvent = type(
        "_LVAEventWithIdle",
        (_LVAEvent,),
        {"IDLE": "idle"},
    )
    standard = ModuleType("linux_voice_assistant.pipeline.standard")

    class _Pipeline(_PipelineShape):
        def unduck(self, owner: str = "conversation") -> None:
            _lva_unduck(self, owner)

    standard.StandardPipeline = _Pipeline
    verification = ModuleType("linux_voice_assistant.pipeline.wake_word_verification")
    verification.WakeWordVerificationPipeline = type(
        "WakeWordVerificationPipeline",
        (_PipelineShape,),
        {},
    )
    for name, mod in (
        ("aioesphomeapi.model", model),
        ("aioesphomeapi.api_pb2", api_pb2),
        ("linux_voice_assistant.events", events),
        ("linux_voice_assistant.pipeline.standard", standard),
        ("linux_voice_assistant.pipeline.wake_word_verification", verification),
    ):
        monkeypatch.setitem(sys.modules, name, mod)
    from satellite.sayso.events import install_voice_handlers

    protocol = type(
        "P",
        (),
        {"handle_message": Mock(), "send_messages": Mock()},
    )
    hook = MagicMock()
    install_voice_handlers(protocol, sounds, hook)
    state = _alarm_state()
    pipeline = _Pipeline()
    pipeline.state = state
    pipeline._pipeline_active = True
    pipeline._sayso_stt_done = False
    pipeline._sayso_run_requested = True
    pipeline._is_streaming_audio = True
    pipeline._emit = Mock()
    sat = SimpleNamespace(send_messages=Mock(), pipeline=pipeline)
    pipeline._connection = sat
    sat._sayso_wake_token = token = object()
    protocol._sayso_reject_wake(sat, token, 0.1)
    state.alarm_player.unduck.assert_called_with("conversation")


def test_audible_again_after_abandoned_wake(monkeypatch, tmp_path) -> None:
    wake_hook = MagicMock()
    sounds = _sounds(tmp_path)
    installed = _install_v221(monkeypatch, sounds, wake_hook)

    class _Player:
        def __init__(self) -> None:
            self._done_callback = Mock()

    protocol = installed.standard
    state = _alarm_state()
    state.tts_player = _Player()
    satellite = SimpleNamespace(
        state=state,
        _pipeline_active=False,
        _connection=SimpleNamespace(send_messages=Mock()),
        _emit=Mock(),
        _start_audio_streaming=Mock(),
        handle_audio=Mock(),
    )
    _bind_pipeline_duck(protocol, satellite)
    watchdogs: list = []

    class _Timer:
        def __init__(self, interval, fn):
            watchdogs.append(fn)

        def start(self):
            return None

    monkeypatch.setattr("satellite.sayso.events.threading.Timer", _Timer)
    protocol.wakeup(satellite, SimpleNamespace(wake_word="Koda"))
    watchdogs[0]()
    state.alarm_player.unduck.assert_called_with("conversation")


def test_audible_again_when_open_microphone_muted(monkeypatch, tmp_path) -> None:
    sounds = _sounds(tmp_path)
    deferred: list = []

    class _Timer:
        def __init__(self, interval, fn):
            deferred.append(fn)

        def start(self):
            return None

    monkeypatch.setattr("satellite.sayso.events.threading.Timer", _Timer)
    protocol, _, _ = _install_alarm_handlers(
        monkeypatch,
        sounds,
        MagicMock(),
        aec_gate_ms=500.0,
        timer=_Timer,
    )
    state = _alarm_state()
    state.tts_player = SimpleNamespace(
        _done_callback=None,
        _sayso_last_playback_end=time.monotonic(),
    )
    satellite = SimpleNamespace(
        state=state,
        _pipeline_active=False,
        _tts_played=False,
        _connection=SimpleNamespace(send_messages=Mock()),
        _emit=Mock(),
        _start_audio_streaming=Mock(),
        handle_audio=Mock(),
    )
    _bind_pipeline_duck(protocol, satellite)
    protocol.wakeup(satellite, SimpleNamespace(wake_word="Koda"))
    satellite.state.muted = True
    deferred[0]()
    state.alarm_player.unduck.assert_called_with("conversation")


def test_audible_again_when_open_microphone_pipeline_inactive(
    monkeypatch, tmp_path
) -> None:
    sounds = _sounds(tmp_path)
    deferred: list = []

    class _Timer:
        def __init__(self, interval, fn):
            deferred.append(fn)

        def start(self):
            return None

    monkeypatch.setattr("satellite.sayso.events.threading.Timer", _Timer)
    protocol, _, _ = _install_alarm_handlers(
        monkeypatch,
        sounds,
        MagicMock(),
        aec_gate_ms=500.0,
        timer=_Timer,
    )
    state = _alarm_state()
    state.tts_player = SimpleNamespace(
        _done_callback=None,
        _sayso_last_playback_end=time.monotonic(),
    )
    satellite = SimpleNamespace(
        state=state,
        _pipeline_active=False,
        _tts_played=False,
        _connection=SimpleNamespace(send_messages=Mock()),
        _emit=Mock(),
        _start_audio_streaming=Mock(),
        handle_audio=Mock(),
    )
    _bind_pipeline_duck(protocol, satellite)
    protocol.wakeup(satellite, SimpleNamespace(wake_word="Koda"))
    satellite._pipeline_active = False
    deferred[0]()
    state.alarm_player.unduck.assert_called_with("conversation")
