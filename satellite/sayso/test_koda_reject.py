from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

from satellite.sayso.config import SoundsCfg


class _EventType:
    VOICE_ASSISTANT_STT_END = 1
    VOICE_ASSISTANT_ERROR = 2
    VOICE_ASSISTANT_RUN_START = 3


class _LVAEvent:
    WAKE_WORD_DETECTED = "wake_word_detected"
    IDLE = "idle"


def _woken(monkeypatch: pytest.MonkeyPatch, tmp_path):
    model = ModuleType("aioesphomeapi.model")
    model.VoiceAssistantEventType = _EventType
    api_pb2 = ModuleType("aioesphomeapi.api_pb2")
    api_pb2.VoiceAssistantRequest = lambda **kw: ("request", kw)
    events = ModuleType("linux_voice_assistant.events")
    events.LVAEvent = _LVAEvent
    for name, mod in (
        ("aioesphomeapi.model", model),
        ("aioesphomeapi.api_pb2", api_pb2),
        ("linux_voice_assistant.events", events),
    ):
        monkeypatch.setitem(sys.modules, name, mod)
    from satellite.sayso.events import install_voice_handlers

    for p in ("a.wav", "f.wav", "u.wav"):
        (tmp_path / p).write_bytes(b"wav")
    original_event = Mock()
    protocol = type(
        "P",
        (),
        {
            "wakeup": Mock(),
            "handle_voice_event": original_event,
            "_tts_finished": Mock(),
            "stop": Mock(),
        },
    )
    hook = Mock()
    install_voice_handlers(
        protocol,
        SoundsCfg(
            wake=tmp_path / "a.wav",
            failure=tmp_path / "f.wav",
            unavailable=tmp_path / "u.wav",
        ),
        hook,
    )
    sat = SimpleNamespace(
        state=SimpleNamespace(muted=False),
        _pipeline_active=False,
        _timer_finished=False,
        _timer_ring_start=None,
        duck=Mock(),
        unduck=Mock(),
        _emit=Mock(),
        _start_audio_streaming=Mock(),
        handle_audio=Mock(),
        send_messages=Mock(),
        _is_streaming_audio=True,
    )
    sat._sayso_wake_token = token = object()
    protocol.wakeup(sat, SimpleNamespace(wake_word="Koda"))
    return protocol, sat, token, hook, original_event


def test_reject_aborts_the_run_and_drops_its_events(monkeypatch, tmp_path):
    protocol, sat, token, hook, original_event = _woken(monkeypatch, tmp_path)
    protocol._sayso_reject_wake(sat, token, -20.0)
    sat.send_messages.assert_called_once_with([("request", {"start": False})])
    assert sat._pipeline_active is False and sat._is_streaming_audio is False
    hook.rearm.assert_called_once()
    protocol.handle_voice_event(sat, _EventType.VOICE_ASSISTANT_ERROR, {})
    original_event.assert_not_called()


def test_reject_after_stt_is_too_late(monkeypatch, tmp_path):
    protocol, sat, token, hook, _ = _woken(monkeypatch, tmp_path)
    sat._sayso_stt_done = True
    protocol._sayso_reject_wake(sat, token, -20.0)
    sat.send_messages.assert_not_called()
    assert sat._pipeline_active is True


def test_reject_from_an_older_wake_is_ignored(monkeypatch, tmp_path):
    protocol, sat, _, hook, _ = _woken(monkeypatch, tmp_path)
    protocol._sayso_reject_wake(sat, object(), -20.0)
    sat.send_messages.assert_not_called()
    hook.rearm.assert_not_called()
