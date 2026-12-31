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


def _pipeline_class() -> type:
    return type(
        "Pipeline",
        (),
        {
            "wakeup": Mock(),
            "handle_voice_event": Mock(),
            "_tts_finished": Mock(),
            "stop_listening": Mock(),
            "handle_audio": Mock(),
        },
    )


def _woken(monkeypatch: pytest.MonkeyPatch, tmp_path):
    model = ModuleType("aioesphomeapi.model")
    model.VoiceAssistantEventType = _EventType
    api_pb2 = ModuleType("aioesphomeapi.api_pb2")
    api_pb2.VoiceAssistantRequest = lambda **kw: ("request", kw)
    events = ModuleType("linux_voice_assistant.events")
    events.LVAEvent = _LVAEvent
    standard = ModuleType("linux_voice_assistant.pipeline.standard")
    verification = ModuleType("linux_voice_assistant.pipeline.wake_word_verification")
    standard_cls = _pipeline_class()
    standard.StandardPipeline = standard_cls
    verification.WakeWordVerificationPipeline = _pipeline_class()
    for name, mod in (
        ("aioesphomeapi.model", model),
        ("aioesphomeapi.api_pb2", api_pb2),
        ("linux_voice_assistant.events", events),
        ("linux_voice_assistant.pipeline.standard", standard),
        ("linux_voice_assistant.pipeline.wake_word_verification", verification),
    ):
        monkeypatch.setitem(sys.modules, name, mod)
    from satellite.sayso.events import install_voice_handlers

    for p in ("a.wav", "f.wav", "u.wav"):
        (tmp_path / p).write_bytes(b"wav")
    original_event = standard_cls.handle_voice_event
    protocol = type(
        "P",
        (),
        {"handle_message": Mock(), "send_messages": Mock()},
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
    pipeline = standard_cls()
    pipeline.state = SimpleNamespace(muted=False)
    pipeline._pipeline_active = False
    pipeline._tts_played = False
    pipeline._is_streaming_audio = True
    pipeline.duck = Mock()
    pipeline.unduck = Mock()
    pipeline._emit = Mock()
    pipeline._start_audio_streaming = Mock()
    sat = SimpleNamespace(send_messages=Mock(), pipeline=pipeline)
    pipeline._connection = sat
    sat._sayso_wake_token = token = object()
    pipeline.wakeup(SimpleNamespace(wake_word="Koda"))
    return protocol, sat, pipeline, token, hook, original_event


def test_reject_aborts_the_run_and_drops_its_events(monkeypatch, tmp_path):
    protocol, sat, pipeline, token, hook, original_event = _woken(monkeypatch, tmp_path)
    protocol._sayso_reject_wake(sat, token, -20.0)
    sat.send_messages.assert_called_once_with([("request", {"start": False})])
    assert pipeline._pipeline_active is False and pipeline._is_streaming_audio is False
    hook.rearm.assert_called_once()
    pipeline.handle_voice_event(_EventType.VOICE_ASSISTANT_ERROR, {})
    original_event.assert_not_called()


def test_reject_after_stt_is_too_late(monkeypatch, tmp_path):
    protocol, sat, pipeline, token, hook, _ = _woken(monkeypatch, tmp_path)
    pipeline._sayso_stt_done = True
    protocol._sayso_reject_wake(sat, token, -20.0)
    sat.send_messages.assert_not_called()
    assert pipeline._pipeline_active is True


def test_reject_from_an_older_wake_is_ignored(monkeypatch, tmp_path):
    protocol, sat, _, _, hook, _ = _woken(monkeypatch, tmp_path)
    protocol._sayso_reject_wake(sat, object(), -20.0)
    sat.send_messages.assert_not_called()
    hook.rearm.assert_not_called()


class _KodaDuringWait:
    def __init__(self) -> None:
        self._callback = None

    def start(self, _ring, _sample_index, callback) -> None:
        self._callback = callback
        callback(-18.0)


def test_koda_reject_during_arbitration_wait_never_reaches_wakeup(caplog):
    from unittest.mock import MagicMock

    from satellite.sayso.wake.detection import Detection
    from satellite.sayso.wake.hook import SaySoExternalWakeHook
    from satellite.sayso.wake.test_handoff import (
        _FakeArbiter,
        _arb_satellite,
        _feed_loud_pcm,
        _wait_arbitration,
    )

    provider = MagicMock(available=True)
    provider.predict_window.return_value = None
    hook = SaySoExternalWakeHook(
        provider,
        preroll_ms=1000,
        wake_skip_ms=500,
        arbiter=_FakeArbiter(),
        koda_check=_KodaDuringWait(),
    )
    satellite = _arb_satellite()
    state = SimpleNamespace(satellite=satellite)
    hook.bind_satellite(lambda: satellite)
    hook.start()
    try:
        _feed_loud_pcm(hook, state)
        with caplog.at_level("INFO"):
            hook._on_detection(
                Detection(
                    phrase="SaySo",
                    confidence=0.9,
                    timestamp=0.0,
                    sample_index=hook._ring.end_index,
                )
            )
            _wait_arbitration(hook)
        assert satellite.wakeups == []
        assert any("Wake arbitration won but Koda" in r.message for r in caplog.records)
        decision_logs = [
            r for r in caplog.records if r.message.startswith("Wake arbitration energy=")
        ]
        assert len(decision_logs) == 1
        assert "koda_check_reject" in decision_logs[0].message
    finally:
        hook.shutdown()
