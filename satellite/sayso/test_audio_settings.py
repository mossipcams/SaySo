from __future__ import annotations

import sys
from types import ModuleType
from unittest.mock import Mock

import pytest

from satellite.sayso.config import SoundsCfg
from satellite.sayso.test_events import _PipelineShape


class _EventType:
    VOICE_ASSISTANT_STT_END = 1
    VOICE_ASSISTANT_ERROR = 2
    VOICE_ASSISTANT_RUN_START = 3


class _FakeSettings:
    def __init__(self) -> None:
        self.noise_suppression_level = 0
        self.auto_gain = 0
        self.volume_multiplier = 0.0


class _FakeRequest:
    def __init__(self, start: bool = False, wake_word_phrase: str = "", audio_settings=None):
        self.start = start
        self.wake_word_phrase = wake_word_phrase
        self._has_settings = audio_settings is not None
        self.audio_settings = audio_settings if audio_settings is not None else _FakeSettings()

    def HasField(self, name: str) -> bool:
        return name == "audio_settings" and self._has_settings


def _sounds(tmp_path) -> SoundsCfg:
    paths = [tmp_path / name for name in ("ack.wav", "failure.wav", "unavailable.wav")]
    for path in paths:
        path.write_bytes(b"wav")
    return SoundsCfg(wake=paths[0], failure=paths[1], unavailable=paths[2])


def _install(monkeypatch: pytest.MonkeyPatch, tmp_path, api_pb2: ModuleType) -> tuple[type, list]:
    model = ModuleType("aioesphomeapi.model")
    model.VoiceAssistantEventType = _EventType
    events = ModuleType("linux_voice_assistant.events")
    events.LVAEvent = type("LVAEvent", (), {"WAKE_WORD_DETECTED": "wake_word_detected"})
    monkeypatch.setitem(sys.modules, "linux_voice_assistant.events", events)
    monkeypatch.setitem(sys.modules, "aioesphomeapi.model", model)
    monkeypatch.setitem(sys.modules, "aioesphomeapi.api_pb2", api_pb2)
    standard = ModuleType("linux_voice_assistant.pipeline.standard")
    standard.StandardPipeline = type("StandardPipeline", (_PipelineShape,), {})
    verification = ModuleType("linux_voice_assistant.pipeline.wake_word_verification")
    verification.WakeWordVerificationPipeline = type(
        "WakeWordVerificationPipeline", (_PipelineShape,), {}
    )
    monkeypatch.setitem(sys.modules, "linux_voice_assistant.pipeline.standard", standard)
    monkeypatch.setitem(
        sys.modules, "linux_voice_assistant.pipeline.wake_word_verification", verification
    )

    from satellite.sayso.events import install_voice_handlers

    sent: list = []
    protocol = type(
        "VoiceSatelliteProtocol",
        (),
        {
            "handle_message": Mock(),
            "send_messages": lambda self, msgs: sent.extend(msgs),
        },
    )
    install_voice_handlers(protocol, _sounds(tmp_path))
    return protocol, sent


def test_other_messages_pass_through(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    api_pb2 = ModuleType("aioesphomeapi.api_pb2")
    api_pb2.VoiceAssistantRequest = _FakeRequest
    protocol, sent = _install(monkeypatch, tmp_path, api_pb2)
    explicit = _FakeSettings()
    explicit.volume_multiplier = 2.0
    stop = _FakeRequest(start=False)
    preset = _FakeRequest(start=True, audio_settings=explicit)
    other = object()

    protocol().send_messages([stop, preset, other])

    assert sent == [stop, preset, other]
    assert stop.audio_settings.volume_multiplier == 0.0
    assert preset.audio_settings.volume_multiplier == 2.0
