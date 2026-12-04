from __future__ import annotations

import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest

from satellite.sayso.config import SoundsCfg
from satellite.sayso.wake.hook import SaySoExternalWakeHook
from satellite.sayso.wake.stt_capture import SttAudioRecorder

WAKE_FLAG_SUBSCRIPTION = 1 << 3
WAKE_WORD_AUDIO_FEATURE = 1 << 7
PRE_DETECTION = 32000
POST_DETECTION = 16000
SPAN_SAMPLES = 19200
SPAN_BYTES = SPAN_SAMPLES * 2


class _EventType:
    VOICE_ASSISTANT_STT_END = 1
    VOICE_ASSISTANT_ERROR = 2
    VOICE_ASSISTANT_RUN_START = 3


class _LVAEvent:
    WAKE_WORD_DETECTED = "wake_word_detected"


class _Request:
    def __init__(self, start: bool = False, wake_word_phrase: str = "") -> None:
        self.start = start
        self.wake_word_phrase = wake_word_phrase
        self.audio_settings = SimpleNamespace(
            noise_suppression_level=0, auto_gain=0, volume_multiplier=0.0
        )

    def HasField(self, name: str) -> bool:
        return False


class _Subscribe:
    def __init__(self, subscribe: bool, flags: int) -> None:
        self.subscribe = subscribe
        self.flags = flags


def _sounds(tmp_path: Path) -> SoundsCfg:
    paths = [tmp_path / name for name in ("ack.wav", "failure.wav", "unavailable.wav")]
    for path in paths:
        path.write_bytes(b"wav")
    return SoundsCfg(wake=paths[0], failure=paths[1], unavailable=paths[2])


def _install(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    hook: SaySoExternalWakeHook | None,
    *,
    stt_capture=None,
    request_cls=_Request,
    subscribe_cls=_Subscribe,
):
    model = ModuleType("aioesphomeapi.model")
    model.VoiceAssistantEventType = _EventType
    api_pb2 = ModuleType("aioesphomeapi.api_pb2")
    api_pb2.VoiceAssistantRequest = request_cls
    api_pb2.SubscribeVoiceAssistantRequest = subscribe_cls
    events = ModuleType("linux_voice_assistant.events")
    events.LVAEvent = _LVAEvent
    monkeypatch.setitem(sys.modules, "aioesphomeapi.model", model)
    monkeypatch.setitem(sys.modules, "aioesphomeapi.api_pb2", api_pb2)
    monkeypatch.setitem(sys.modules, "linux_voice_assistant.events", events)

    from satellite.sayso.events import install_voice_handlers

    sent: list = []
    audio: list[bytes] = []

    class VoiceSatelliteProtocol:
        def __init__(self) -> None:
            self.state = SimpleNamespace(muted=False)
            self._pipeline_active = False
            self.supported_features = 0b1011

        def handle_message(self, msg):
            return []

        def handle_voice_event(self, event_type, data) -> None:
            return None

        def _tts_finished(self, *args, **kwargs) -> None:
            return None

        def stop(self) -> None:
            return None

        def duck(self) -> None:
            return None

        def _emit(self, *args) -> None:
            return None

        def _start_audio_streaming(self, phrase: str) -> None:
            self.send_messages([request_cls(start=True, wake_word_phrase=phrase)])
            self._is_streaming_audio = True

        def send_messages(self, msgs):
            sent.extend(msgs)

        def handle_audio(self, chunk: bytes, chunk2=None) -> None:
            audio.append(chunk)

    install_voice_handlers(
        VoiceSatelliteProtocol,
        _sounds(tmp_path),
        hook,
        stt_capture=stt_capture,
    )
    return VoiceSatelliteProtocol, sent, audio


def _hook(preroll_ms: int = 1000, wake_skip_ms: int = 500) -> SaySoExternalWakeHook:
    provider = MagicMock(available=True, predict_window=MagicMock(return_value=None))
    return SaySoExternalWakeHook(
        provider, preroll_ms=preroll_ms, wake_skip_ms=wake_skip_ms
    )


def _feed_detected_speech(hook: SaySoExternalWakeHook) -> None:
    state = SimpleNamespace(satellite=None)
    hook.feed_pcm(state, np.full(PRE_DETECTION, 1, dtype="<i2").tobytes())
    hook._detection_index = PRE_DETECTION
    hook.feed_pcm(state, np.full(POST_DETECTION, 2, dtype="<i2").tobytes())


def _wake(protocol_cls, satellite) -> None:
    protocol_cls.wakeup(satellite, SimpleNamespace(wake_word="Koda"))


def _subscribe(protocol_cls, subscribe: bool, flags: int):
    satellite = protocol_cls()
    list(satellite.handle_message(_Subscribe(subscribe, flags)))
    return satellite


def test_subscribe_with_wake_audio_flag_enables_mode(monkeypatch, tmp_path) -> None:
    protocol_cls, _, _ = _install(monkeypatch, tmp_path, _hook())

    satellite = _subscribe(protocol_cls, True, WAKE_FLAG_SUBSCRIPTION)

    assert satellite._sayso_wake_audio is True


@pytest.mark.parametrize(
    ("subscribe", "flags"),
    [(True, 4), (False, WAKE_FLAG_SUBSCRIPTION), (False, 0)],
)
def test_subscribe_without_wake_audio_flag_leaves_mode_off(
    monkeypatch, tmp_path, subscribe: bool, flags: int
) -> None:
    protocol_cls, _, _ = _install(monkeypatch, tmp_path, _hook())

    satellite = _subscribe(protocol_cls, subscribe, flags)

    assert satellite._sayso_wake_audio is False


def test_resubscribe_without_flag_clears_wake_audio_mode(monkeypatch, tmp_path) -> None:
    protocol_cls, _, _ = _install(monkeypatch, tmp_path, _hook())
    satellite = _subscribe(protocol_cls, True, WAKE_FLAG_SUBSCRIPTION)

    list(satellite.handle_message(_Subscribe(False, WAKE_FLAG_SUBSCRIPTION)))

    assert satellite._sayso_wake_audio is False


def test_feature_flags_advertise_wake_word_audio(monkeypatch, tmp_path) -> None:
    protocol_cls, _, _ = _install(monkeypatch, tmp_path, _hook())

    satellite = protocol_cls()

    assert satellite.supported_features & WAKE_WORD_AUDIO_FEATURE == WAKE_WORD_AUDIO_FEATURE
    assert satellite.supported_features == 0b1011 | WAKE_WORD_AUDIO_FEATURE


def test_wake_audio_mode_sends_span_then_command_without_primer(monkeypatch, tmp_path) -> None:
    hook = _hook()
    _feed_detected_speech(hook)
    protocol_cls, sent, audio = _install(monkeypatch, tmp_path, hook)
    satellite = _subscribe(protocol_cls, True, WAKE_FLAG_SUBSCRIPTION)
    sent.clear()

    _wake(protocol_cls, satellite)

    assert len(sent) == 1
    assert sent[0].start is True
    assert sent[0].wake_word_audio_bytes == SPAN_BYTES
    assert sent[0].wake_word_id == "koda"
    assert len(audio) == 2
    span = np.frombuffer(audio[0], dtype="<i2")
    assert span.size == SPAN_SAMPLES
    assert np.all(span == 1)
    command = np.frombuffer(audio[1], dtype="<i2")
    assert command.size == POST_DETECTION
    assert np.all(command == 2)


def test_wake_audio_mode_span_is_bytes_streamed_before_detection(monkeypatch, tmp_path) -> None:
    hook = _hook()
    _feed_detected_speech(hook)
    protocol_cls, sent, audio = _install(monkeypatch, tmp_path, hook)
    satellite = _subscribe(protocol_cls, True, WAKE_FLAG_SUBSCRIPTION)
    sent.clear()

    _wake(protocol_cls, satellite)

    assert sent[0].wake_word_audio_bytes == len(audio[0]) == 1200 * 16000 * 2 // 1000


def test_wake_audio_mode_off_keeps_primer_and_preroll(monkeypatch, tmp_path) -> None:
    hook = _hook(preroll_ms=1000, wake_skip_ms=500)
    _feed_detected_speech(hook)
    protocol_cls, sent, audio = _install(monkeypatch, tmp_path, hook)
    satellite = protocol_cls()

    _wake(protocol_cls, satellite)

    assert len(sent) == 1
    assert not hasattr(sent[0], "wake_word_audio_bytes")
    assert len(audio) == 2
    assert audio[0] == bytes(38400)
    flushed = np.frombuffer(audio[1], dtype="<i2")
    assert flushed.size == 8000 + POST_DETECTION
    assert np.all(flushed[:8000] == 1)
    assert np.all(flushed[8000:] == 2)


def test_wake_audio_mode_records_wake_audio_ms_in_capture(monkeypatch, tmp_path) -> None:
    hook = _hook()
    _feed_detected_speech(hook)
    capture = MagicMock()
    protocol_cls, _, _ = _install(monkeypatch, tmp_path, hook, stt_capture=capture)
    satellite = _subscribe(protocol_cls, True, WAKE_FLAG_SUBSCRIPTION)

    _wake(protocol_cls, satellite)

    assert capture.begin_command.call_args.kwargs["wake_audio_ms"] == 1200


def test_wake_audio_mode_off_records_zero_wake_audio_ms(monkeypatch, tmp_path) -> None:
    hook = _hook()
    _feed_detected_speech(hook)
    capture = MagicMock()
    protocol_cls, _, _ = _install(monkeypatch, tmp_path, hook, stt_capture=capture)

    _wake(protocol_cls, protocol_cls())

    assert capture.begin_command.call_args.kwargs["wake_audio_ms"] == 0


def test_stt_capture_sidecar_carries_wake_audio_ms(tmp_path) -> None:
    recorder = SttAudioRecorder(tmp_path, sample_rate=16000)
    recorder.start()
    recorder.begin_command("run-1", wake_audio_ms=1200)
    recorder.tap(np.zeros(160, dtype="<i2").tobytes())
    recorder.end_command("run-1", transcript="turn on the lamp")
    recorder.flush(timeout=2.0)
    recorder.stop()

    meta = json.loads((tmp_path / "commands" / "run-1.json").read_text())

    assert meta["wake_audio_ms"] == 1200


def test_real_protobuf_start_request_carries_wake_word_audio_bytes(
    monkeypatch, tmp_path
) -> None:
    api_pb2 = pytest.importorskip("aioesphomeapi.api_pb2")
    model = pytest.importorskip("aioesphomeapi.model")
    if "wake_word_audio_bytes" not in api_pb2.VoiceAssistantRequest.DESCRIPTOR.fields_by_name:
        pytest.skip("aioesphomeapi < 46 has no wake_word_audio_bytes field")

    events = ModuleType("linux_voice_assistant.events")
    events.LVAEvent = _LVAEvent
    monkeypatch.setitem(sys.modules, "linux_voice_assistant.events", events)
    from satellite.sayso.events import install_voice_handlers

    hook = _hook()
    _feed_detected_speech(hook)
    sent: list = []
    audio: list[bytes] = []

    class VoiceSatelliteProtocol:
        def __init__(self) -> None:
            self.state = SimpleNamespace(muted=False)
            self._pipeline_active = False
            self.supported_features = 0

        def handle_message(self, msg):
            return []

        def handle_voice_event(self, event_type, data) -> None:
            return None

        def _tts_finished(self, *args, **kwargs) -> None:
            return None

        def stop(self) -> None:
            return None

        def duck(self) -> None:
            return None

        def _emit(self, *args) -> None:
            return None

        def _start_audio_streaming(self, phrase: str) -> None:
            self.send_messages(
                [api_pb2.VoiceAssistantRequest(start=True, wake_word_phrase=phrase)]
            )
            self._is_streaming_audio = True

        def send_messages(self, msgs):
            sent.extend(msgs)

        def handle_audio(self, chunk: bytes, chunk2=None) -> None:
            audio.append(chunk)

    install_voice_handlers(VoiceSatelliteProtocol, _sounds(tmp_path), hook)
    satellite = VoiceSatelliteProtocol()
    list(
        satellite.handle_message(
            api_pb2.SubscribeVoiceAssistantRequest(
                subscribe=True, flags=WAKE_FLAG_SUBSCRIPTION
            )
        )
    )

    VoiceSatelliteProtocol.wakeup(satellite, SimpleNamespace(wake_word="Koda"))

    wire = api_pb2.VoiceAssistantRequest.FromString(sent[0].SerializeToString())
    command = model.VoiceAssistantCommand.from_pb(wire)
    assert command.start is True
    assert command.wake_word_phrase == "Koda"
    assert command.wake_word_audio is not None
    assert command.wake_word_audio.audio_bytes == SPAN_BYTES
    assert command.wake_word_audio.wake_word_id == "koda"
    assert command.audio_settings.volume_multiplier == 1.0
