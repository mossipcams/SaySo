
from __future__ import annotations

import sys
import time
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest

import sayso.process_audio as process_audio_module
from sayso.process_audio import (
    TARGET_RATE,
    NativeClipTally,
    _ResamplingRecorder,
    install_native_rate_capture,
    install_wake_audio_path,
)
from sayso.wake.detection import Detection
from sayso.wake.capture import gain_scalar_from_db
from sayso.wake.hook import SaySoExternalWakeHook
from sayso.wake.livekit import HOP_SAMPLES, WINDOW_SAMPLES


@pytest.fixture(autouse=True)
def _upstream_microphone(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    class ReconnectingRecorder:
        def __init__(self, mic, n_channels, block_size, activity) -> None:
            self._mic = mic
            self._n_channels = n_channels
            self._block_size = block_size
            self._activity = activity
            self._next_mic = mic

        def _refresh_mic(self) -> None:
            self._mic = self._next_mic

    microphone = ModuleType("linux_voice_assistant.microphone")
    microphone.ReconnectingRecorder = ReconnectingRecorder
    monkeypatch.setitem(sys.modules, "linux_voice_assistant.microphone", microphone)
    return microphone


def _v221_satellite(*, active: bool = False, streaming: bool = False) -> SimpleNamespace:
    pipeline = SimpleNamespace(
        active=active,
        _is_streaming_audio=streaming,
        wakeup=MagicMock(),
        handle_audio=MagicMock(),
    )
    return SimpleNamespace(pipeline=pipeline)


def _install_external_wake_module(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    external_wake = ModuleType("linux_voice_assistant.external_wake")
    external_wake.set_provider = MagicMock()
    package = ModuleType("linux_voice_assistant")
    package.__path__ = []
    monkeypatch.setitem(sys.modules, "linux_voice_assistant", package)
    monkeypatch.setitem(sys.modules, "linux_voice_assistant.external_wake", external_wake)
    return external_wake.set_provider


def test_install_wake_audio_path_registers_external_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    set_provider = _install_external_wake_module(monkeypatch)
    hook = SaySoExternalWakeHook(MagicMock(available=True, predict_window=MagicMock(return_value=None)))
    lva_main = SimpleNamespace(run=Mock())
    install_wake_audio_path(lva_main, hook)
    set_provider.assert_called_once_with(hook.feed_pcm)


def test_external_wake_hook_forwards_detection_to_satellite_wakeup() -> None:
    provider = MagicMock(available=True)
    provider.predict_window.return_value = Detection("hey sayso", 0.9, 1.0)
    hook = SaySoExternalWakeHook(provider)
    satellite = _v221_satellite()
    state = SimpleNamespace(satellite=satellite)
    hook.start()
    try:
        chunk = np.zeros(512, dtype="<i2").tobytes()
        samples_needed = WINDOW_SAMPLES + HOP_SAMPLES
        fed = 0
        while fed < samples_needed:
            hook.feed_pcm(state, chunk)
            fed += 512
            time.sleep(0.01)
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline and not satellite.pipeline.wakeup.called:
            time.sleep(0.01)
    finally:
        hook.shutdown()

    satellite.pipeline.wakeup.assert_called()
    assert satellite.pipeline.wakeup.call_args.args[0].wake_word == "hey sayso"


def test_external_wake_hook_does_not_reset_while_suspended() -> None:
    provider = MagicMock(available=True)
    provider.predict_window.return_value = None
    hook = SaySoExternalWakeHook(provider)
    hook.suspend()
    pcm = np.zeros(512, dtype="<i2").tobytes()
    hook.feed_pcm(SimpleNamespace(satellite=None), pcm)
    provider.predict_window.assert_not_called()


def test_install_wake_audio_path_exits_on_upstream_system_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_external_wake_module(monkeypatch)
    terminate = Mock()
    monkeypatch.setattr(process_audio_module.os, "_exit", terminate)
    hook = SaySoExternalWakeHook(MagicMock(available=True, predict_window=MagicMock(return_value=None)))
    lva_main = SimpleNamespace(run=Mock(side_effect=SystemExit(1)))
    install_wake_audio_path(lva_main, hook)

    lva_main.run()

    terminate.assert_called_once_with(1)


class _FakeRecorder:
    def __init__(self, rate: int, channels: int, block: int) -> None:
        self.rate = rate
        self.channels = channels
        self.block = block
        self.requested: list[int] = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def record(self, numframes: int) -> Any:
        self.requested.append(numframes)
        return np.zeros((numframes, self.channels), dtype=np.float32)


def test_recorder_opens_at_native_rate_and_outputs_16k() -> None:
    inner = _FakeRecorder(44100, 1, 1024)
    rec = _ResamplingRecorder(inner, native_rate=44100, channels=1, gain=1.0)
    out = rec.record(160)
    assert out.shape == (160, 1)
    assert inner.requested and inner.requested[0] >= 441


def test_recorder_returns_exactly_the_frames_requested_every_call() -> None:
    inner = _FakeRecorder(44100, 1, 1024)
    rec = _ResamplingRecorder(inner, native_rate=44100, channels=1, gain=1.0)
    for _ in range(50):
        assert rec.record(160).shape == (160, 1)


def test_recorder_reads_native_frames_not_output_frames() -> None:
    inner = _FakeRecorder(44100, 1, 1024)
    rec = _ResamplingRecorder(inner, native_rate=44100, channels=1, gain=1.0)
    rec.record(160)
    assert sum(inner.requested) >= 441


def test_recorder_passthrough_when_already_16k() -> None:
    inner = _FakeRecorder(16000, 1, 1024)
    rec = _ResamplingRecorder(inner, native_rate=16000, channels=1, gain=1.0)
    out = rec.record(320)
    assert out.shape == (320, 1)


@pytest.mark.parametrize("gain_db", [0.0, 6.0])
def test_recorder_raw_sink_receives_pre_gain_bytes(gain_db: float) -> None:
    class _QuietRecorder(_FakeRecorder):
        def record(self, numframes: int) -> Any:
            return np.full((numframes, 1), 0.25, dtype=np.float32)

    raw_blocks: list[bytes] = []
    rec = _ResamplingRecorder(
        _QuietRecorder(16000, 1, 320),
        native_rate=16000,
        channels=1,
        gain=gain_scalar_from_db(gain_db),
        raw_sink=raw_blocks.append,
    )
    out = rec.record(320)
    raw_pcm = b"".join(raw_blocks)
    expected = np.full(320, round(0.25 * 32767), dtype="<i2").tobytes()
    assert raw_pcm == expected
    processed_pcm = np.rint(out * 32767).astype("<i2").tobytes()
    if gain_db > 0:
        assert raw_pcm != processed_pcm
    else:
        assert raw_pcm == processed_pcm


def test_recorder_raw_path_needs_no_resampler_at_16k() -> None:
    raw_sink = Mock()
    rec = _ResamplingRecorder(
        _FakeRecorder(16000, 1, 320),
        native_rate=16000,
        channels=1,
        gain=1.0,
        raw_sink=raw_sink,
    )
    assert rec._raw_resampler is None
    assert rec._resamplers is None
    rec.record(320)
    raw_sink.assert_called_once_with(np.zeros(320, dtype="<i2").tobytes())


def test_shared_native_clip_tally_counts_gain_clips() -> None:
    class _LoudRecorder(_FakeRecorder):
        def record(self, numframes: int) -> Any:
            return np.full((numframes, 1), 0.9, dtype=np.float32)

    tally = NativeClipTally()
    rec = _ResamplingRecorder(
        _LoudRecorder(16000, 1, 320),
        native_rate=16000,
        channels=1,
        gain=4.0,
        native_clip_tally=tally,
    )
    rec.record(320)
    assert rec.clip_events == 1
    assert tally.count == 1


def test_fixed_gain_is_applied_and_clipping_counted() -> None:
    class _LoudRecorder(_FakeRecorder):
        def record(self, numframes: int) -> Any:
            return np.full((numframes, 1), 0.9, dtype=np.float32)

    rec = _ResamplingRecorder(
        _LoudRecorder(16000, 1, 320), native_rate=16000, channels=1, gain=4.0
    )
    out = rec.record(320)
    assert float(np.max(out)) <= 1.0
    assert rec.clip_events == 1


def test_gain_is_not_applied_by_the_audio_server() -> None:
    rec = _ResamplingRecorder(
        _FakeRecorder(16000, 1, 320), native_rate=16000, channels=1, gain=2.0
    )
    rec._recorder.record = lambda n: np.full((n, 1), 0.25, dtype=np.float32)
    out = rec.record(320)
    assert np.allclose(out, 0.5)


def test_install_wraps_process_audio_and_forces_native_recorder_rate() -> None:
    recorded_rates: list[int] = []
    channels_seen: list[int] = []

    class _Mic:
        name = "snowball"

        def recorder(self, samplerate, channels, blocksize):
            recorded_rates.append(samplerate)
            channels_seen.append(channels)
            return _FakeRecorder(samplerate, channels, blocksize)

    def fake_process_audio(state, mic, blocksize, microphone_activity):
        with mic.recorder(samplerate=16000, channels=state.channels, blocksize=blocksize) as mic_in:
            mic_in.record(blocksize)
        state.calls.append(blocksize)
        state.activities.append(microphone_activity)

    lva_main = ModuleType("linux_voice_assistant.__main__")
    lva_main.process_audio = fake_process_audio

    install_native_rate_capture(
        lva_main, capture_rate=44100, gain_db=0.0, channels=1
    )

    state = SimpleNamespace(channels=1, calls=[], activities=[])
    activity = object()
    lva_main.process_audio(state, _Mic(), 1024, activity)

    assert recorded_rates == [44100]
    assert channels_seen == [1]
    assert state.calls == [1024]
    assert state.activities == [activity]


def test_install_restores_original_recorder_after_run() -> None:
    class _Mic:
        name = "snowball"

        def __init__(self) -> None:
            self._orig = Mock(return_value=_FakeRecorder(16000, 1, 1024))

        def recorder(self, *args, **kwargs):
            return self._orig(*args, **kwargs)

    def fake_process_audio(state, mic, blocksize, microphone_activity):
        return None

    lva_main = ModuleType("linux_voice_assistant.__main__")
    lva_main.process_audio = fake_process_audio
    install_native_rate_capture(lva_main, capture_rate=44100, gain_db=0.0, channels=1)

    mic = _Mic()
    original = mic.recorder
    lva_main.process_audio(SimpleNamespace(), mic, 1024, object())
    assert mic.recorder == original


class _FakeServerState:

    def __init__(self) -> None:
        self.mic_volume = 100
        self.mic_auto_gain = 0
        self.mic_noise_suppression = 0
        self.preferences = SimpleNamespace(
            mic_volume=100, mic_auto_gain=0, mic_noise_suppression=0
        )
        self.saved = 0

    def persist_mic_volume(self, volume: float) -> None:
        self.mic_volume = int(volume)
        self.preferences.mic_volume = int(volume)
        self.saved += 1

    def persist_mic_gain(self, gain: float) -> None:
        self.mic_auto_gain = int(gain)
        self.preferences.mic_auto_gain = int(gain)
        self.saved += 1

    def persist_mic_noise(self, noise: float) -> None:
        self.mic_noise_suppression = int(noise)
        self.preferences.mic_noise_suppression = int(noise)
        self.saved += 1


def _install_and_pin(*, auto_gain: int = 0, noise_suppression: int = 0) -> _FakeServerState:
    lva_main = ModuleType("linux_voice_assistant.__main__")
    lva_main.process_audio = lambda state, mic, blocksize, microphone_activity: None
    install_native_rate_capture(
        lva_main,
        capture_rate=44100,
        gain_db=0.0,
        channels=1,
        auto_gain=auto_gain,
        noise_suppression=noise_suppression,
    )
    state = _FakeServerState()
    lva_main.process_audio(state, SimpleNamespace(recorder=Mock()), 1024, object())
    return state


def test_mic_volume_is_pinned_so_upstream_gain_multiply_is_a_no_op() -> None:
    state = _install_and_pin()
    assert state.mic_volume == 100
    assert max(0.1, min(1.0, state.mic_volume / 100.0)) == 1.0


def test_home_assistant_cannot_change_the_pinned_audio_settings() -> None:
    state = _install_and_pin(auto_gain=0, noise_suppression=0)

    state.persist_mic_volume(30)
    state.persist_mic_gain(15)
    state.persist_mic_noise(4)

    assert state.mic_volume == 100
    assert state.preferences.mic_auto_gain == 0
    assert state.preferences.mic_noise_suppression == 0
    assert state.preferences.mic_volume == 100


def test_configured_agc_and_ns_are_what_upstream_reads() -> None:
    state = _install_and_pin(auto_gain=3, noise_suppression=2)
    assert state.preferences.mic_auto_gain == 3
    assert state.preferences.mic_noise_suppression == 2
    state.persist_mic_gain(31)
    assert state.preferences.mic_auto_gain == 3


def test_install_fails_loudly_when_upstream_recorder_class_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "linux_voice_assistant.microphone", ModuleType("linux_voice_assistant.microphone"))
    lva_main = ModuleType("linux_voice_assistant.__main__")
    lva_main.process_audio = lambda state, mic, blocksize, microphone_activity: None
    with pytest.raises(ImportError):
        install_native_rate_capture(lva_main, capture_rate=44100, gain_db=0.0, channels=1)


def test_install_fails_loudly_when_upstream_refresh_hook_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class ReconnectingRecorder:
        pass

    microphone = ModuleType("linux_voice_assistant.microphone")
    microphone.ReconnectingRecorder = ReconnectingRecorder
    monkeypatch.setitem(sys.modules, "linux_voice_assistant.microphone", microphone)
    lva_main = ModuleType("linux_voice_assistant.__main__")
    lva_main.process_audio = lambda state, mic, blocksize, microphone_activity: None
    with pytest.raises(AttributeError):
        install_native_rate_capture(lva_main, capture_rate=44100, gain_db=0.0, channels=1)


def test_reconnect_after_device_refresh_rewraps_the_new_recorder(
    _upstream_microphone: ModuleType,
) -> None:
    lva_main = ModuleType("linux_voice_assistant.__main__")
    lva_main.process_audio = lambda state, mic, blocksize, microphone_activity: None
    install_native_rate_capture(lva_main, capture_rate=44100, gain_db=0.0, channels=1)

    recorder = _upstream_microphone.ReconnectingRecorder(
        SimpleNamespace(recorder=Mock()), 1, 320, object()
    )
    new_mic = SimpleNamespace(
        recorder=Mock(return_value=_FakeRecorder(44100, 1, 320))
    )
    recorder._next_mic = new_mic
    recorder._refresh_mic()

    assert recorder._mic is new_mic
    wrapped = recorder._mic.recorder(samplerate=16000, channels=1, blocksize=320)
    assert isinstance(wrapped, _ResamplingRecorder)


def test_live_audio_is_forwarded_to_a_streaming_pipeline() -> None:
    provider = MagicMock(available=True, predict_window=MagicMock(return_value=None))
    hook = SaySoExternalWakeHook(provider)
    satellite = _v221_satellite(streaming=True)
    pcm = np.full(512, 7, dtype="<i2").tobytes()

    hook.feed_pcm(SimpleNamespace(satellite=satellite), pcm)

    satellite.pipeline.handle_audio.assert_called_once()
    assert satellite.pipeline.handle_audio.call_args.args[0] == pcm


def test_live_audio_is_not_forwarded_when_the_pipeline_is_not_streaming() -> None:
    provider = MagicMock(available=True, predict_window=MagicMock(return_value=None))
    hook = SaySoExternalWakeHook(provider)
    satellite = _v221_satellite(streaming=False)

    hook.feed_pcm(SimpleNamespace(satellite=satellite), np.zeros(512, dtype="<i2").tobytes())

    satellite.pipeline.handle_audio.assert_not_called()


def test_wake_detection_is_suppressed_while_the_pipeline_is_active() -> None:
    hook = SaySoExternalWakeHook(MagicMock(available=True))
    satellite = _v221_satellite(active=True)
    hook.bind_satellite(lambda: satellite)

    hook._on_detection(Detection("hey sayso", 0.9, 1.0))

    satellite.pipeline.wakeup.assert_not_called()


def test_wake_detection_is_ignored_while_the_satellite_has_no_pipeline_yet() -> None:
    hook = SaySoExternalWakeHook(MagicMock(available=True))
    satellite = SimpleNamespace()
    hook.bind_satellite(lambda: satellite)
    pcm = np.zeros(512, dtype="<i2").tobytes()

    hook.feed_pcm(SimpleNamespace(satellite=satellite), pcm)
    hook._on_detection(Detection("hey sayso", 0.9, 1.0))

    assert not hasattr(satellite, "_sayso_wake_capture_id")


def test_flush_preroll_hands_the_pcm_to_the_pipeline_it_is_given() -> None:
    hook = SaySoExternalWakeHook(MagicMock(available=True), preroll_ms=2000)
    pipeline = MagicMock()
    hook._ring.append(np.arange(1, 32001, dtype="<i2").tobytes())
    hook._detection_index = 32000

    result = hook.flush_preroll(pipeline)

    assert result.pcm
    pipeline.handle_audio.assert_called_once_with(result.pcm, None)
