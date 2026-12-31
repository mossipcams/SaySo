
from __future__ import annotations

import sys
import time
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest

from satellite.sayso.events import install_voice_handlers
from satellite.sayso.wake.hook import SaySoExternalWakeHook


class _EventType:
    VOICE_ASSISTANT_STT_END = 1
    VOICE_ASSISTANT_ERROR = 2


class _LVAEvent:
    WAKE_WORD_DETECTED = "wake_word_detected"
    LISTENING = "listening"


class _ProtocolShape:
    def __init__(self, *args, **kwargs) -> None:
        return None

    def handle_message(self, msg):
        return iter(())

    def send_messages(self, msgs):
        return None


class _PipelineShape:
    def handle_voice_event(self, event_type, data) -> None:
        return None

    def handle_audio(self, audio_chunk, audio_chunk_2=None) -> None:
        return None

    def wakeup(self, wake_word, detection=None) -> None:
        return None

    def mute(self) -> None:
        return None

    def stop_listening(self) -> None:
        return None

    def duck(self, owner="conversation") -> None:
        return None

    def _tts_finished(self, pipeline_ended=False) -> None:
        return None


def _install(monkeypatch: pytest.MonkeyPatch, wake_hook, *, gate_ms: float = 0.0):
    model = ModuleType("aioesphomeapi.model")
    model.VoiceAssistantEventType = _EventType
    events = ModuleType("linux_voice_assistant.events")
    events.LVAEvent = _LVAEvent
    standard = ModuleType("linux_voice_assistant.pipeline.standard")
    standard.StandardPipeline = type("StandardPipeline", (_PipelineShape,), {})
    verification = ModuleType("linux_voice_assistant.pipeline.wake_word_verification")
    verification.WakeWordVerificationPipeline = type(
        "WakeWordVerificationPipeline", (_PipelineShape,), {}
    )
    monkeypatch.setitem(sys.modules, "aioesphomeapi.model", model)
    monkeypatch.setitem(sys.modules, "linux_voice_assistant.events", events)
    monkeypatch.setitem(sys.modules, "linux_voice_assistant.pipeline.standard", standard)
    monkeypatch.setitem(
        sys.modules, "linux_voice_assistant.pipeline.wake_word_verification", verification
    )
    monkeypatch.setattr("satellite.sayso.events.threading.Timer", Mock())

    protocol = type("VoiceSatelliteProtocol", (_ProtocolShape,), {})
    install_voice_handlers(
        protocol,
        SimpleNamespace(wake="a", failure="b", unavailable="c"),
        wake_hook,
        aec_gate_ms=gate_ms,
    )
    return standard.StandardPipeline


def _satellite(**overrides):
    base = dict(
        _pipeline_active=False,
        _tts_played=False,
        _connection=SimpleNamespace(send_messages=Mock()),
        state=SimpleNamespace(
            muted=False,
            tts_player=SimpleNamespace(play=Mock(), stop=Mock()),
        ),
        duck=Mock(),
        _emit=Mock(),
        _start_audio_streaming=Mock(),
        handle_audio=Mock(),
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def test_mic_opens_immediately_when_player_is_idle(monkeypatch) -> None:
    provider = MagicMock(available=True)
    provider.predict_window.return_value = None
    hook = SaySoExternalWakeHook(provider)
    protocol = _install(monkeypatch, hook)

    satellite = _satellite()
    protocol.wakeup(satellite, SimpleNamespace(wake_word="SaySo"))

    satellite._start_audio_streaming.assert_called_once_with("SaySo")


def test_idle_playback_with_gate_opens_immediately_without_timer(
    monkeypatch,
) -> None:
    provider = MagicMock(available=True)
    provider.predict_window.return_value = None
    hook = SaySoExternalWakeHook(provider)
    protocol = _install(monkeypatch, hook, gate_ms=200.0)

    timers: list[tuple[float, object]] = []

    class _Timer:
        def __init__(self, interval, fn):
            timers.append((interval, fn))

        def start(self):
            pass

    monkeypatch.setattr("satellite.sayso.events.threading.Timer", _Timer)
    satellite = _satellite()
    protocol.wakeup(satellite, SimpleNamespace(wake_word="SaySo"))

    assert timers == []
    satellite._start_audio_streaming.assert_called_once_with("SaySo")


def test_mic_waits_for_in_flight_playback_done_callback(monkeypatch) -> None:
    provider = MagicMock(available=True)
    provider.predict_window.return_value = None
    hook = SaySoExternalWakeHook(provider)
    protocol = _install(monkeypatch, hook)

    player = SimpleNamespace(play=Mock(), stop=Mock())
    satellite = _satellite(state=SimpleNamespace(muted=False, tts_player=player))
    satellite.state.tts_player._done_callback = Mock()

    protocol.wakeup(satellite, SimpleNamespace(wake_word="SaySo"))

    satellite._start_audio_streaming.assert_not_called()

    player._done_callback()
    satellite._start_audio_streaming.assert_called_once_with("SaySo")


def test_settle_delay_runs_before_streaming_starts(monkeypatch) -> None:
    provider = MagicMock(available=True)
    provider.predict_window.return_value = None
    hook = SaySoExternalWakeHook(provider)
    protocol = _install(monkeypatch, hook, gate_ms=200.0)

    timers: list[tuple[float, object]] = []

    class _Timer:
        def __init__(self, interval, fn):
            timers.append((interval, fn))

        def start(self):
            pass

    monkeypatch.setattr("satellite.sayso.events.threading.Timer", _Timer)
    satellite = _satellite()
    satellite.state.tts_player._sayso_last_playback_end = time.monotonic() - 0.15
    protocol.wakeup(satellite, SimpleNamespace(wake_word="SaySo"))

    satellite._start_audio_streaming.assert_not_called()
    assert timers and 0.0 < timers[0][0] < 0.1
    timers[0][1]()
    satellite._start_audio_streaming.assert_called_once_with("SaySo")


def test_active_playback_at_wake_waits_full_gate_after_done(monkeypatch) -> None:
    provider = MagicMock(available=True)
    provider.predict_window.return_value = None
    hook = SaySoExternalWakeHook(provider)
    protocol = _install(monkeypatch, hook, gate_ms=200.0)

    timers: list[tuple[float, object]] = []

    class _Timer:
        def __init__(self, interval, fn):
            timers.append((interval, fn))

        def start(self):
            pass

    monkeypatch.setattr("satellite.sayso.events.threading.Timer", _Timer)
    player = SimpleNamespace(play=Mock(), stop=Mock())
    satellite = _satellite(state=SimpleNamespace(muted=False, tts_player=player))
    in_flight_done: list[bool] = []
    player._done_callback = lambda: in_flight_done.append(True)

    protocol.wakeup(satellite, SimpleNamespace(wake_word="SaySo"))
    satellite._start_audio_streaming.assert_not_called()
    assert in_flight_done == []
    gates = [t for t in timers if t[0] < 5.0]
    assert gates == []

    player._done_callback()
    assert in_flight_done == [True]
    satellite._start_audio_streaming.assert_not_called()
    gates = [t for t in timers if t[0] < 5.0]
    assert len(gates) == 1
    assert gates[0][0] == pytest.approx(0.2, abs=0.01)

    gates[0][1]()
    satellite._start_audio_streaming.assert_called_once_with("SaySo")


def test_wake_ignored_while_response_tts_is_still_playing(monkeypatch) -> None:
    provider = MagicMock(available=True)
    provider.predict_window.return_value = None
    hook = SaySoExternalWakeHook(provider)
    protocol = _install(monkeypatch, hook)

    satellite = _satellite(_tts_played=True, _pipeline_active=True)
    protocol.wakeup(satellite, SimpleNamespace(wake_word="SaySo"))

    satellite._start_audio_streaming.assert_not_called()


def test_flush_preroll_runs_at_the_true_boundary_only(monkeypatch) -> None:
    provider = MagicMock(available=True)
    provider.predict_window.return_value = None
    hook = SaySoExternalWakeHook(provider, preroll_ms=1000, wake_skip_ms=500)
    protocol = _install(monkeypatch, hook)

    satellite = _satellite()
    buffered_audio = b"\x07\x00" * 8000
    hook.feed_pcm(SimpleNamespace(satellite=None), buffered_audio)
    opened: list[str] = []

    def _record(phrase: str) -> None:
        opened.append(phrase)
        protocol.wakeup

    satellite._start_audio_streaming = Mock(side_effect=_record)

    protocol.wakeup(satellite, SimpleNamespace(wake_word="SaySo"))
    assert opened == ["SaySo"]
    assert satellite.handle_audio.call_count == 2
    assert satellite.handle_audio.call_args_list[0].args == (bytes(38400), None)
    assert satellite.handle_audio.call_args_list[1].args == (buffered_audio, None)


def test_deferred_open_is_cancelled_when_pipeline_tears_down(monkeypatch) -> None:
    provider = MagicMock(available=True)
    provider.predict_window.return_value = None
    hook = SaySoExternalWakeHook(provider)
    protocol = _install(monkeypatch, hook)

    player = SimpleNamespace(play=Mock(), stop=Mock())
    satellite = _satellite(state=SimpleNamespace(muted=False, tts_player=player))
    satellite.state.tts_player._done_callback = Mock()

    protocol.wakeup(satellite, SimpleNamespace(wake_word="SaySo"))
    satellite._pipeline_active = False
    player._done_callback()

    satellite._start_audio_streaming.assert_not_called()


def test_lost_done_callback_does_not_wedge_the_pipeline(monkeypatch) -> None:
    provider = MagicMock(available=True)
    provider.predict_window.return_value = None
    hook = SaySoExternalWakeHook(provider)
    protocol = _install(monkeypatch, hook)

    watchdogs: list[tuple[float, object]] = []

    class _Timer:
        def __init__(self, interval, fn):
            watchdogs.append((interval, fn))
            self.daemon = False

        def start(self):
            pass

    monkeypatch.setattr("satellite.sayso.events.threading.Timer", _Timer)

    player = SimpleNamespace(play=Mock(), stop=Mock())
    satellite = _satellite(state=SimpleNamespace(muted=False, tts_player=player))
    satellite.state.tts_player._done_callback = Mock()

    protocol.wakeup(satellite, SimpleNamespace(wake_word="SaySo"))
    assert satellite._pipeline_active is True

    assert watchdogs, "no watchdog was armed for the deferred open"
    watchdogs[0][1]()

    satellite._start_audio_streaming.assert_not_called()
    assert satellite._pipeline_active is False


def test_watchdog_cannot_open_the_mic_after_the_callback_already_did(monkeypatch) -> None:
    provider = MagicMock(available=True)
    provider.predict_window.return_value = None
    hook = SaySoExternalWakeHook(provider)
    protocol = _install(monkeypatch, hook)

    watchdogs: list[tuple[float, object]] = []

    class _Timer:
        def __init__(self, interval, fn):
            watchdogs.append((interval, fn))
            self.daemon = False

        def start(self):
            pass

    monkeypatch.setattr("satellite.sayso.events.threading.Timer", _Timer)

    player = SimpleNamespace(play=Mock(), stop=Mock())
    satellite = _satellite(state=SimpleNamespace(muted=False, tts_player=player))
    satellite.state.tts_player._done_callback = Mock()

    protocol.wakeup(satellite, SimpleNamespace(wake_word="SaySo"))
    player._done_callback()
    satellite._start_audio_streaming.assert_called_once_with("SaySo")

    watchdogs[0][1]()
    satellite._start_audio_streaming.assert_called_once_with("SaySo")
    assert satellite._pipeline_active is True


def test_abandoned_wake_releases_the_detection_boundary(monkeypatch) -> None:
    provider = MagicMock(available=True)
    provider.predict_window.return_value = None
    hook = SaySoExternalWakeHook(provider)
    protocol = _install(monkeypatch, hook)

    player = SimpleNamespace(play=Mock(), stop=Mock())
    satellite = _satellite(state=SimpleNamespace(muted=False, tts_player=player))
    satellite.state.tts_player._done_callback = Mock()

    protocol.wakeup(satellite, SimpleNamespace(wake_word="SaySo"))
    hook._detection_index = 12345
    satellite._pipeline_active = False
    player._done_callback()

    satellite._start_audio_streaming.assert_not_called()
    assert hook.last_detection_index is None


def test_abandoned_wake_unducks_media(monkeypatch) -> None:
    provider = MagicMock(available=True)
    provider.predict_window.return_value = None
    hook = SaySoExternalWakeHook(provider)
    protocol = _install(monkeypatch, hook)

    watchdogs: list[tuple[float, object]] = []

    class _Timer:
        def __init__(self, interval, fn):
            watchdogs.append((interval, fn))
            self.daemon = False

        def start(self):
            pass

    monkeypatch.setattr("satellite.sayso.events.threading.Timer", _Timer)

    player = SimpleNamespace(play=Mock(), stop=Mock())
    satellite = _satellite(state=SimpleNamespace(muted=False, tts_player=player))
    satellite.unduck = Mock()
    satellite.state.tts_player._done_callback = Mock()

    protocol.wakeup(satellite, SimpleNamespace(wake_word="SaySo"))
    satellite.duck.assert_called_once()
    watchdogs[0][1]()
    satellite.unduck.assert_called_once()


def test_late_arbitration_loss_aborts_active_turn_before_stt(monkeypatch, caplog) -> None:
    from unittest.mock import MagicMock

    from satellite.sayso.wake.detection import Detection
    from satellite.sayso.wake.hook import SaySoExternalWakeHook
    from satellite.sayso.wake.test_handoff import _FakeArbiter, _feed_loud_pcm, _wait_arbitration

    provider = MagicMock(available=True)
    provider.predict_window.return_value = None
    hook = SaySoExternalWakeHook(provider, arbiter=_FakeArbiter(late_won=False))
    protocol = _install(monkeypatch, hook)
    satellite = _satellite(_pipeline_active=False)
    pipeline = SimpleNamespace(
        _pipeline_active=False,
        _tts_played=False,
        _sayso_stt_done=False,
        state=SimpleNamespace(muted=False),
        _is_streaming_audio=False,
        _emit=Mock(),
        unduck=Mock(),
        _sayso_run_requested=False,
    )
    satellite.pipeline = pipeline

    def _wake(_phrase) -> None:
        pipeline._pipeline_active = True

    pipeline.wakeup = _wake
    abort_calls: list[tuple[object, str]] = []

    def _abort(token: object, reason: str) -> bool:
        abort_calls.append((token, reason))
        if getattr(satellite, "_sayso_wake_token", None) is not token:
            return False
        if pipeline._sayso_stt_done:
            return False
        pipeline._pipeline_active = False
        satellite._sayso_wake_token = None
        return True

    satellite._sayso_abort_wake = _abort
    hook.bind_satellite(lambda: satellite)
    hook.start()
    try:
        state = SimpleNamespace(satellite=satellite)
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
        assert abort_calls
        assert pipeline._pipeline_active is False
        lost_logs = [
            r
            for r in caplog.records
            if r.message.startswith("Wake arbitration energy=") and "lost_late" in r.message
        ]
        assert lost_logs
    finally:
        hook.shutdown()


def test_late_arbitration_loss_after_stt_does_not_abort(monkeypatch, caplog) -> None:
    from unittest.mock import MagicMock

    from satellite.sayso.wake.detection import Detection
    from satellite.sayso.wake.hook import SaySoExternalWakeHook
    from satellite.sayso.wake.test_handoff import _FakeArbiter, _feed_loud_pcm, _wait_arbitration

    provider = MagicMock(available=True)
    provider.predict_window.return_value = None
    class _LateDelayedArbiter(_FakeArbiter):
        async def wait_late(self, initial):
            import asyncio

            await asyncio.sleep(0.25)
            return await super().wait_late(initial)

    hook = SaySoExternalWakeHook(
        provider, arbiter=_LateDelayedArbiter(late_won=False)
    )
    _install(monkeypatch, hook)
    satellite = _satellite(_pipeline_active=False)
    pipeline = SimpleNamespace(
        _pipeline_active=False,
        _tts_played=False,
        _sayso_stt_done=False,
        state=SimpleNamespace(muted=False),
        _is_streaming_audio=False,
    )
    satellite.pipeline = pipeline

    def _wake(_phrase) -> None:
        pipeline._pipeline_active = True
        pipeline._sayso_stt_done = True

    pipeline.wakeup = _wake
    satellite._sayso_abort_wake = Mock(return_value=False)
    hook.bind_satellite(lambda: satellite)
    hook.start()
    try:
        state = SimpleNamespace(satellite=satellite)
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
            _wait_arbitration(hook, timeout=8.0)
        satellite._sayso_abort_wake.assert_not_called()
        assert pipeline._pipeline_active is True
        retained_logs = [
            r
            for r in caplog.records
            if r.message.startswith("Wake arbitration energy=")
            and "lost_late_stt_retained" in r.message
        ]
        assert len(retained_logs) == 1
    finally:
        hook.shutdown()
