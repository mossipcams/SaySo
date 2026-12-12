
from __future__ import annotations

import asyncio
import inspect
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest

from satellite.sayso.config import SoundsCfg
from satellite.sayso.wake.hook import SaySoExternalWakeHook


class _EventType:
    VOICE_ASSISTANT_STT_END = 1
    VOICE_ASSISTANT_ERROR = 2


class _LVAEvent:
    WAKE_WORD_DETECTED = "wake_word_detected"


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


def _install_v221(
    monkeypatch: pytest.MonkeyPatch,
    sounds: SoundsCfg,
    wake_hook=None,
    *,
    stt_capture=None,
    wake_miner=None,
    timer=None,
):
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
    monkeypatch.setattr("satellite.sayso.events.threading.Timer", timer or Mock())

    from satellite.sayso.events import install_voice_handlers

    protocol = type("VoiceSatelliteProtocol", (_ProtocolShape,), {})
    install_voice_handlers(
        protocol, sounds, wake_hook, stt_capture=stt_capture, wake_miner=wake_miner
    )
    return SimpleNamespace(
        protocol=protocol,
        standard=standard.StandardPipeline,
        verification=verification.WakeWordVerificationPipeline,
    )


def _install_test_handlers(monkeypatch: pytest.MonkeyPatch, sounds: SoundsCfg, wake_hook=None):
    return _install_v221(monkeypatch, sounds, wake_hook).standard


def _sounds(tmp_path) -> SoundsCfg:
    ack = tmp_path / "ack.wav"
    failure = tmp_path / "failure.wav"
    unavailable = tmp_path / "unavailable.wav"
    for path in (ack, failure, unavailable):
        path.write_bytes(b"wav")
    return SoundsCfg(wake=ack, failure=failure, unavailable=unavailable)


class _FakeLibMpvPlayer:
    def __init__(self) -> None:
        self._on_track_finished = None

    def play(self, path: str, done_callback=None, stop_first: bool = False) -> None:
        self._on_track_finished = done_callback

    def eof(self) -> None:
        if self._on_track_finished is not None:
            callback = self._on_track_finished
            self._on_track_finished = None
            callback()


class _FakeMpvMediaPlayer:

    def __init__(self) -> None:
        self._player = _FakeLibMpvPlayer()
        self._done_callback = None
        self.play_calls: list[tuple[str, object | None]] = []

    def play(self, path: str, done_callback=None) -> None:
        self._done_callback = done_callback
        self.play_calls.append((path, done_callback))
        self._player.play(path, done_callback=self._on_track_finished)

    def _on_track_finished(self) -> None:
        callback = self._done_callback
        self._done_callback = None
        if callback is not None:
            callback()

    def eof(self) -> None:
        self._player.eof()


def _install_test_handlers_with_miner(
    monkeypatch: pytest.MonkeyPatch,
    sounds: SoundsCfg,
    wake_miner,
    *,
    stt_capture=None,
):
    return _install_v221(
        monkeypatch, sounds, stt_capture=stt_capture, wake_miner=wake_miner
    ).standard


def test_accepted_wake_outcome_published_without_stt_capture(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    sounds = _sounds(tmp_path)
    wake_miner = MagicMock()
    protocol = _install_test_handlers_with_miner(
        monkeypatch,
        sounds,
        wake_miner,
        stt_capture=None,
    )

    satellite = SimpleNamespace(
        state=SimpleNamespace(muted=False),
        _pipeline_active=False,
        _connection=SimpleNamespace(send_messages=Mock(), _sayso_wake_capture_id="capture-123"),
        duck=Mock(),
        _emit=Mock(),
        _start_audio_streaming=Mock(),
        handle_audio=Mock(),
    )
    wake_word = SimpleNamespace(wake_word="SaySo")

    protocol.wakeup(satellite, wake_word)

    wake_miner.publish_wake_outcome.assert_called_once_with(
        "capture-123",
        accepted=True,
        suppressed=False,
        reason="microphone_opened",
    )


def test_wakeup_suspends_external_wake_hook(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    sounds = _sounds(tmp_path)
    wake_hook = MagicMock()
    protocol = _install_test_handlers(monkeypatch, sounds, wake_hook)

    satellite = SimpleNamespace(
        state=SimpleNamespace(muted=False),
        _pipeline_active=False,
        _connection=SimpleNamespace(send_messages=Mock()),
        duck=Mock(),
        _emit=Mock(),
        _start_audio_streaming=Mock(),
        handle_audio=Mock(),
    )
    wake_word = SimpleNamespace(wake_word="SaySo")

    protocol.wakeup(satellite, wake_word)

    wake_hook.suspend.assert_called_once_with()


def test_wakeup_starts_streaming_without_wake_chime(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    sounds = _sounds(tmp_path)
    protocol = _install_test_handlers(monkeypatch, sounds)

    satellite = SimpleNamespace(
        state=SimpleNamespace(muted=False),
        _pipeline_active=False,
        _connection=SimpleNamespace(send_messages=Mock()),
        duck=Mock(),
        _emit=Mock(),
        _start_audio_streaming=Mock(),
    )
    wake_word = SimpleNamespace(wake_word="SaySo")

    protocol.wakeup(satellite, wake_word)

    satellite.duck.assert_called_once_with()
    satellite._start_audio_streaming.assert_called_once_with("SaySo")


def test_wakeup_flushes_preroll_immediately_after_streaming_starts(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    sounds = _sounds(tmp_path)
    provider = MagicMock(available=True, predict_window=MagicMock(return_value=None))
    hook = SaySoExternalWakeHook(provider, preroll_ms=1000, wake_skip_ms=500)
    protocol = _install_test_handlers(monkeypatch, sounds, hook)

    wake_samples = np.zeros(8000, dtype="<i2")
    command_samples = np.full(8000, 7, dtype="<i2")
    hook.feed_pcm(SimpleNamespace(satellite=None), wake_samples.tobytes())
    hook.feed_pcm(SimpleNamespace(satellite=None), command_samples.tobytes())

    streaming_order: list[str] = []
    handle_audio_calls: list[bytes] = []

    def _start_streaming(_phrase: str) -> None:
        streaming_order.append("start")

    def _handle_audio(chunk: bytes, _chunk2: bytes | None = None) -> None:
        streaming_order.append("audio")
        handle_audio_calls.append(chunk)

    satellite = SimpleNamespace(
        state=SimpleNamespace(muted=False),
        _pipeline_active=False,
        _connection=SimpleNamespace(send_messages=Mock()),
        duck=Mock(),
        _emit=Mock(),
        _start_audio_streaming=Mock(side_effect=_start_streaming),
        handle_audio=_handle_audio,
    )
    wake_word = SimpleNamespace(wake_word="SaySo")

    protocol.wakeup(satellite, wake_word)

    assert streaming_order == ["start", "audio", "audio"]
    assert handle_audio_calls[0] == bytes(38400)
    assert len(handle_audio_calls) == 2
    flushed = np.frombuffer(handle_audio_calls[1], dtype="<i2")
    assert flushed.size == 8000
    assert np.all(flushed == 7)
    assert not np.any(flushed == 0)


def test_wakeup_flush_discarded_when_pipeline_tears_down_after_primer(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    sounds = _sounds(tmp_path)
    hook = MagicMock()
    protocol = _install_test_handlers(monkeypatch, sounds, hook)

    satellite = SimpleNamespace(
        state=SimpleNamespace(muted=False),
        _pipeline_active=False,
        _connection=SimpleNamespace(send_messages=Mock()),
        duck=Mock(),
        _emit=Mock(),
        _start_audio_streaming=Mock(),
        handle_audio=Mock(
            side_effect=lambda chunk, chunk2=None: protocol.stop_listening(satellite)
        ),
    )
    wake_word = SimpleNamespace(wake_word="SaySo")

    protocol.wakeup(satellite, wake_word)

    assert satellite.handle_audio.call_count == 1
    assert satellite.handle_audio.call_args.args[0] == bytes(38400)
    hook.flush_preroll.assert_not_called()


def test_stt_end_defers_chime_until_after_handle_voice_event_returns(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    sounds = _sounds(tmp_path)
    tts_player = _FakeMpvMediaPlayer()
    protocol = _install_test_handlers(monkeypatch, sounds)
    satellite = SimpleNamespace(state=SimpleNamespace(tts_player=tts_player))

    played_during_handler: list[bool] = []
    original_play = tts_player.play
    inside_handler = False

    def tracking_play(path: str, done_callback=None) -> None:
        if inside_handler:
            played_during_handler.append(True)
        original_play(path, done_callback)

    tts_player.play = tracking_play

    async def _invoke_under_running_loop() -> None:
        nonlocal inside_handler
        inside_handler = True
        protocol.handle_voice_event(
            satellite,
            _EventType.VOICE_ASSISTANT_STT_END,
            {"text": "turn on the lights"},
        )
        inside_handler = False
        assert played_during_handler == []
        assert len(tts_player.play_calls) == 0

    asyncio.run(_invoke_under_running_loop())
    assert len(tts_player.play_calls) == 1
    assert tts_player.play_calls[0] == (str(sounds.wake), None)


def test_stt_end_with_text_plays_acknowledgement(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    sounds = _sounds(tmp_path)
    tts_player = _FakeMpvMediaPlayer()
    protocol = _install_test_handlers(monkeypatch, sounds)

    satellite = SimpleNamespace(state=SimpleNamespace(tts_player=tts_player))

    protocol.handle_voice_event(
        satellite,
        _EventType.VOICE_ASSISTANT_STT_END,
        {"text": "turn on the lights"},
    )

    assert len(tts_player.play_calls) == 1
    assert tts_player.play_calls[0] == (str(sounds.wake), None)


def test_stt_end_empty_plays_failure_not_ack(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    sounds = _sounds(tmp_path)
    tts_player = _FakeMpvMediaPlayer()
    protocol = _install_test_handlers(monkeypatch, sounds)

    satellite = SimpleNamespace(state=SimpleNamespace(tts_player=tts_player))

    protocol.handle_voice_event(
        satellite,
        _EventType.VOICE_ASSISTANT_STT_END,
        {"text": "   "},
    )

    assert len(tts_player.play_calls) == 1
    assert tts_player.play_calls[0][0] == str(sounds.failure)
    assert callable(tts_player.play_calls[0][1])


def test_voice_assistant_error_plays_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    sounds = _sounds(tmp_path)
    tts_player = _FakeMpvMediaPlayer()
    protocol = _install_test_handlers(monkeypatch, sounds)

    satellite = SimpleNamespace(state=SimpleNamespace(tts_player=tts_player))

    protocol.handle_voice_event(satellite, _EventType.VOICE_ASSISTANT_ERROR, {})

    assert len(tts_player.play_calls) == 1
    assert tts_player.play_calls[0][0] == str(sounds.failure)
    assert callable(tts_player.play_calls[0][1])


def test_stt_ack_chains_onto_in_flight_tts_callback(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    sounds = _sounds(tmp_path)
    protocol = _install_test_handlers(monkeypatch, sounds)
    tts_player = _FakeMpvMediaPlayer()
    tts_finished = Mock()
    tts_player.play("in-flight-tts.wav", done_callback=tts_finished)
    inner_on_track_finished = tts_player._player._on_track_finished
    satellite = SimpleNamespace(state=SimpleNamespace(tts_player=tts_player))

    protocol.handle_voice_event(
        satellite,
        _EventType.VOICE_ASSISTANT_STT_END,
        {"text": "turn on the lights"},
    )

    chained = tts_player._done_callback
    assert chained is not tts_finished
    assert tts_player._player._on_track_finished is inner_on_track_finished
    tts_finished.assert_not_called()
    tts_player.eof()
    assert len(tts_player.play_calls) == 2
    assert tts_player.play_calls[1][0] == str(sounds.wake)
    tts_finished.assert_called_once_with()


def test_failure_chime_defers_rearm_until_done_callback(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    sounds = _sounds(tmp_path)
    wake_hook = MagicMock()
    protocol = _install_test_handlers(monkeypatch, sounds, wake_hook)
    tts_player = _FakeMpvMediaPlayer()
    satellite = SimpleNamespace(
        state=SimpleNamespace(tts_player=tts_player),
        _chime_rearm_pending=False,
    )

    protocol.handle_voice_event(
        satellite,
        _EventType.VOICE_ASSISTANT_STT_END,
        {"text": "   "},
    )
    assert satellite._chime_rearm_pending is True
    wake_hook.rearm.assert_not_called()

    protocol._tts_finished(satellite)
    wake_hook.rearm.assert_not_called()

    tts_player.eof()
    assert satellite._chime_rearm_pending is False
    wake_hook.rearm.assert_called_once_with()


def test_error_chime_does_not_steal_in_flight_tts_callback(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    sounds = _sounds(tmp_path)
    wake_hook = MagicMock()
    protocol = _install_test_handlers(monkeypatch, sounds, wake_hook)
    tts_player = _FakeMpvMediaPlayer()
    tts_finished = Mock()
    tts_player.play("in-flight-tts.wav", done_callback=tts_finished)
    inner_on_track_finished = tts_player._player._on_track_finished
    satellite = SimpleNamespace(
        state=SimpleNamespace(tts_player=tts_player),
        _chime_rearm_pending=False,
    )

    protocol.handle_voice_event(satellite, _EventType.VOICE_ASSISTANT_ERROR, {})

    chained = tts_player._done_callback
    assert chained is not tts_finished
    assert tts_player._player._on_track_finished is inner_on_track_finished
    tts_player.eof()
    assert len(tts_player.play_calls) == 2
    assert tts_player.play_calls[1][0] == str(sounds.failure)
    tts_finished.assert_called_once_with()
    wake_hook.rearm.assert_not_called()

    tts_player.eof()
    wake_hook.rearm.assert_called_once_with()


def _stub_thinking_led(monkeypatch: pytest.MonkeyPatch):
    start = Mock()
    stop = Mock()
    monkeypatch.setattr(
        "satellite.sayso.events.wake_led",
        SimpleNamespace(flash=Mock(), start_thinking=start, stop_thinking=stop),
    )
    return start, stop


def test_stt_end_with_text_starts_thinking_led(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    sounds = _sounds(tmp_path)
    start, stop = _stub_thinking_led(monkeypatch)
    protocol = _install_test_handlers(monkeypatch, sounds)
    tts_player = _FakeMpvMediaPlayer()
    satellite = SimpleNamespace(state=SimpleNamespace(tts_player=tts_player))

    protocol.handle_voice_event(
        satellite,
        _EventType.VOICE_ASSISTANT_STT_END,
        {"text": "turn on the lights"},
    )

    start.assert_called_once_with()
    stop.assert_not_called()


def test_stt_end_empty_stops_thinking_led(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    sounds = _sounds(tmp_path)
    start, stop = _stub_thinking_led(monkeypatch)
    protocol = _install_test_handlers(monkeypatch, sounds)
    tts_player = _FakeMpvMediaPlayer()
    satellite = SimpleNamespace(state=SimpleNamespace(tts_player=tts_player))

    protocol.handle_voice_event(
        satellite,
        _EventType.VOICE_ASSISTANT_STT_END,
        {"text": "   "},
    )

    start.assert_not_called()
    stop.assert_called_once_with()


def test_intent_end_stops_thinking_led(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    monkeypatch.setattr(_EventType, "VOICE_ASSISTANT_INTENT_END", 4, raising=False)
    sounds = _sounds(tmp_path)
    start, stop = _stub_thinking_led(monkeypatch)
    protocol = _install_test_handlers(monkeypatch, sounds)
    tts_player = _FakeMpvMediaPlayer()
    satellite = SimpleNamespace(state=SimpleNamespace(tts_player=tts_player))

    protocol.handle_voice_event(
        satellite,
        _EventType.VOICE_ASSISTANT_INTENT_END,
        {"conversation_id": "conv-1"},
    )

    stop.assert_called_once_with()
    start.assert_not_called()


def test_voice_assistant_error_stops_thinking_led(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    sounds = _sounds(tmp_path)
    start, stop = _stub_thinking_led(monkeypatch)
    protocol = _install_test_handlers(monkeypatch, sounds)
    tts_player = _FakeMpvMediaPlayer()
    satellite = SimpleNamespace(state=SimpleNamespace(tts_player=tts_player))

    protocol.handle_voice_event(
        satellite, _EventType.VOICE_ASSISTANT_ERROR, {"code": "pipeline_error"}
    )

    stop.assert_called_once_with()
    start.assert_not_called()


def test_duplicate_wake_error_stops_thinking_led(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    sounds = _sounds(tmp_path)
    start, stop = _stub_thinking_led(monkeypatch)
    protocol = _install_test_handlers(monkeypatch, sounds)
    tts_player = _FakeMpvMediaPlayer()
    satellite = SimpleNamespace(state=SimpleNamespace(tts_player=tts_player))

    protocol.handle_voice_event(
        satellite,
        _EventType.VOICE_ASSISTANT_ERROR,
        {"code": "duplicate_wake_up_detected"},
    )

    stop.assert_called_once_with()
    start.assert_not_called()
    assert tts_player.play_calls == []


class _RecordingTimer:
    def __init__(self, interval, func, args=(), kwargs=None):
        self.interval = interval
        self.func = func
        self.args = args
        self.kwargs = kwargs or {}
        self.daemon = False
        self.started = False
        self.cancelled = False

    def start(self):
        self.started = True

    def cancel(self):
        self.cancelled = True

    def fire(self):
        self.func(*self.args, **self.kwargs)


def _install_failure_handlers(
    monkeypatch: pytest.MonkeyPatch,
    sounds: SoundsCfg,
    wake_hook,
):
    timers: list[_RecordingTimer] = []

    class _Timer(_RecordingTimer):
        def __init__(self, interval, func, args=(), kwargs=None):
            super().__init__(interval, func, args, kwargs)
            timers.append(self)

    return _install_v221(monkeypatch, sounds, wake_hook, timer=_Timer).standard, timers


def _failure_satellite(tts_player):
    return SimpleNamespace(
        state=SimpleNamespace(
            muted=False,
            tts_player=tts_player,
        ),
        _pipeline_active=False,
        _connection=SimpleNamespace(send_messages=Mock()),
        _is_streaming_audio=False,
        duck=Mock(),
        unduck=Mock(),
        _emit=Mock(),
        _start_audio_streaming=Mock(),
        handle_audio=Mock(),
    )


def _fail_stt_empty(protocol, satellite):
    protocol.handle_voice_event(
        satellite,
        _EventType.VOICE_ASSISTANT_STT_END,
        {"text": "   "},
    )


def test_stop_invalidates_pending_failure_token(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    sounds = _sounds(tmp_path)
    wake_hook = MagicMock()
    protocol, timers = _install_failure_handlers(monkeypatch, sounds, wake_hook)
    tts_player = _FakeMpvMediaPlayer()
    satellite = _failure_satellite(tts_player)

    protocol.wakeup(satellite, SimpleNamespace(wake_word="Koda"))
    _fail_stt_empty(protocol, satellite)
    assert len(timers) == 1

    protocol.stop_listening(satellite)
    assert wake_hook.rearm.call_count == 1

    timers[0].fire()

    assert wake_hook.rearm.call_count == 1
    assert satellite._connection.send_messages.call_count == 0


def test_dropped_chime_callback_watchdog_runs_step_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    sounds = _sounds(tmp_path)
    wake_hook = MagicMock()
    protocol, timers = _install_failure_handlers(monkeypatch, sounds, wake_hook)
    tts_player = _FakeMpvMediaPlayer()
    satellite = _failure_satellite(tts_player)

    protocol.wakeup(satellite, SimpleNamespace(wake_word="Koda"))
    _fail_stt_empty(protocol, satellite)

    assert tts_player._done_callback is not None

    timers[0].fire()
    timers[0].fire()

    wake_hook.rearm.assert_called_once_with()
    assert timers[0].cancelled is True
    assert satellite._connection.send_messages.call_count == 0


def test_normal_chime_path_acts_once_and_late_watchdog_noops(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    sounds = _sounds(tmp_path)
    wake_hook = MagicMock()
    protocol, timers = _install_failure_handlers(monkeypatch, sounds, wake_hook)
    tts_player = _FakeMpvMediaPlayer()
    satellite = _failure_satellite(tts_player)

    protocol.wakeup(satellite, SimpleNamespace(wake_word="Koda"))
    _fail_stt_empty(protocol, satellite)

    watchdog = timers[0]
    tts_player.eof()

    wake_hook.rearm.assert_called_once_with()
    assert satellite._pipeline_active is True
    assert watchdog.cancelled is True

    watchdog.fire()

    wake_hook.rearm.assert_called_once_with()


def test_newer_run_blocks_watchdog(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    sounds = _sounds(tmp_path)
    wake_hook = MagicMock()
    protocol, timers = _install_failure_handlers(monkeypatch, sounds, wake_hook)
    tts_player = _FakeMpvMediaPlayer()
    satellite = _failure_satellite(tts_player)

    protocol.wakeup(satellite, SimpleNamespace(wake_word="Koda"))
    _fail_stt_empty(protocol, satellite)
    watchdog = timers[0]

    satellite._pipeline_active = False
    protocol.wakeup(satellite, SimpleNamespace(wake_word="Koda"))
    watchdog.fire()

    wake_hook.rearm.assert_not_called()
    assert satellite._connection.send_messages.call_count == 0


def test_stop_during_failure_chime_then_normal_reply_rearms(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    sounds = _sounds(tmp_path)
    wake_hook = MagicMock()
    protocol, timers = _install_failure_handlers(monkeypatch, sounds, wake_hook)
    tts_player = _FakeMpvMediaPlayer()
    satellite = _failure_satellite(tts_player)

    protocol.wakeup(satellite, SimpleNamespace(wake_word="Koda"))
    _fail_stt_empty(protocol, satellite)
    assert satellite._chime_rearm_pending is True

    protocol.stop_listening(satellite)
    assert satellite._chime_rearm_pending is False
    assert wake_hook.rearm.call_count == 1

    timers[0].fire()
    assert wake_hook.rearm.call_count == 1

    satellite._pipeline_active = False
    protocol.wakeup(satellite, SimpleNamespace(wake_word="Koda"))
    protocol._tts_finished(satellite)
    assert wake_hook.rearm.call_count == 2
    assert satellite._chime_rearm_pending is False


def test_failure_step_while_run_active_rearms_exactly_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    sounds = _sounds(tmp_path)
    wake_hook = MagicMock()
    protocol, timers = _install_failure_handlers(monkeypatch, sounds, wake_hook)
    tts_player = _FakeMpvMediaPlayer()
    satellite = _failure_satellite(tts_player)

    protocol.wakeup(satellite, SimpleNamespace(wake_word="Koda"))
    _fail_stt_empty(protocol, satellite)
    assert satellite._pipeline_active is True

    timers[0].fire()

    assert satellite._chime_rearm_pending is False
    assert timers[0].cancelled is True
    wake_hook.rearm.assert_called_once_with()


def test_fail_turn_does_not_touch_pipeline_active(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    sounds = _sounds(tmp_path)
    wake_hook = MagicMock()
    protocol, _ = _install_failure_handlers(monkeypatch, sounds, wake_hook)
    tts_player = _FakeMpvMediaPlayer()
    satellite = _failure_satellite(tts_player)

    protocol.wakeup(satellite, SimpleNamespace(wake_word="Koda"))
    assert satellite._pipeline_active is True

    _fail_stt_empty(protocol, satellite)
    assert satellite._pipeline_active is True


def test_tts_finished_during_pending_chime_defers_rearm_to_step(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    sounds = _sounds(tmp_path)
    wake_hook = MagicMock()
    protocol, timers = _install_failure_handlers(monkeypatch, sounds, wake_hook)
    tts_player = _FakeMpvMediaPlayer()
    satellite = _failure_satellite(tts_player)

    protocol.wakeup(satellite, SimpleNamespace(wake_word="Koda"))
    _fail_stt_empty(protocol, satellite)
    assert satellite._chime_rearm_pending is True

    protocol._tts_finished(satellite)
    wake_hook.rearm.assert_not_called()
    assert satellite._chime_rearm_pending is True

    timers[0].fire()
    wake_hook.rearm.assert_called_once_with()
    assert satellite._chime_rearm_pending is False


def _install_fake_api_pb2(monkeypatch: pytest.MonkeyPatch):
    class VoiceAssistantRequest:
        def __init__(self, start=False, wake_word_phrase="", wake_word_audio_bytes=0):
            self.start = start
            self.wake_word_phrase = wake_word_phrase
            self.wake_word_audio_bytes = wake_word_audio_bytes
            self.wake_word_id = ""
            self.audio_settings = SimpleNamespace(volume_multiplier=1.0)

        def HasField(self, name):
            return name == "audio_settings"

    module = ModuleType("aioesphomeapi.api_pb2")
    module.VoiceAssistantRequest = VoiceAssistantRequest
    monkeypatch.setitem(sys.modules, "aioesphomeapi.api_pb2", module)
    return VoiceAssistantRequest


@pytest.mark.parametrize(
    "hook", ["wakeup", "handle_voice_event", "_tts_finished", "handle_audio", "stop_listening"]
)
def test_pipeline_hook_installed_on_both_v221_pipeline_classes(
    monkeypatch: pytest.MonkeyPatch, tmp_path, hook: str
) -> None:
    installed = _install_v221(monkeypatch, _sounds(tmp_path))

    assert hook in vars(installed.standard)
    assert hook in vars(installed.verification)


def test_mute_is_not_replaced_by_overlay(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    installed = _install_v221(monkeypatch, _sounds(tmp_path))

    assert "mute" not in vars(installed.standard)
    assert "mute" not in vars(installed.verification)
    assert installed.standard.mute is _PipelineShape.mute
    assert installed.verification.mute is _PipelineShape.mute


def test_pipeline_hooks_are_not_installed_on_protocol(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    installed = _install_v221(monkeypatch, _sounds(tmp_path))

    for hook in (
        "wakeup",
        "handle_voice_event",
        "_tts_finished",
        "handle_audio",
        "mute",
        "stop",
        "stop_listening",
    ):
        assert hook not in vars(installed.protocol)
    assert "send_messages" in vars(installed.protocol)
    assert "handle_message" in vars(installed.protocol)


def test_wakeup_hook_accepts_v221_detection_argument(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    installed = _install_v221(monkeypatch, _sounds(tmp_path))

    assert list(inspect.signature(installed.standard.wakeup).parameters) == [
        "self",
        "wake_word",
        "detection",
    ]


def test_sayso_wakeup_replaces_upstream_and_writes_no_removed_timer_attributes(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    installed = _install_v221(monkeypatch, _sounds(tmp_path))
    satellite = SimpleNamespace(
        state=SimpleNamespace(muted=False),
        _pipeline_active=False,
        _connection=SimpleNamespace(send_messages=Mock()),
        duck=Mock(),
        _emit=Mock(),
        _start_audio_streaming=Mock(),
    )

    installed.standard.wakeup(satellite, SimpleNamespace(wake_word="SaySo"))

    assert installed.standard.wakeup is not _PipelineShape.wakeup
    assert not hasattr(satellite, "_timer_finished")
    assert not hasattr(satellite, "_timer_ring_start")
    satellite._start_audio_streaming.assert_called_once_with("SaySo")


def test_send_messages_keeps_upstream_wake_word_audio_bytes(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    request_cls = _install_fake_api_pb2(monkeypatch)
    installed = _install_v221(monkeypatch, _sounds(tmp_path))
    connection = installed.protocol()
    connection._sayso_wake_audio_bytes = 123
    upstream = request_cls(start=True, wake_word_phrase="SaySo", wake_word_audio_bytes=999)

    connection.send_messages([upstream])

    assert upstream.wake_word_audio_bytes == 999
    assert connection._sayso_wake_audio_bytes is None


def test_send_messages_fills_wake_word_audio_bytes_when_upstream_left_it_unset(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    request_cls = _install_fake_api_pb2(monkeypatch)
    installed = _install_v221(monkeypatch, _sounds(tmp_path))
    connection = installed.protocol()
    connection._sayso_wake_audio_bytes = 123
    start = request_cls(start=True, wake_word_phrase="SaySo")

    connection.send_messages([start])

    assert start.wake_word_audio_bytes == 123
    assert start.wake_word_id == "sayso"
    assert connection._sayso_wake_audio_bytes is None


def test_stop_listening_during_run_rearms_wake_hook_and_finishes_capture(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    wake_hook = MagicMock()
    stt_capture = MagicMock()
    installed = _install_v221(monkeypatch, _sounds(tmp_path), wake_hook, stt_capture=stt_capture)
    satellite = SimpleNamespace(
        state=SimpleNamespace(tts_player=_FakeMpvMediaPlayer()),
        _connection=SimpleNamespace(_sayso_wake_capture_id=None),
        _sayso_capture_id="cmd-1",
        _sayso_failure_token=object(),
        _chime_rearm_pending=True,
    )

    installed.standard.stop_listening(satellite)

    wake_hook.rearm.assert_called_once_with()
    stt_capture.end_command.assert_called_once()
    assert stt_capture.end_command.call_args.args[0] == "cmd-1"
    assert stt_capture.end_command.call_args.kwargs["failed_reason"] == "interrupted"
    assert satellite._sayso_failure_token is None
    assert satellite._chime_rearm_pending is False
