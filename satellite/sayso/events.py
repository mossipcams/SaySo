from __future__ import annotations

import asyncio
import itertools
import logging
import threading
import time
from typing import Any, Callable, Dict, Type

from . import wake_led
from .alarm_stop import is_alarm_stop, ringing_timer_name_words
from .config import SoundsCfg
from .tracing import SatelliteTracer
from .wake.hook import SaySoExternalWakeHook

_LOGGER = logging.getLogger(__name__)

_capture_counter = itertools.count()

_DUPLICATE_WAKE_UP_CODE = "duplicate_wake_up_detected"
_SAYSO_FAILURE_STEP_LOCK = threading.Lock()
_SAYSO_STT_LOCK_LOCK = threading.Lock()


def _mark_playback_end(
    player: Any, done_callback: Callable[[], None] | None
) -> Callable[[], None] | None:
    if done_callback is None:
        return None

    def finished() -> None:
        player._sayso_last_playback_end = time.monotonic()
        done_callback()

    return finished


def _chain_chime_play(
    player: Any, path: str, done_callback: Callable[[], None] | None
) -> None:
    mark = _mark_playback_end(player, done_callback)
    existing = getattr(player, "_done_callback", None)
    if existing is not None:

        def chained() -> None:
            existing()
            player.play(str(path), done_callback=mark)

        player._done_callback = chained
        return
    player.play(str(path), done_callback=mark)


PLAYBACK_HANDOFF_TIMEOUT_S = 5.0

STT_VAD_WARMUP_MS = 1200
STT_VAD_PRIMER_BYTES = 16_000 * 2 * STT_VAD_WARMUP_MS // 1000

WAKE_WORD_AUDIO_FEATURE = 1 << 7
WAKE_WORD_AUDIO_SUBSCRIPTION = 1 << 3


def _defer_until_playback_idle(
    player: Any,
    action: Callable[[], None],
    on_timeout: Callable[[], None] | None = None,
    timeout: float = PLAYBACK_HANDOFF_TIMEOUT_S,
) -> None:
    if player is None or not getattr(player, "_done_callback", None):
        action()
        return
    existing = player._done_callback

    def _chained() -> None:
        existing()
        player._sayso_last_playback_end = time.monotonic()
        action()

    player._done_callback = _chained
    if on_timeout is not None and timeout > 0:
        watchdog = threading.Timer(timeout, on_timeout)
        watchdog.daemon = True
        watchdog.start()


def _schedule_chime_play(
    player: Any,
    path: str,
    done_callback: Callable[[], None] | None,
) -> None:
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        _chain_chime_play(player, path, done_callback)
        return
    loop.call_soon(_chain_chime_play, player, path, done_callback)


def _run_failure_step(
    satellite: Any,
    token: object,
    wake_hook: Any,
    watchdog: Any,
) -> None:
    if token is not getattr(satellite, "_sayso_failure_token", None):
        return
    with _SAYSO_FAILURE_STEP_LOCK:
        if getattr(satellite, "_sayso_failure_done", False):
            return
        satellite._sayso_failure_done = True
        watchdog.cancel()
    satellite._chime_rearm_pending = False
    if wake_hook is not None:
        wake_hook.rearm()


def _event_type(source: Any, name: str) -> Any:
    return getattr(source, name, object())


def _with_wake_word_audio_bytes(self: Any, msgs: list[Any]) -> list[Any]:
    pending = getattr(self, "_sayso_wake_audio_bytes", None)
    if pending is None:
        return msgs
    from aioesphomeapi.api_pb2 import VoiceAssistantRequest

    for msg in msgs:
        if isinstance(msg, VoiceAssistantRequest) and msg.start:
            if not msg.wake_word_audio_bytes:
                msg.wake_word_audio_bytes = pending
                msg.wake_word_id = msg.wake_word_phrase.lower().replace(" ", "_")
            self._sayso_wake_audio_bytes = None
            break
    return msgs


def install_voice_handlers(
    protocol: Type[Any],
    sounds: SoundsCfg,
    wake_hook: SaySoExternalWakeHook | None = None,
    tracer: SatelliteTracer | None = None,
    aec_gate_ms: float = 0.0,
    stt_capture: Any = None,
    wake_miner: Any = None,
) -> None:
    from aioesphomeapi.model import VoiceAssistantEventType
    from linux_voice_assistant.events import LVAEvent
    from linux_voice_assistant.pipeline.standard import StandardPipeline
    from linux_voice_assistant.pipeline.wake_word_verification import (
        WakeWordVerificationPipeline,
    )

    event_stt_vad_end = _event_type(
        VoiceAssistantEventType, "VOICE_ASSISTANT_STT_VAD_END"
    )
    event_stt_end = _event_type(VoiceAssistantEventType, "VOICE_ASSISTANT_STT_END")
    event_intent_end = _event_type(
        VoiceAssistantEventType, "VOICE_ASSISTANT_INTENT_END"
    )
    event_intent_progress = _event_type(
        VoiceAssistantEventType, "VOICE_ASSISTANT_INTENT_PROGRESS"
    )
    event_tts_end = _event_type(VoiceAssistantEventType, "VOICE_ASSISTANT_TTS_END")
    event_error = _event_type(VoiceAssistantEventType, "VOICE_ASSISTANT_ERROR")

    trace = tracer if tracer is not None else SatelliteTracer()

    def _stt_lock(pipeline: Any) -> threading.Lock:
        lock = getattr(pipeline, "_sayso_stt_lock", None)
        if lock is not None:
            return lock
        with _SAYSO_STT_LOCK_LOCK:
            lock = getattr(pipeline, "_sayso_stt_lock", None)
            if lock is None:
                lock = threading.Lock()
                pipeline._sayso_stt_lock = lock
            return lock

    def _run_id() -> str:
        return f"cmd-{int(time.monotonic() * 1000)}-{next(_capture_counter)}"

    def _start_capture(self: Any, phrase: str, wake_audio_ms: int = 0) -> None:
        wake_capture_id = getattr(self._connection, "_sayso_wake_capture_id", None)
        if wake_miner is not None and wake_capture_id:
            wake_miner.publish_wake_outcome(
                wake_capture_id,
                accepted=True,
                suppressed=False,
                reason="microphone_opened",
            )
        if stt_capture is None:
            return
        run_id = _run_id()
        self._sayso_capture_id = run_id
        stt_capture.begin_command(
            run_id, wake_capture_id=wake_capture_id, wake_audio_ms=wake_audio_ms
        )

    def _finish_capture(
        self: Any, *, transcript: str, failed_reason: str | None = None
    ) -> None:
        if stt_capture is None:
            return
        run_id = getattr(self, "_sayso_capture_id", None)
        if run_id is None:
            return
        connection = self._connection
        wake_capture_id = getattr(connection, "_sayso_wake_capture_id", None)
        self._sayso_capture_id = None
        connection._sayso_wake_capture_id = None
        stt_capture.end_command(
            run_id,
            transcript=transcript,
            underflow=bool(getattr(self, "_sayso_capture_underflow", False)),
            failed_reason=failed_reason,
            wake_capture_id=wake_capture_id,
        )
        if wake_miner is not None and wake_capture_id:
            wake_miner.publish_stt_outcome(
                wake_capture_id,
                stt_run_id=run_id,
                transcript=transcript,
                underflow=bool(getattr(self, "_sayso_capture_underflow", False)),
                failed_reason=failed_reason,
            )

    def _cancel_vad_warmup(self: Any) -> None:
        self._sayso_vad_warmup_token = None

    def wakeup(self, wake_word, detection=None) -> None:
        if self.state.muted:
            return
        if self._pipeline_active:
            _LOGGER.debug("Ignoring wake word - pipeline already active")
            return
        if getattr(self, "_tts_played", False):
            _LOGGER.debug("Ignoring wake word - response playback still in flight")
            return

        connection = self._connection
        self._sayso_vetoed = False
        self._sayso_run_requested = False
        self._sayso_stt_done = False
        self._sayso_aborted = False
        turn_id = object()
        self._sayso_turn_id = turn_id
        wake_word_phrase = wake_word.wake_word
        _LOGGER.debug("Detected wake word: %s", wake_word_phrase)
        trace.wake(wake_word_phrase)
        self._wake_word_phrase = wake_word_phrase
        self._sayso_failure_token = None
        self._chime_rearm_pending = False

        if wake_hook is not None:
            wake_hook.suspend()

        self._pipeline_active = True
        self._emit(LVAEvent.WAKE_WORD_DETECTED)
        wake_led.flash()
        self.duck()
        trace.upload_started()

        settled = threading.Lock()
        claimed: list[bool] = [False]

        def _claim() -> bool:
            with settled:
                if claimed[0]:
                    return False
                claimed[0] = True
                return True

        def _abandon(reason: str) -> None:
            if not _claim():
                return
            wake_led.stop_thinking()
            wake_capture_id = getattr(connection, "_sayso_wake_capture_id", None)
            if wake_miner is not None and wake_capture_id:
                wake_miner.publish_wake_outcome(
                    wake_capture_id,
                    accepted=False,
                    suppressed=True,
                    reason=reason,
                )
                connection._sayso_wake_capture_id = None
            _LOGGER.warning("Abandoning wake before microphone open: %s", reason)
            self._pipeline_active = False
            unduck = getattr(self, "unduck", None)
            if callable(unduck):
                try:
                    unduck()
                except Exception:
                    _LOGGER.exception("Could not unduck after abandoned wake")
            if wake_hook is not None:
                wake_hook.discard_detection()
                wake_hook.resume()

        def _open_microphone() -> None:
            if getattr(self, "_sayso_turn_id", None) is not turn_id:
                return
            if self.state.muted or not self._pipeline_active:
                if _claim():
                    wake_led.stop_thinking()
                    unduck = getattr(self, "unduck", None)
                    if callable(unduck):
                        try:
                            unduck()
                        except Exception:
                            _LOGGER.exception(
                                "Could not unduck after microphone open was skipped"
                            )
                    if wake_hook is not None:
                        wake_hook.discard_detection()
                        wake_hook.resume()
                return
            if not _claim():
                return
            wake_audio = (
                wake_hook.take_wake_audio()
                if wake_hook is not None and getattr(connection, "_sayso_wake_audio", False)
                else None
            )
            _start_capture(
                self,
                wake_word_phrase,
                wake_audio_ms=wake_audio.span_ms if wake_audio is not None else 0,
            )
            if wake_audio is not None:
                connection._sayso_wake_audio_bytes = len(wake_audio.span)
                self._start_audio_streaming(wake_word_phrase)
                self._sayso_run_requested = True
                if not self._pipeline_active:
                    return
                for chunk in (wake_audio.span, wake_audio.command):
                    if chunk:
                        self.handle_audio(chunk, None)
                if wake_audio.underflow:
                    self._sayso_capture_underflow = True
                wake_hook.discard_detection()
                return
            self._start_audio_streaming(wake_word_phrase)
            self._sayso_run_requested = True
            if wake_hook is not None:
                token = object()
                self._sayso_vad_warmup_token = token

                self.handle_audio(bytes(STT_VAD_PRIMER_BYTES), None)
                if self._sayso_vad_warmup_token is not token:
                    return
                if not self._pipeline_active:
                    return
                self._sayso_vad_warmup_token = None
                try:
                    result = wake_hook.flush_preroll(self)
                except Exception:
                    _LOGGER.exception("Could not flush STT audio after VAD primer")
                    _fail_turn(self, "stt", "stt_warmup_flush_failed", "pipeline_error")
                    return
                if result.underflow:
                    self._sayso_capture_underflow = True

        player = getattr(self.state, "tts_player", None)

        def _after_settle() -> None:
            if aec_gate_ms <= 0:
                _open_microphone()
                return
            ended_at = (
                getattr(player, "_sayso_last_playback_end", None)
                if player is not None
                else None
            )
            remaining = (
                aec_gate_ms / 1000.0 - (time.monotonic() - ended_at)
                if ended_at is not None
                else 0.0
            )
            if remaining <= 0:
                _open_microphone()
                return
            threading.Timer(remaining, _open_microphone).start()

        if player is not None and getattr(player, "_done_callback", None):
            _defer_until_playback_idle(
                player,
                _after_settle,
                lambda: _abandon("playback done callback never fired"),
            )
        else:
            _after_settle()

    def _fail_turn(self: Any, stage: str, error: str, capture_reason: str) -> None:
        _cancel_vad_warmup(self)
        unduck = getattr(self, "unduck", None)
        if callable(unduck):
            try:
                unduck()
            except Exception:
                _LOGGER.exception("Could not unduck after turn failure")
        trace.fail(stage, error)
        _finish_capture(self, transcript="", failed_reason=capture_reason)
        self._chime_rearm_pending = True
        token = object()
        self._sayso_failure_token = token
        self._sayso_failure_done = False

        def _step() -> None:
            _run_failure_step(self, token, wake_hook, watchdog)

        watchdog = threading.Timer(PLAYBACK_HANDOFF_TIMEOUT_S, _step)
        watchdog.daemon = True
        _schedule_chime_play(self.state.tts_player, str(sounds.failure), _step)
        if not getattr(self, "_sayso_failure_done", False):
            watchdog.start()

    def _pipeline_hooks(pipeline: type) -> tuple[Callable[..., Any], ...]:
        original_handle_voice_event: Callable[..., None] = pipeline.handle_voice_event
        original_tts_finished: Callable[..., None] = pipeline._tts_finished
        original_stop_listening: Callable[..., None] = pipeline.stop_listening
        original_handle_audio: Callable[..., None] = pipeline.handle_audio

        def _abort_ringing_alarm(self: Any, transcript: str) -> bool:
            timer_alarm = getattr(self.state, "timer_alarm", None)
            if timer_alarm is None or not getattr(timer_alarm, "ringing", False):
                return False
            if not is_alarm_stop(transcript, ringing_timer_name_words(self.state)):
                return False
            _finish_capture(self, transcript=transcript)
            timer_alarm.stop_ringing(report_idle=False)
            self._sayso_failure_token = None
            self._chime_rearm_pending = False
            self._sayso_vetoed = True
            self._sayso_stt_done = True
            wake_led.stop_thinking()
            _cancel_vad_warmup(self)
            original_stop_listening(self)
            trace.finish()
            if wake_hook is not None:
                wake_hook.rearm()
            return True

        def handle_voice_event(
            self,
            event_type: VoiceAssistantEventType,
            data: Dict[str, str],
        ) -> None:
            if getattr(self, "_sayso_vetoed", False):
                _LOGGER.debug("Dropping %s from the run the Koda check aborted", event_type)
                return
            if event_type == event_stt_end and _abort_ringing_alarm(
                self, data.get("text", "")
            ):
                return
            original_handle_voice_event(self, event_type, data)

            if event_type in (event_stt_vad_end, event_stt_end):
                trace.upload_completed()

            if event_type == event_intent_end:
                wake_led.stop_thinking()
                trace.set_conversation_id(data.get("conversation_id"))
            elif event_type in (event_tts_end, event_intent_progress):
                if getattr(self, "_tts_played", False):
                    trace.playback_started()

            if event_type == event_stt_end:
                with _stt_lock(self):
                    if getattr(self, "_sayso_aborted", False):
                        return
                    self._sayso_stt_done = True
                    transcript = data.get("text", "")
                    if transcript.strip():
                        _LOGGER.debug("Playing acknowledgement sound after successful STT")
                        _finish_capture(self, transcript=transcript)
                        wake_led.start_thinking()
                        _schedule_chime_play(self.state.tts_player, str(sounds.wake), None)
                    else:
                        _LOGGER.debug("Playing failure sound after empty STT transcript")
                        wake_led.stop_thinking()
                        _fail_turn(self, "stt", "stt_failed", "empty_transcript")
            elif event_type == event_error:
                if data.get("code") == _DUPLICATE_WAKE_UP_CODE:
                    wake_led.stop_thinking()
                    _LOGGER.debug("Wake race lost to another satellite; no failure sound")
                    return
                wake_led.stop_thinking()
                _LOGGER.debug("Playing failure sound after voice pipeline error")
                _fail_turn(self, "pipeline", "pipeline_error", "pipeline_error")

        def _tts_finished(self, *args: Any, **kwargs: Any) -> None:
            player = getattr(self.state, "tts_player", None)
            if player is not None:
                player._sayso_last_playback_end = time.monotonic()
            wake_led.stop_thinking()
            _cancel_vad_warmup(self)
            original_tts_finished(self, *args, **kwargs)
            trace.playback_completed()
            trace.finish()
            _finish_capture(self, transcript="", failed_reason="no_stt_end")
            if getattr(self, "_chime_rearm_pending", False):
                return
            if wake_hook is not None:
                wake_hook.rearm()

        def stop_listening(self) -> None:
            self._sayso_failure_token = None
            self._chime_rearm_pending = False
            wake_led.stop_thinking()
            _cancel_vad_warmup(self)
            original_stop_listening(self)
            trace.fail("playback", "playback_interrupted")
            trace.finish()
            _finish_capture(self, transcript="", failed_reason="interrupted")
            if wake_hook is not None:
                wake_hook.rearm()

        def handle_audio(self, audio_chunk: bytes, audio_chunk_2: Any = None) -> None:
            if stt_capture is not None and getattr(self, "_sayso_capture_id", None):
                stt_capture.tap(audio_chunk)
            original_handle_audio(self, audio_chunk, audio_chunk_2)

        return handle_voice_event, _tts_finished, stop_listening, handle_audio

    def _abort_wake_turn(self, pipeline: Any, token: object, reason: str) -> bool:
        with _stt_lock(pipeline):
            if token is not getattr(self, "_sayso_wake_token", None) or not pipeline._pipeline_active:
                return False
            if getattr(pipeline, "_sayso_stt_done", False):
                _LOGGER.warning(
                    "Wake abort %s after STT finished; too late to abort", reason
                )
                return False
            self._sayso_wake_token = None
            pipeline._sayso_aborted = True
            pipeline._sayso_turn_id = None
            wake_led.stop_thinking()
            _cancel_vad_warmup(pipeline)
            pipeline._is_streaming_audio = False
            pipeline._pipeline_active = False
            if getattr(pipeline, "_sayso_run_requested", False):
                from aioesphomeapi.api_pb2 import VoiceAssistantRequest

                pipeline._sayso_vetoed = True
                self.send_messages([VoiceAssistantRequest(start=False)])
            _finish_capture(pipeline, transcript="", failed_reason=reason)
            unduck = getattr(pipeline, "unduck", None)
            if callable(unduck):
                unduck()
            pipeline._emit(LVAEvent.IDLE)
            trace.fail("wake", reason)
            trace.finish()
            if wake_hook is not None:
                wake_hook.rearm()
            return True

    def _sayso_reject_wake(self, token: object, score: float) -> bool:
        pipeline = self.pipeline
        if token is not getattr(self, "_sayso_wake_token", None) or not pipeline._pipeline_active:
            return False
        _LOGGER.warning(
            "Koda check rejected the wake (score %.2f); aborting the run", score
        )
        return _abort_wake_turn(self, pipeline, token, "koda_check_reject")

    def _sayso_abort_wake(self, token: object, reason: str) -> bool:
        return _abort_wake_turn(self, self.pipeline, token, reason)

    original_init: Callable[..., None] = protocol.__init__

    def __init__(self: Any, *args: Any, **kwargs: Any) -> None:
        original_init(self, *args, **kwargs)
        self.supported_features = (
            getattr(self, "supported_features", 0) | WAKE_WORD_AUDIO_FEATURE
        )

    original_handle_message: Callable[..., Any] = protocol.handle_message

    def handle_message(self: Any, msg: Any) -> Any:
        from aioesphomeapi.api_pb2 import SubscribeVoiceAssistantRequest

        if isinstance(msg, SubscribeVoiceAssistantRequest):
            self._sayso_wake_audio = bool(
                msg.subscribe and msg.flags & WAKE_WORD_AUDIO_SUBSCRIPTION
            )
        return original_handle_message(self, msg)

    protocol.__init__ = __init__
    protocol.handle_message = handle_message
    protocol._sayso_reject_wake = _sayso_reject_wake
    protocol._sayso_abort_wake = _sayso_abort_wake

    original_send_messages: Callable[..., Any] = protocol.send_messages

    def send_messages(self: Any, msgs: Any) -> Any:
        msgs = _with_wake_word_audio_bytes(self, list(msgs))
        return original_send_messages(self, msgs)

    protocol.send_messages = send_messages

    def _wrap_duck(pipeline: type) -> None:
        original_duck: Callable[..., None] | None = getattr(pipeline, "duck", None)

        def duck(self: Any, *args: Any, **kwargs: Any) -> None:
            if original_duck is not None:
                original_duck(self, *args, **kwargs)
            owner = args[0] if args else kwargs.get("owner", "conversation")
            if owner == "conversation":
                alarm_player = getattr(self.state, "alarm_player", None)
                if alarm_player is not None:
                    alarm_player.duck("conversation", factor=0.0)

        pipeline.duck = duck

    for pipeline in (StandardPipeline, WakeWordVerificationPipeline):
        _wrap_duck(pipeline)
        handle_voice_event, tts_finished, stop_listening, handle_audio = _pipeline_hooks(
            pipeline
        )
        pipeline.wakeup = wakeup
        pipeline.handle_voice_event = handle_voice_event
        pipeline._tts_finished = tts_finished
        pipeline.stop_listening = stop_listening
        pipeline.handle_audio = handle_audio
