from __future__ import annotations

import asyncio
import logging
import threading
from typing import Any, Callable, Optional

from .arbitration import Result, WakeArbiter, measure_energy, round_tenth

from .buffer import PrerollFlush, WakeAudioBuffer, WakeSpanAudio
from .capture import WakeCaptureRing
from .detection import Detection
from .livekit import HOP_SAMPLES, SAMPLE_RATE, WINDOW_SAMPLES
from .mining import HardNegativeMiner
from .provider import WakeWordProvider
from .worker import WakeInferenceWorker

_LOGGER = logging.getLogger(__name__)


_RING_HEADROOM_SAMPLES = SAMPLE_RATE * 5


def wake_ring_capacity(preroll_ms: int, arbitration_window_ms: int = 0) -> int:
    need_ms = preroll_ms
    if arbitration_window_ms > 0:
        need_ms = max(need_ms, 3000, WAKE_SPAN_MS + 2 * int(arbitration_window_ms))
    return (
        need_ms * SAMPLE_RATE // 1000
        + WINDOW_SAMPLES
        + HOP_SAMPLES
        + _RING_HEADROOM_SAMPLES
    )


DEFAULT_WAKE_SKIP_MS = 120
WAKE_SPAN_MS = 1200


def _satellite_pipeline(satellite: Any) -> Any:
    if satellite is None or not hasattr(satellite, "pipeline"):
        return None
    return satellite.pipeline


class _ArbitrationAttempt:
    def __init__(self, token: object, detection: Detection, satellite: Any, pipeline: Any, capture_id: Any, energy: float, generation: int = 0) -> None:
        self.token = token
        self.detection = detection
        self.satellite = satellite
        self.pipeline = pipeline
        self.capture_id = capture_id
        self.energy = energy
        self.generation = generation
        self.lock = threading.Lock()
        self.koda_rejected = False
        self.koda_score: float | None = None
        self.started = False
        self.phase = "pending"
        self.stale = False
        self.logged = False
        self.initial_rivals: tuple[Any, ...] = ()
        self.energy_measured = True
        self.claim_won = False
        self.wake_blocked_reason: str | None = None


def _is_muted(satellite: Any, pipeline: Any = None) -> bool:
    for owner in (pipeline, satellite):
        try:
            if owner is not None and getattr(owner.state, "muted", False):
                return True
        except Exception:
            pass
    return False


def _pipeline_active(pipeline: Any) -> bool:
    if pipeline is None:
        return False
    if hasattr(pipeline, "_pipeline_active"):
        return bool(getattr(pipeline, "_pipeline_active", False))
    return bool(getattr(pipeline, "active", False))


def _pipeline_muted(pipeline: Any) -> bool:
    try:
        return bool(getattr(pipeline.state, "muted", False))
    except Exception:
        return False


class _WakePhrase:
    def __init__(self, phrase: str) -> None:
        self.wake_word = phrase
        self.id = "sayso"


class SaySoExternalWakeHook:
    def __init__(
        self,
        provider: WakeWordProvider,
        *,
        preroll_ms: int = 0,
        wake_skip_ms: int = DEFAULT_WAKE_SKIP_MS,
        capture_ring: WakeCaptureRing | None = None,
        miner: HardNegativeMiner | None = None,
        koda_check: Any = None,
        arbiter: WakeArbiter | None = None,
        arbitration_offset_db: float = 0.0,
    ) -> None:
        self._provider = provider
        self._buffer = WakeAudioBuffer(WINDOW_SAMPLES, HOP_SAMPLES)
        self._arbiter = arbiter
        self._arbitration_offset_db = float(arbitration_offset_db)
        ring_capacity = wake_ring_capacity(
            preroll_ms,
            arbitration_window_ms=getattr(arbiter, "window_ms", 0) if arbiter is not None else 0,
        )
        self._ring = (
            capture_ring if capture_ring is not None else WakeCaptureRing(ring_capacity)
        )
        self._miner = miner
        if self._miner is not None:
            self._miner.bind_ring(self._ring)
        self._preroll_ms = int(preroll_ms)
        self._wake_skip_ms = wake_skip_ms
        self._worker = WakeInferenceWorker(provider.predict_window)
        self._suspended = False
        self._get_satellite: Callable[[], Any] | None = None
        self._detection_index: int | None = None
        self._wake_boundary: int | None = None
        self._koda_check = koda_check
        self._arb_loop: asyncio.AbstractEventLoop | None = None
        self._arb_thread: threading.Thread | None = None
        self._arb_lock = threading.Lock()
        self._pending: Any | None = None
        self._active_attempt: Any | None = None
        self._generation = 0
        self._resolver_tasks: set[asyncio.Task[Any]] = set()
        self._shutting_down = False

    def bind_satellite(self, getter: Callable[[], Any]) -> None:
        self._get_satellite = getter

    @property
    def last_detection_index(self) -> int | None:
        return self._detection_index

    def start(self) -> None:
        self._start_arbiter_loop()
        self._provider.start()
        self._worker.start(self._on_detection)

    def shutdown(self) -> None:
        self._worker.shutdown()
        self._stop_arbiter_loop()
        self._provider.shutdown()

    def _start_arbiter_loop(self) -> None:
        if self._arbiter is None or self._arb_thread is not None:
            return
        self._shutting_down = False
        loop = asyncio.new_event_loop()
        self._arb_loop = loop
        def _run_loop() -> None:
            asyncio.set_event_loop(loop)
            loop.run_forever()
        self._arb_thread = threading.Thread(target=_run_loop, name="sayso-arbiter", daemon=True)
        self._arb_thread.start()
        try:
            future = asyncio.run_coroutine_threadsafe(self._arbiter.start(), loop)
        except Exception:
            _LOGGER.exception("Wake arbitration start scheduling failed; failing open")
            return

        def _started(done: Any) -> None:
            try:
                done.result()
            except Exception:
                _LOGGER.exception("Wake arbitration start failed; failing open")

        future.add_done_callback(_started)

    def _stop_arbiter_loop(self) -> None:
        loop = self._arb_loop
        thread = self._arb_thread
        if loop is None and thread is None:
            return
        self._arb_loop = None
        self._arb_thread = None
        if loop is None:
            return
        try:
            if loop.is_running():
                future = asyncio.run_coroutine_threadsafe(self._stop_arbiter(), loop)
                future.result(timeout=10.0)
        except Exception:
            _LOGGER.exception("Wake arbitration stop failed")
        try:
            loop.call_soon_threadsafe(loop.stop)
        except RuntimeError:
            pass
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2.0)
        try:
            loop.close()
        except Exception:
            pass

    async def _stop_arbiter(self) -> None:
        self._shutting_down = True
        with self._arb_lock:
            pending = self._pending
            self._pending = None
        if pending is not None and not pending.started:
            pending.stale = True
            self.discard_detection()
        tasks = list(self._resolver_tasks)
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        if self._arbiter is not None:
            try:
                await self._arbiter.stop()
            except Exception:
                _LOGGER.exception("Wake arbitration stop failed")

    def suspend(self) -> None:
        self._suspended = True
        self._mark_wake_boundary()
        self._provider.suspend()

    def resume(self) -> None:
        self._suspended = False
        self._mark_wake_boundary()
        self._provider.resume()

    def rearm(self) -> None:
        self._generation += 1
        self._active_attempt = None
        self._buffer.rearm_with_silence()
        if self._miner is not None:
            trigger = (
                self._detection_index
                if self._detection_index is not None
                else self._ring.end_index
            )
            self._miner.snapshot_pre_trigger(trigger, synthetic_padding=True)
            self._miner.note_rearm()
        self._ring.reset()
        self._detection_index = None
        self._provider.reset()
        self._mark_wake_boundary()
        self.resume()

    def _mark_wake_boundary(self) -> None:
        self._worker.clear()
        self._wake_boundary = self._ring.end_index

    def discard_detection(self) -> None:
        self._detection_index = None

    def flush_preroll(self, satellite: Any) -> PrerollFlush:
        detection_index = self._detection_index
        if detection_index is None:
            detection_index = self._ring.end_index
        skip_samples = max(0, self._wake_skip_ms) * SAMPLE_RATE // 1000
        trim_index = detection_index - skip_samples
        span_start = self._ring.available_span()[0]
        emitted_start = max(trim_index, self._ring.stt_cursor, span_start)
        origin = self._ring.origin
        underflow = origin <= trim_index < span_start
        pcm = self._ring.flush_from(trim_index)
        result = PrerollFlush(
            pcm=pcm,
            start_index=emitted_start,
            end_index=self._ring.end_index,
            underflow=underflow,
        )
        if result.underflow:
            _LOGGER.warning(
                "Preroll underflow: detection_index=%s trim_index=%s ring_span=%s",
                detection_index,
                trim_index,
                self._ring.available_span(),
            )
        elif trim_index < origin:
            _LOGGER.debug(
                "Preroll cold start: trim_index=%s predates epoch origin=%s",
                trim_index,
                origin,
            )
        if result.pcm and satellite is not None:
            satellite.handle_audio(result.pcm, None)
        self._detection_index = None
        return result

    def take_wake_audio(self) -> WakeSpanAudio:
        detection_index = self._detection_index
        if detection_index is None:
            detection_index = self._ring.end_index
        span_start = detection_index - WAKE_SPAN_MS * SAMPLE_RATE // 1000
        underflow = self._ring.origin <= span_start < self._ring.available_span()[0]
        span = self._ring.read(span_start, detection_index)
        command = self._ring.flush_from(detection_index)
        span_ms = len(span) * 1000 // (2 * SAMPLE_RATE)
        return WakeSpanAudio(span, command, span_ms, underflow)

    def feed_pcm(self, state: Any, pcm_s16le: bytes) -> None:
        if state is not None and self._get_satellite is None:
            self.bind_satellite(lambda: getattr(state, "satellite", None))
        if not pcm_s16le:
            return
        end_index = self._ring.append(pcm_s16le)
        if self._miner is not None:
            self._miner.feed_audio(pcm_s16le, end_index)
        if self._detection_index is None:
            self._forward_live(state)
        if self._suspended:
            return
        if self._buffer.feed(pcm_s16le):
            self._worker.submit(
                self._buffer.window(), end_index - self._buffer.pending_lag
            )

    def _forward_live(self, state: Any) -> None:
        pipeline = _satellite_pipeline(state.satellite if state is not None else None)
        if pipeline is None or not pipeline._is_streaming_audio:
            return
        pending = self._ring.drain_after_cursor()
        if pending:
            pipeline.handle_audio(pending, None)

    def _on_detection(self, detection: Detection) -> None:
        if (
            detection.sample_index is not None
            and self._wake_boundary is not None
            and detection.sample_index <= self._wake_boundary
        ):
            if (
                self._miner is not None
                and self._miner.latest_detection_capture_id is not None
            ):
                self._miner.publish_wake_outcome(
                    self._miner.latest_detection_capture_id,
                    accepted=False,
                    suppressed=True,
                    reason="stale_before_wake_boundary",
                )
            return
        if self._pending is not None:
            if (
                self._miner is not None
                and self._miner.latest_detection_capture_id is not None
            ):
                self._miner.publish_wake_outcome(
                    self._miner.latest_detection_capture_id,
                    accepted=False,
                    suppressed=True,
                    reason="arbitration_pending",
                )
            return
        if detection.sample_index is not None:
            self._detection_index = detection.sample_index
            if self._miner is not None:
                self._miner.snapshot_pre_trigger(detection.sample_index)
        capture_id = (
            self._miner.latest_detection_capture_id if self._miner is not None else None
        )
        satellite = self._get_satellite() if self._get_satellite else None
        pipeline = _satellite_pipeline(satellite)
        if pipeline is None or _pipeline_active(pipeline):
            if self._miner is not None and capture_id is not None:
                self._miner.publish_wake_outcome(
                    capture_id,
                    accepted=False,
                    suppressed=True,
                    reason="pipeline_active_or_unbound",
                )
            self.discard_detection()
            return
        if _is_muted(satellite, pipeline):
            if self._miner is not None and capture_id is not None:
                self._miner.publish_wake_outcome(
                    capture_id,
                    accepted=False,
                    suppressed=True,
                    reason="muted",
                )
            self.discard_detection()
            return
        if (
            self._arbiter is not None
            and self._arb_loop is not None
            and not self._shutting_down
        ):
            self._begin_arbitration(detection, satellite, pipeline, capture_id)
            return
        if capture_id is not None:
            setattr(satellite, "_sayso_wake_capture_id", capture_id)
        if self._koda_check is not None and detection.sample_index is not None:
            token = object()
            setattr(satellite, "_sayso_wake_token", token)
            reject = getattr(satellite, "_sayso_reject_wake", None)
            if reject is not None:
                self._koda_check.start(
                    self._ring,
                    detection.sample_index,
                    lambda score: reject(token, score),
                )
        try:
            pipeline.wakeup(_WakePhrase(detection.phrase))
        except Exception:
            _LOGGER.exception("Unexpected error forwarding SaySo wake detection")

    def _begin_arbitration(self, detection: Detection, satellite: Any, pipeline: Any, capture_id: Any) -> None:
        token = object()
        if detection.sample_index is None:
            self._fail_open_attempt(
                _ArbitrationAttempt(
                    token, detection, satellite, pipeline, capture_id, 0.0, self._generation
                )
            )
            return
        start = detection.sample_index - 3 * SAMPLE_RATE
        lo = max(start, self._ring.available_span()[0])
        energy = measure_energy(self._ring.read(lo, detection.sample_index), offset=self._arbitration_offset_db)
        attempt = _ArbitrationAttempt(
            token,
            detection,
            satellite,
            pipeline,
            capture_id,
            energy if energy is not None else 0.0,
            self._generation,
        )
        attempt.energy_measured = energy is not None
        if capture_id is not None:
            setattr(satellite, "_sayso_wake_capture_id", capture_id)
        with self._arb_lock:
            if self._pending is not None or self._shutting_down:
                self.discard_detection()
                return
            self._pending = attempt
        setattr(satellite, "_sayso_wake_token", token)
        self._start_koda(attempt)
        if energy is None:
            self._fail_open_attempt(attempt)
            return
        loop = self._arb_loop
        if loop is None or self._arbiter is None:
            self._fail_open_attempt(attempt)
            return
        try:
            asyncio.run_coroutine_threadsafe(self._resolve_arbitration(attempt), loop)
        except Exception:
            _LOGGER.exception("Wake arbitration scheduling failed; failing open")
            self._fail_open_attempt(attempt)

    def _start_koda(self, attempt: _ArbitrationAttempt) -> None:
        if self._koda_check is None or attempt.detection.sample_index is None:
            return
        try:
            self._koda_check.start(self._ring, attempt.detection.sample_index, lambda score: self._on_koda(attempt, score))
        except Exception:
            _LOGGER.exception("Koda check start failed")

    def _on_koda(self, attempt: _ArbitrationAttempt, score: float) -> None:
        with attempt.lock:
            if attempt.phase == "pending":
                attempt.koda_rejected = True
                attempt.koda_score = score
                return
            if attempt.phase == "starting":
                return
            started = attempt.started
        if started and attempt.claim_won:
            _LOGGER.warning(
                "Wake arbitration won but Koda check rejected the wake (score %s) after wakeup; peer may already have yielded and the arbitration protocol has no retract",
                score,
            )
            reject = getattr(attempt.satellite, "_sayso_reject_wake", None)
            if reject is not None:
                reject(attempt.token, score)

    def _clear_pending(self, attempt: _ArbitrationAttempt) -> None:
        with self._arb_lock:
            if self._pending is attempt:
                self._pending = None

    def _publish(self, attempt: _ArbitrationAttempt, reason: str) -> None:
        if self._miner is not None and attempt.capture_id is not None:
            self._miner.publish_wake_outcome(attempt.capture_id, accepted=False, suppressed=True, reason=reason)

    def _log_arbitration(self, attempt: _ArbitrationAttempt, result: Result | None, outcome: str) -> None:
        if attempt.logged:
            return
        attempt.logged = True
        rivals: list[Any] = []
        seen: set[tuple[Any, Any]] = set()
        for rival in list(attempt.initial_rivals) + list(result.rivals if result is not None else ()):
            key = (getattr(rival, "id", None), getattr(rival, "nonce", None))
            if key in seen:
                continue
            seen.add(key)
            rivals.append(rival)
        own_at = result.claim.received_at if result is not None else None
        parts = []
        for rival in rivals:
            offset = None
            if own_at is not None:
                offset = (rival.received_at - own_at) * 1000.0
            parts.append(f"{rival.address} energy={rival.energy} offset_ms={offset}")
        energy_label = (
            round_tenth(attempt.energy) if attempt.energy_measured else "unavailable"
        )
        _LOGGER.info(
            "Wake arbitration energy=%s rivals=%s result=%s",
            energy_label,
            parts,
            outcome,
        )

    def _wake_attempt(self, attempt: _ArbitrationAttempt) -> bool:
        pipeline = attempt.pipeline
        with attempt.lock:
            if attempt.phase != "pending":
                return attempt.started
            attempt.phase = "starting"
            if (
                _is_muted(attempt.satellite, pipeline)
                or pipeline is None
                or _pipeline_active(pipeline)
                or getattr(pipeline, "_tts_played", False)
            ):
                attempt.phase = "done"
                attempt.wake_blocked_reason = "pipeline_active_or_unbound"
                self._publish(attempt, "pipeline_active_or_unbound")
                self._clear_pending(attempt)
                self.discard_detection()
                return False
            if attempt.koda_rejected:
                attempt.phase = "done"
                if attempt.claim_won:
                    _LOGGER.warning(
                        "Wake arbitration won but Koda check rejected the wake (score %s); peer may already have yielded and the arbitration protocol has no retract",
                        attempt.koda_score,
                    )
                attempt.wake_blocked_reason = "koda_check_reject"
                self._publish(attempt, "koda_check_reject")
                self._clear_pending(attempt)
                self.rearm()
                return False
            try:
                pipeline.wakeup(_WakePhrase(attempt.detection.phrase))
            except Exception:
                attempt.phase = "done"
                self._clear_pending(attempt)
                _LOGGER.exception("Unexpected error forwarding SaySo wake detection")
                return False
            if hasattr(pipeline, "_pipeline_active") and not _pipeline_active(pipeline):
                attempt.phase = "done"
                self._clear_pending(attempt)
                self.discard_detection()
                return False
            attempt.started = True
            attempt.phase = "done"
            self._active_attempt = attempt
            self._clear_pending(attempt)
            return True

    def _fail_open_attempt(self, attempt: _ArbitrationAttempt) -> None:
        attempt.claim_won = False
        self._log_arbitration(attempt, None, "fail_open")
        self._wake_attempt(attempt)

    def _lose_attempt(self, attempt: _ArbitrationAttempt, result: Result) -> None:
        self._log_arbitration(attempt, result, "lost")
        self._publish(attempt, "arbitration_lost")
        self._clear_pending(attempt)
        self.rearm()

    def _late_lose_attempt(self, attempt: _ArbitrationAttempt, result: Result) -> None:
        pipeline = attempt.pipeline
        if (
            not attempt.started
            or attempt.generation != self._generation
            or self._active_attempt is not attempt
            or getattr(attempt.satellite, "_sayso_wake_token", None) is not attempt.token
            or not _pipeline_active(pipeline)
            or _pipeline_muted(pipeline)
        ):
            return
        if getattr(pipeline, "_sayso_stt_done", False):
            if not attempt.logged:
                self._log_arbitration(attempt, result, "lost_late_stt_retained")
            return
        abort = getattr(attempt.satellite, "_sayso_abort_wake", None)
        if abort is not None and abort(attempt.token, "arbitration_lost"):
            self._log_arbitration(attempt, result, "lost_late")
            self._publish(attempt, "arbitration_lost")

    async def _resolve_arbitration(self, attempt: _ArbitrationAttempt) -> None:
        task = asyncio.current_task()
        if task is not None:
            self._resolver_tasks.add(task)
        try:
            arbiter = self._arbiter
            if arbiter is None:
                return
            try:
                initial = await arbiter.claim(attempt.detection.phrase, attempt.energy)
            except asyncio.CancelledError:
                raise
            except Exception:
                _LOGGER.exception("Wake arbitration claim failed; failing open")
                if self._pending is attempt and not attempt.stale:
                    self._fail_open_attempt(attempt)
                return
            attempt.initial_rivals = initial.rivals
            attempt.claim_won = bool(initial.won and not initial.fail_open)
            if not initial.won:
                if self._pending is attempt and not attempt.stale and not self._shutting_down and attempt.generation == self._generation:
                    self._lose_attempt(attempt, initial)
                return
            if self._pending is not attempt or attempt.stale or self._shutting_down or attempt.generation != self._generation:
                return
            if not self._wake_attempt(attempt):
                if not attempt.logged:
                    self._log_arbitration(
                        attempt,
                        initial,
                        attempt.wake_blocked_reason or "blocked",
                    )
                return
            try:
                final = await arbiter.wait_late(initial)
            except asyncio.CancelledError:
                raise
            except Exception:
                _LOGGER.exception("Wake arbitration late wait failed; failing open")
                return
            if attempt.stale or self._shutting_down or attempt.generation != self._generation:
                return
            if not final.won:
                self._late_lose_attempt(attempt, final)
                return
            if not attempt.logged:
                outcome = (
                    "fail_open"
                    if initial.fail_open or final.fail_open
                    else "won"
                )
                self._log_arbitration(attempt, final, outcome)
        finally:
            if task is not None:
                self._resolver_tasks.discard(task)


def install_external_wake_hook(_lva_main: Any, hook: SaySoExternalWakeHook) -> None:
    from linux_voice_assistant.external_wake import set_provider

    set_provider(hook.feed_pcm)
