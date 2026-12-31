from __future__ import annotations

import logging
import os
import sys
from functools import partial

from . import wake_led
from .cli import _pulse_device
from .config import load_config
from .events import install_voice_handlers
from .playback import configure_pulse_mpv, install_playback_recovery
from .process_audio import (
    NativeClipTally,
    install_native_rate_capture,
    install_wake_audio_path,
)
from .wake.capture import WakeCaptureRing
from .wake.hook import SaySoExternalWakeHook, wake_ring_capacity
from .wake import livekit
from .wake.livekit import LiveKitWakeWordProvider
from .wake.mining import HardNegativeMiner
from .wake.provider import WakeWordProvider
from .wake.stt_capture import SttAudioRecorder

_LOGGER = logging.getLogger(__name__)


def _configure_mpv() -> None:
    configure_pulse_mpv()
    install_playback_recovery()


def _build_wake_provider(
    cfg,
    miner: HardNegativeMiner | None,
) -> WakeWordProvider:
    common = {
        "model_path": cfg.wake_word.model,
        "phrase": cfg.wake_word.phrase,
        "threshold": cfg.wake_word.threshold,
        "refractory_seconds": cfg.wake_word.refractory_seconds,
        "miner": miner,
    }
    if cfg.wake_word.provider == "koda_stream":
        from .wake.koda_stream import KodaStreamProvider

        return KodaStreamProvider(
            **common, anchor_model_path=cfg.wake_word.anchor_model
        )
    if cfg.wake_word.provider != "livekit":
        raise SystemExit(f"Unsupported wake_word.provider: {cfg.wake_word.provider}")
    ww = cfg.wake_word
    factory = None
    if getattr(ww, "dma_kws_model", None) is not None:
        from .wake.dma_kws_verifier import DmaKwsVerifier

        factory = partial(
            DmaKwsVerifier,
            ww.dma_kws_model,
            list(ww.dma_kws_phonemes),
            ww.dma_kws_threshold,
        )
    return LiveKitWakeWordProvider(
        **common,
        verifier_factory=factory,
        verifier_path=getattr(cfg.wake_word, "verifier", None),
        verifier_threshold=getattr(cfg.wake_word, "verifier_threshold", None),
    )


def main() -> None:
    wake_led.stop_thinking()
    cfg = load_config()

    argv = [
        "linux-voice-assistant",
        "--name",
        cfg.satellite.name,
        "--device-name",
        cfg.satellite.device_name,
        "--port",
        str(cfg.home_assistant.port),
        "--audio-input-device",
        cfg.audio.input_device,
        "--audio-output-device",
        f"pulse/{_pulse_device(cfg.audio.output_device)}",
        "--audio-input-channels",
        str(cfg.audio.channels),
        "--mic-noise-suppression",
        str(cfg.audio.noise_suppression),
        "--mic-auto-gain",
        str(cfg.audio.auto_gain),
        "--refractory-seconds",
        str(cfg.wake_word.refractory_seconds),
        "--continue-conversation-delay",
        str(cfg.wake_word.post_tts_cooldown_ms / 1000.0),
        "--disable-peripheral-api",
        "--enable-sendspin-bridge",
        "0",
        "--disable-built-in-wake-word",
        "--pipeline-ended-sound",
        "",
    ]
    if os.environ.get("SAYSO_DEBUG") == "1":
        argv.append("--debug")
    if preferences_file := os.environ.get("PREFERENCES_FILE"):
        argv.extend(("--preferences-file", preferences_file))

    sys.argv = argv

    mine_dir = getattr(cfg.wake_word, "mine_dir", None)
    native_clip_tally = NativeClipTally()
    miner = None
    if mine_dir is not None:
        mine_threshold = float(getattr(cfg.wake_word, "mine_threshold", 0.1))
        miner = HardNegativeMiner(
            mine_dir,
            mine_threshold=mine_threshold,
            detect_threshold=cfg.wake_word.threshold,
            sample_rate=cfg.audio.sample_rate,
            provider=cfg.wake_word.provider,
            hop_samples=livekit.HOP_SAMPLES,
            model_path=cfg.wake_word.model,
            processing_settings={
                "capture_rate": cfg.audio.capture_rate,
                "channels": cfg.audio.channels,
                "mic_gain_db": cfg.audio.mic_gain_db,
                "noise_suppression": cfg.audio.noise_suppression,
                "auto_gain": cfg.audio.auto_gain,
            },
            native_clip_count=lambda: native_clip_tally.count,
            pre_context_ms=getattr(cfg.wake_word, "mine_pre_context_ms", 500),
            post_context_ms=getattr(cfg.wake_word, "mine_post_context_ms", 500),
            detection_pre_context_ms=cfg.wake_word.mine_detection_pre_context_ms,
            detection_post_context_ms=cfg.wake_word.mine_detection_post_context_ms,
            post_deadline_ms=getattr(cfg.wake_word, "mine_post_deadline_ms", 1000),
            queue_size=getattr(cfg.wake_word, "mine_queue_size", 32),
            max_records=getattr(cfg.wake_word, "mine_max_records", 2000),
            max_bytes=getattr(cfg.wake_word, "mine_max_bytes", 256 * 1024 * 1024),
            detection_cap=getattr(cfg.wake_word, "mine_detection_cap", 800),
            near_cap=getattr(cfg.wake_word, "mine_near_cap", 1000),
            below_cap=getattr(cfg.wake_word, "mine_below_cap", 200),
            below_sample_rate=getattr(cfg.wake_word, "mine_below_sample_rate", 0.002),
        )
        miner.start()
        miner.drain_acks()
        _LOGGER.info(
            "Wake hard-negative mining enabled: %s (score >= %.2f)",
            mine_dir,
            mine_threshold,
        )

    provider = _build_wake_provider(cfg, miner)
    if not provider.available:
        raise SystemExit(
            "Wake detection is not operational. "
            f"Model path: {cfg.wake_word.model}. "
            "Run: sayso-satellite test-wake-word"
        )

    import linux_voice_assistant.__main__ as lva_main
    from linux_voice_assistant.satellite import VoiceSatelliteProtocol

    ring_pre_ms = max(
        cfg.wake_word.preroll_ms,
        getattr(cfg.wake_word, "mine_detection_pre_context_ms", 0),
    )
    arbiter = None
    arbitration_window_ms = int(getattr(cfg.wake_word, "arbitration_window_ms", 400) or 400)
    if getattr(cfg.wake_word, "arbitration", False):
        from .wake.arbitration import WakeArbiter

        arbiter = WakeArbiter(window_ms=arbitration_window_ms)
    ring_capacity = wake_ring_capacity(
        ring_pre_ms,
        arbitration_window_ms=arbitration_window_ms if arbiter is not None else 0,
    )

    koda_check = None
    if getattr(cfg.wake_word, "koda_check", None) is not None:
        from .wake.koda_check import load_koda_check

        koda_check = load_koda_check(
            cfg.wake_word.koda_check,
            cfg.wake_word.koda_check_threshold,
            cfg.wake_word.koda_check_post_ms,
            cfg.wake_word.koda_check_pre_ms,
            wake_model=provider._model if cfg.wake_word.koda_check_align else None,
            wake_key=provider._score_key,
            early=cfg.wake_word.koda_check_early,
            margin=cfg.wake_word.koda_check_margin,
            reject_margin=cfg.wake_word.koda_check_reject_margin,
            stop_at_drop=cfg.wake_word.koda_check_stop_at_drop,
            peak_hops=cfg.wake_word.koda_check_peak_hops,
            labial=cfg.wake_word.koda_check_labial,
            quiet_db=cfg.wake_word.koda_check_quiet_db,
        )

    wake_hook = SaySoExternalWakeHook(
        provider,
        preroll_ms=cfg.wake_word.preroll_ms,
        wake_skip_ms=cfg.wake_word.wake_skip_ms,
        capture_ring=WakeCaptureRing(ring_capacity),
        miner=miner,
        koda_check=koda_check,
        arbiter=arbiter,
        arbitration_offset_db=getattr(cfg.wake_word, "arbitration_offset_db", 0.0),
    )

    raw_ring = None
    if miner is not None:
        raw_ring = WakeCaptureRing(ring_capacity)
        miner.bind_raw_ring(raw_ring)
    capture = None
    if getattr(cfg.audio, "stt_capture_enabled", False):
        capture_dir = getattr(cfg.audio, "stt_capture_dir", None)
        sample_rate = getattr(cfg.audio, "sample_rate", 16000)
        capture = SttAudioRecorder(
            capture_dir,
            sample_rate=sample_rate,
            capture_rate=getattr(cfg.audio, "capture_rate", sample_rate),
            mic_gain_db=getattr(cfg.audio, "mic_gain_db", 0.0),
            noise_suppression=cfg.audio.noise_suppression,
            auto_gain=cfg.audio.auto_gain,
            native_clip_tally=native_clip_tally,
        )
        capture.start()

    install_native_rate_capture(
        lva_main,
        capture_rate=getattr(
            cfg.audio, "capture_rate", getattr(cfg.audio, "sample_rate", 16000)
        ),
        gain_db=getattr(cfg.audio, "mic_gain_db", 0.0),
        channels=cfg.audio.channels,
        auto_gain=cfg.audio.auto_gain,
        noise_suppression=cfg.audio.noise_suppression,
        native_clip_tally=native_clip_tally,
        raw_sink=raw_ring.append if raw_ring is not None else None,
    )
    install_wake_audio_path(lva_main, wake_hook)
    install_voice_handlers(
        VoiceSatelliteProtocol,
        cfg.sounds,
        wake_hook,
        aec_gate_ms=float(getattr(cfg.audio, "aec_gate_ms", 0)),
        stt_capture=capture,
        wake_miner=miner,
    )
    _configure_mpv()
    try:
        lva_main.run()
    finally:
        if miner is not None:
            miner.stop()
        if capture is not None:
            capture.stop()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    main()
