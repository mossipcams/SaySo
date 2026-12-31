from __future__ import annotations

import math
import socket
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

CONFIG_PATH = Path("/etc/sayso-satellite/config.yaml")
SECRETS_PATH = Path("/etc/sayso-satellite/secrets.yaml")


@dataclass
class SatelliteCfg:
    name: str
    device_name: str
    area: str


@dataclass
class HomeAssistantCfg:
    port: int


@dataclass
class AudioCfg:
    input_device: str
    output_device: str
    sample_rate: int
    channels: int
    noise_suppression: int
    auto_gain: int
    capture_rate: int = 44100
    mic_gain_db: float = 0.0
    aec_gate_ms: int = 0
    stt_capture_dir: Path | None = None
    stt_capture_enabled: bool = True


@dataclass
class WakeWordCfg:
    provider: str
    phrase: str
    model: Path
    threshold: float
    refractory_seconds: float
    preroll_ms: int
    post_tts_cooldown_ms: int
    wake_skip_ms: int = 120
    mine_dir: Path | None = None
    mine_threshold: float = 0.1
    mine_pre_context_ms: int = 500
    mine_post_context_ms: int = 500
    mine_detection_pre_context_ms: int | None = None
    mine_detection_post_context_ms: int | None = None
    mine_post_deadline_ms: int = 1000
    mine_queue_size: int = 32
    mine_max_records: int = 2000
    mine_max_bytes: int = 256 * 1024 * 1024
    mine_detection_cap: int = 800
    mine_near_cap: int = 1000
    mine_below_cap: int = 200
    mine_below_sample_rate: float = 0.002
    verifier: Path | None = None
    verifier_threshold: float | None = None
    dma_kws_model: Path | None = None
    dma_kws_phonemes: tuple[str, ...] = ()
    dma_kws_threshold: float = 0.90
    koda_check: Path | None = None
    anchor_model: Path | None = None
    koda_check_threshold: float = -13.31
    koda_check_post_ms: int = 400
    koda_check_pre_ms: int = 1000
    koda_check_align: bool = False
    koda_check_early: tuple[tuple[int, float], ...] = ()
    koda_check_margin: float = 3.0
    koda_check_reject_margin: float | None = None
    koda_check_stop_at_drop: bool = False
    koda_check_peak_hops: int = 4
    koda_check_labial: float | None = None
    koda_check_quiet_db: float = -60.0
    arbitration: bool = False
    arbitration_window_ms: int = 400
    arbitration_offset_db: float = 0.0

    def __post_init__(self) -> None:
        if self.mine_detection_pre_context_ms is None:
            self.mine_detection_pre_context_ms = self.mine_pre_context_ms
        if self.mine_detection_post_context_ms is None:
            self.mine_detection_post_context_ms = self.mine_post_context_ms


@dataclass
class SoundsCfg:
    wake: Path
    failure: Path
    unavailable: Path


@dataclass
class AppConfig:
    satellite: SatelliteCfg
    home_assistant: HomeAssistantCfg
    audio: AudioCfg
    wake_word: WakeWordCfg
    sounds: SoundsCfg
    secrets: dict[str, Any]


def _req(d: dict, *keys: str) -> Any:
    cur: Any = d
    path = []
    for k in keys:
        path.append(k)
        if not isinstance(cur, dict) or k not in cur:
            raise ValueError(f"Missing config key: {'.'.join(path)}")
        cur = cur[k]
    return cur


def _str_tuple(value) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, (list, tuple)):
        return tuple(str(v) for v in value)
    return (str(value),)


def load_config(path: Path = CONFIG_PATH) -> AppConfig:
    if not path.is_file():
        raise ValueError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    secrets: dict[str, Any] = {}
    if SECRETS_PATH.is_file():
        with SECRETS_PATH.open("r", encoding="utf-8") as fh:
            secrets = yaml.safe_load(fh) or {}

    audio = AudioCfg(
        input_device=str(_req(raw, "audio", "input_device")),
        output_device=str(_req(raw, "audio", "output_device")),
        sample_rate=int(_req(raw, "audio", "sample_rate")),
        channels=int(_req(raw, "audio", "channels")),
        noise_suppression=int(_req(raw, "audio", "noise_suppression")),
        auto_gain=int(_req(raw, "audio", "auto_gain")),
        capture_rate=int(raw.get("audio", {}).get("capture_rate", 44100)),
        mic_gain_db=float(raw.get("audio", {}).get("mic_gain_db", 0.0)),
        aec_gate_ms=int(raw.get("audio", {}).get("aec_gate_ms", 0)),
        stt_capture_dir=(
            Path(raw["audio"]["stt_capture_dir"])
            if raw.get("audio", {}).get("stt_capture_dir")
            else None
        ),
        stt_capture_enabled=bool(raw.get("audio", {}).get("stt_capture_enabled", True)),
    )
    ww = WakeWordCfg(
        provider=str(_req(raw, "wake_word", "provider")),
        phrase=str(_req(raw, "wake_word", "phrase")),
        model=Path(_req(raw, "wake_word", "model")),
        threshold=float(_req(raw, "wake_word", "threshold")),
        refractory_seconds=float(_req(raw, "wake_word", "refractory_seconds")),
        preroll_ms=int(_req(raw, "wake_word", "preroll_ms")),
        post_tts_cooldown_ms=int(_req(raw, "wake_word", "post_tts_cooldown_ms")),
        wake_skip_ms=int(
            raw.get("wake_word", {}).get("wake_skip_ms", WakeWordCfg.wake_skip_ms)
        ),
        mine_dir=(
            Path(raw["wake_word"]["mine_dir"])
            if raw.get("wake_word", {}).get("mine_dir")
            else None
        ),
        mine_threshold=float(raw.get("wake_word", {}).get("mine_threshold", 0.1)),
        mine_pre_context_ms=int(
            raw.get("wake_word", {}).get("mine_pre_context_ms", 500)
        ),
        mine_post_context_ms=int(
            raw.get("wake_word", {}).get("mine_post_context_ms", 500)
        ),
        mine_detection_pre_context_ms=(
            int(raw["wake_word"]["mine_detection_pre_context_ms"])
            if raw.get("wake_word", {}).get("mine_detection_pre_context_ms") is not None
            else None
        ),
        mine_detection_post_context_ms=(
            int(raw["wake_word"]["mine_detection_post_context_ms"])
            if raw.get("wake_word", {}).get("mine_detection_post_context_ms")
            is not None
            else None
        ),
        mine_post_deadline_ms=int(
            raw.get("wake_word", {}).get("mine_post_deadline_ms", 1000)
        ),
        mine_queue_size=int(raw.get("wake_word", {}).get("mine_queue_size", 32)),
        mine_max_records=int(raw.get("wake_word", {}).get("mine_max_records", 2000)),
        mine_max_bytes=int(
            raw.get("wake_word", {}).get("mine_max_bytes", 256 * 1024 * 1024)
        ),
        mine_detection_cap=int(raw.get("wake_word", {}).get("mine_detection_cap", 800)),
        mine_near_cap=int(raw.get("wake_word", {}).get("mine_near_cap", 1000)),
        mine_below_cap=int(raw.get("wake_word", {}).get("mine_below_cap", 200)),
        mine_below_sample_rate=float(
            raw.get("wake_word", {}).get("mine_below_sample_rate", 0.002)
        ),
        verifier=(
            Path(raw["wake_word"]["verifier"])
            if raw.get("wake_word", {}).get("verifier")
            else None
        ),
        verifier_threshold=(
            float(raw["wake_word"]["verifier_threshold"])
            if raw.get("wake_word", {}).get("verifier_threshold") is not None
            else None
        ),
        dma_kws_model=(
            Path(raw["wake_word"]["dma_kws_model"])
            if raw.get("wake_word", {}).get("dma_kws_model")
            else None
        ),
        dma_kws_phonemes=_str_tuple(raw.get("wake_word", {}).get("dma_kws_phonemes")),
        dma_kws_threshold=float(
            raw.get("wake_word", {}).get("dma_kws_threshold", 0.90)
        ),
        koda_check=(
            Path(raw["wake_word"]["koda_check"])
            if raw.get("wake_word", {}).get("koda_check")
            else None
        ),
        koda_check_threshold=float(
            raw.get("wake_word", {}).get("koda_check_threshold", -13.31)
        ),
        koda_check_post_ms=int(raw.get("wake_word", {}).get("koda_check_post_ms", 400)),
        koda_check_pre_ms=int(raw.get("wake_word", {}).get("koda_check_pre_ms", 1000)),
        anchor_model=(
            Path(raw["wake_word"]["anchor_model"])
            if raw.get("wake_word", {}).get("anchor_model")
            else None
        ),
        koda_check_align=bool(raw.get("wake_word", {}).get("koda_check_align", False)),
        koda_check_early=tuple(
            (int(ms), float(th))
            for ms, th in raw.get("wake_word", {}).get("koda_check_early") or ()
        ),
        koda_check_margin=float(raw.get("wake_word", {}).get("koda_check_margin", 3.0)),
        koda_check_reject_margin=(
            None
            if raw.get("wake_word", {}).get("koda_check_reject_margin") is None
            else float(raw["wake_word"]["koda_check_reject_margin"])
        ),
        koda_check_stop_at_drop=bool(
            raw.get("wake_word", {}).get("koda_check_stop_at_drop", False)
        ),
        koda_check_peak_hops=int(
            raw.get("wake_word", {}).get("koda_check_peak_hops", 4)
        ),
        koda_check_labial=(
            None
            if raw.get("wake_word", {}).get("koda_check_labial") is None
            else float(raw["wake_word"]["koda_check_labial"])
        ),
        koda_check_quiet_db=float(
            raw.get("wake_word", {}).get("koda_check_quiet_db", -60.0)
        ),
        arbitration=raw.get("wake_word", {}).get("arbitration", False),
        arbitration_window_ms=raw.get("wake_word", {}).get(
            "arbitration_window_ms", WakeWordCfg.arbitration_window_ms
        ),
        arbitration_offset_db=raw.get("wake_word", {}).get("arbitration_offset_db", 0.0),
    )
    sounds = SoundsCfg(
        wake=Path(_req(raw, "sounds", "wake")),
        failure=Path(_req(raw, "sounds", "failure")),
        unavailable=Path(_req(raw, "sounds", "unavailable")),
    )
    cfg = AppConfig(
        satellite=SatelliteCfg(
            name=str(_req(raw, "satellite", "name")),
            device_name=str(_req(raw, "satellite", "device_name")),
            area=str(_req(raw, "satellite", "area")),
        ),
        home_assistant=HomeAssistantCfg(port=int(_req(raw, "home_assistant", "port"))),
        audio=audio,
        wake_word=ww,
        sounds=sounds,
        secrets=secrets,
    )
    validate_config(cfg, check_port_bind=False)
    return cfg


def validate_config(cfg: AppConfig, check_port_bind: bool = True) -> None:
    errors: list[str] = []
    if not cfg.satellite.name.strip():
        errors.append("satellite.name is empty")
    if not cfg.satellite.device_name.strip():
        errors.append("satellite.device_name is empty")
    if cfg.home_assistant.port < 1 or cfg.home_assistant.port > 65535:
        errors.append(
            f"home_assistant.port {cfg.home_assistant.port} is not a valid TCP port"
        )
    if cfg.audio.sample_rate != 16000:
        errors.append("audio.sample_rate must be 16000")
    if cfg.audio.capture_rate not in (16000, 44100, 48000):
        errors.append("audio.capture_rate must be one of 16000, 44100, 48000")
    if not (-12.0 <= cfg.audio.mic_gain_db <= 60.0):
        errors.append("audio.mic_gain_db must be between -12 and 60")
    if not (0 <= cfg.audio.aec_gate_ms <= 2000):
        errors.append("audio.aec_gate_ms must be between 0 and 2000")
    if cfg.audio.channels != 1:
        errors.append("audio.channels must be 1")
    if cfg.audio.noise_suppression not in (0, 1, 2, 3, 4):
        errors.append("audio.noise_suppression must be 0-4")
    if not (0 <= cfg.audio.auto_gain <= 31):
        errors.append("audio.auto_gain must be 0-31")
    if not cfg.audio.input_device:
        errors.append("audio.input_device is empty; run sayso-satellite devices")
    if not cfg.audio.output_device:
        errors.append("audio.output_device is empty; run sayso-satellite devices")
    if cfg.wake_word.provider not in ("livekit", "koda_stream"):
        errors.append("wake_word.provider must be 'livekit' or 'koda_stream'")
    if (
        cfg.wake_word.provider == "koda_stream"
        and cfg.wake_word.koda_check_align
        and (
            cfg.wake_word.anchor_model is None
            or not cfg.wake_word.anchor_model.is_file()
        )
    ):
        errors.append(
            "wake_word.anchor_model (LiveKit model for Koda-check alignment) is required and must exist"
        )
    if not cfg.wake_word.phrase.strip():
        errors.append("wake_word.phrase is empty")
    if not (0.0 < cfg.wake_word.threshold < 1.0):
        errors.append("wake_word.threshold must be between 0 and 1 exclusive")
    if cfg.wake_word.refractory_seconds < 0:
        errors.append("wake_word.refractory_seconds must be >= 0")
    if cfg.wake_word.preroll_ms < 0:
        errors.append("wake_word.preroll_ms must be >= 0")
    if cfg.wake_word.wake_skip_ms < 0:
        errors.append("wake_word.wake_skip_ms must be >= 0")
    if not isinstance(cfg.wake_word.arbitration, bool):
        errors.append("wake_word.arbitration must be a boolean")
    if type(cfg.wake_word.arbitration_window_ms) is not int or not (
        100 <= cfg.wake_word.arbitration_window_ms <= 500
    ):
        errors.append("wake_word.arbitration_window_ms must be an integer from 100 through 500")
    if (
        isinstance(cfg.wake_word.arbitration_offset_db, bool)
        or not isinstance(cfg.wake_word.arbitration_offset_db, (int, float))
        or not math.isfinite(cfg.wake_word.arbitration_offset_db)
        or not -30 <= cfg.wake_word.arbitration_offset_db <= 30
    ):
        errors.append("wake_word.arbitration_offset_db must be from -30 to 30")
    if not (0.0 < cfg.wake_word.mine_threshold < 1.0):
        errors.append("wake_word.mine_threshold must be between 0 and 1 exclusive")
    if cfg.wake_word.mine_detection_pre_context_ms is not None and cfg.wake_word.mine_detection_pre_context_ms < 0:
        errors.append("wake_word.mine_detection_pre_context_ms must be >= 0")
    if cfg.wake_word.mine_detection_post_context_ms is not None and cfg.wake_word.mine_detection_post_context_ms < 0:
        errors.append("wake_word.mine_detection_post_context_ms must be >= 0")
    if cfg.wake_word.verifier_threshold is not None and not (
        0.0 < cfg.wake_word.verifier_threshold < 1.0
    ):
        errors.append("wake_word.verifier_threshold must be between 0 and 1 exclusive")
    if cfg.wake_word.dma_kws_model is not None:
        if cfg.wake_word.verifier is not None:
            errors.append(
                "wake_word.dma_kws_model and wake_word.verifier are mutually exclusive"
            )
        if not cfg.wake_word.dma_kws_model.is_file():
            errors.append(
                f"wake_word.dma_kws_model file missing: {cfg.wake_word.dma_kws_model}"
            )
        else:
            from .wake.dma_kws_verifier import _verified_model

            try:
                _verified_model(cfg.wake_word.dma_kws_model)
            except ValueError as exc:
                errors.append(f"wake_word.dma_kws_model: {exc}")
        if not (0.0 < cfg.wake_word.dma_kws_threshold < 1.0):
            errors.append(
                "wake_word.dma_kws_threshold must be between 0 and 1 exclusive"
            )
        if not cfg.wake_word.dma_kws_phonemes:
            errors.append("wake_word.dma_kws_phonemes is required with dma_kws_model")
        from .wake.dma_kws_verifier import phoneme_ids

        for phonemes in cfg.wake_word.dma_kws_phonemes:
            try:
                phoneme_ids(phonemes)
            except ValueError as exc:
                errors.append(f"wake_word.dma_kws_phonemes: {exc}")
    if (
        cfg.wake_word.mine_dir is not None
        and cfg.wake_word.mine_threshold >= cfg.wake_word.threshold
    ):
        errors.append(
            "wake_word.mine_threshold must be below wake_word.threshold; mining at or above "
            "the detect threshold captures only windows that already fired, not the "
            "near-misses that make useful hard negatives"
        )
    if not cfg.wake_word.model.is_file():
        errors.append(f"wake_word.model file missing: {cfg.wake_word.model}")
    for label, path in (
        ("sounds.wake", cfg.sounds.wake),
        ("sounds.failure", cfg.sounds.failure),
        ("sounds.unavailable", cfg.sounds.unavailable),
    ):
        if not path.is_file():
            errors.append(f"{label} file missing: {path}")
    if check_port_bind:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("0.0.0.0", cfg.home_assistant.port))
        except OSError as exc:
            errors.append(
                f"Port {cfg.home_assistant.port} is unavailable ({exc}). "
                "Stop the other process or change home_assistant.port."
            )
        finally:
            sock.close()
    if errors:
        raise ValueError("Invalid configuration:\n- " + "\n- ".join(errors))
