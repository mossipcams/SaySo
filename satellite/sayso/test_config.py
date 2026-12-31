from pathlib import Path

import pytest
import yaml

from .config import (
    AppConfig,
    AudioCfg,
    HomeAssistantCfg,
    SatelliteCfg,
    SoundsCfg,
    WakeWordCfg,
    load_config,
    validate_config,
)


def test_load_config_reads_device_name_separate_from_friendly_name(tmp_path: Path) -> None:
    sound = Path(__file__).parents[1] / "sounds" / "wake.wav"
    model = tmp_path / "wake.onnx"
    model.write_bytes(b"onnx")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "satellite": {
                    "name": "Living Room",
                    "device_name": "sayso-living-room",
                    "area": "Living Room",
                },
                "home_assistant": {"port": 6053},
                "audio": {
                    "input_device": "mic",
                    "output_device": "pulse/speaker",
                    "sample_rate": 16000,
                    "channels": 1,
                    "noise_suppression": 0,
                    "auto_gain": 0,
                },
                "wake_word": {
                    "provider": "livekit",
                    "phrase": "SaySo",
                    "model": str(model),
                    "threshold": 0.5,
                    "refractory_seconds": 2.0,
                    "preroll_ms": 500,
                    "post_tts_cooldown_ms": 500,
                },
                "sounds": {
                    "wake": str(sound),
                    "failure": str(sound),
                    "unavailable": str(sound),
                },
            }
        ),
        encoding="utf-8",
    )

    cfg = load_config(config_path)

    assert cfg.satellite.name == "Living Room"
    assert cfg.satellite.device_name == "sayso-living-room"


def test_load_config_reads_native_capture_profile(tmp_path: Path) -> None:
    sound = Path(__file__).parents[1] / "sounds" / "wake.wav"
    model = tmp_path / "wake.onnx"
    model.write_bytes(b"onnx")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "satellite": {
                    "name": "Living Room",
                    "device_name": "sayso-living-room",
                    "area": "Living Room",
                },
                "home_assistant": {"port": 6053},
                "audio": {
                    "input_device": "mic",
                    "output_device": "pulse/speaker",
                    "sample_rate": 16000,
                    "channels": 1,
                    "noise_suppression": 0,
                    "auto_gain": 0,
                    "capture_rate": 44100,
                    "mic_gain_db": 6.0,
                    "aec_gate_ms": 150,
                    "stt_capture_dir": str(tmp_path / "stt"),
                    "stt_capture_enabled": True,
                },
                "wake_word": {
                    "provider": "livekit",
                    "phrase": "SaySo",
                    "model": str(model),
                    "threshold": 0.5,
                    "refractory_seconds": 2.0,
                    "preroll_ms": 500,
                    "post_tts_cooldown_ms": 500,
                },
                "sounds": {
                    "wake": str(sound),
                    "failure": str(sound),
                    "unavailable": str(sound),
                },
            }
        ),
        encoding="utf-8",
    )

    cfg = load_config(config_path)

    assert cfg.audio.capture_rate == 44100
    assert cfg.audio.mic_gain_db == 6.0
    assert cfg.audio.aec_gate_ms == 150
    assert cfg.audio.stt_capture_dir == tmp_path / "stt"
    assert cfg.audio.stt_capture_enabled is True
    assert cfg.audio.noise_suppression == 0


def test_audio_defaults_preserve_legacy_configs(tmp_path: Path) -> None:
    sound = Path(__file__).parents[1] / "sounds" / "wake.wav"
    model = tmp_path / "wake.onnx"
    model.write_bytes(b"onnx")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "satellite": {
                    "name": "Living Room",
                    "device_name": "sayso-living-room",
                    "area": "Living Room",
                },
                "home_assistant": {"port": 6053},
                "audio": {
                    "input_device": "mic",
                    "output_device": "pulse/speaker",
                    "sample_rate": 16000,
                    "channels": 1,
                    "noise_suppression": 0,
                    "auto_gain": 0,
                },
                "wake_word": {
                    "provider": "livekit",
                    "phrase": "SaySo",
                    "model": str(model),
                    "threshold": 0.5,
                    "refractory_seconds": 2.0,
                    "preroll_ms": 500,
                    "post_tts_cooldown_ms": 500,
                },
                "sounds": {
                    "wake": str(sound),
                    "failure": str(sound),
                    "unavailable": str(sound),
                },
            }
        ),
        encoding="utf-8",
    )

    cfg = load_config(config_path)

    assert cfg.audio.capture_rate == 44100
    assert cfg.audio.mic_gain_db == 0.0
    assert cfg.audio.aec_gate_ms == 0


def test_validate_config_rejects_bad_capture_rate(tmp_path: Path) -> None:
    sound = Path(__file__).parents[1] / "sounds" / "wake.wav"
    cfg = AppConfig(
        satellite=SatelliteCfg(
            name="Living Room", device_name="sayso-living-room", area="Living Room"
        ),
        home_assistant=HomeAssistantCfg(port=6053),
        audio=AudioCfg(
            input_device="mic",
            output_device="pulse/speaker",
            sample_rate=16000,
            channels=1,
            noise_suppression=0,
            auto_gain=0,
            capture_rate=96000,
        ),
        wake_word=WakeWordCfg(
            provider="livekit",
            phrase="SaySo",
            model=tmp_path / "wake.onnx",
            threshold=0.5,
            refractory_seconds=2.0,
            preroll_ms=500,
            post_tts_cooldown_ms=500,
        ),
        sounds=SoundsCfg(wake=sound, failure=sound, unavailable=sound),
        secrets={},
    )

    with pytest.raises(ValueError, match="audio.capture_rate"):
        validate_config(cfg, check_port_bind=False)


def test_validate_config_rejects_empty_device_name(tmp_path: Path) -> None:
    sound = Path(__file__).parents[1] / "sounds" / "wake.wav"
    cfg = AppConfig(
        satellite=SatelliteCfg(name="Living Room", device_name="  ", area="Living Room"),
        home_assistant=HomeAssistantCfg(port=6053),
        audio=AudioCfg(
            input_device="mic",
            output_device="pulse/speaker",
            sample_rate=16000,
            channels=1,
            noise_suppression=0,
            auto_gain=0,
        ),
        wake_word=WakeWordCfg(
            provider="livekit",
            phrase="SaySo",
            model=tmp_path / "wake.onnx",
            threshold=0.5,
            refractory_seconds=2.0,
            preroll_ms=500,
            post_tts_cooldown_ms=500,
        ),
        sounds=SoundsCfg(wake=sound, failure=sound, unavailable=sound),
        secrets={},
    )

    with pytest.raises(ValueError, match="satellite.device_name is empty"):
        validate_config(cfg, check_port_bind=False)


def test_validate_config_rejects_missing_wake_model(tmp_path: Path) -> None:
    sound = Path(__file__).parents[1] / "sounds" / "wake.wav"
    cfg = AppConfig(
        satellite=SatelliteCfg(
            name="Living Room",
            device_name="sayso-living-room",
            area="Living Room",
        ),
        home_assistant=HomeAssistantCfg(port=6053),
        audio=AudioCfg(
            input_device="mic",
            output_device="pulse/speaker",
            sample_rate=16000,
            channels=1,
            noise_suppression=0,
            auto_gain=0,
        ),
        wake_word=WakeWordCfg(
            provider="livekit",
            phrase="SaySo",
            model=tmp_path / "missing.onnx",
            threshold=0.5,
            refractory_seconds=2.0,
            preroll_ms=500,
            post_tts_cooldown_ms=500,
        ),
        sounds=SoundsCfg(wake=sound, failure=sound, unavailable=sound),
        secrets={},
    )

    with pytest.raises(ValueError, match="wake_word.model file missing"):
        validate_config(cfg, check_port_bind=False)


def test_load_config_reads_optional_verifier(tmp_path: Path) -> None:
    sound = Path(__file__).parents[1] / "sounds" / "wake.wav"
    model = tmp_path / "wake.onnx"
    model.write_bytes(b"onnx")
    verifier = tmp_path / "verifier.npz"
    verifier.write_bytes(b"npz")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "satellite": {
                    "name": "Living Room",
                    "device_name": "sayso-living-room",
                    "area": "Living Room",
                },
                "home_assistant": {"port": 6053},
                "audio": {
                    "input_device": "mic",
                    "output_device": "pulse/speaker",
                    "sample_rate": 16000,
                    "channels": 1,
                    "noise_suppression": 0,
                    "auto_gain": 0,
                },
                "wake_word": {
                    "provider": "livekit",
                    "phrase": "SaySo",
                    "model": str(model),
                    "threshold": 0.5,
                    "refractory_seconds": 2.0,
                    "preroll_ms": 500,
                    "post_tts_cooldown_ms": 500,
                    "verifier": str(verifier),
                    "verifier_threshold": 0.44,
                },
                "sounds": {
                    "wake": str(sound),
                    "failure": str(sound),
                    "unavailable": str(sound),
                },
            }
        ),
        encoding="utf-8",
    )

    cfg = load_config(config_path)

    assert cfg.wake_word.verifier == verifier
    assert cfg.wake_word.verifier_threshold == 0.44


def test_wake_detection_context_defaults_follow_mine_context() -> None:
    cfg = WakeWordCfg(
        provider="livekit",
        phrase="SaySo",
        model=Path("wake.onnx"),
        threshold=0.5,
        refractory_seconds=2.0,
        preroll_ms=750,
        post_tts_cooldown_ms=500,
        mine_pre_context_ms=750,
        mine_post_context_ms=650,
    )

    assert cfg.mine_detection_pre_context_ms == 750
    assert cfg.mine_detection_post_context_ms == 650


def test_load_config_reads_mine_detection_context(tmp_path: Path) -> None:
    sound = Path(__file__).parents[1] / "sounds" / "wake.wav"
    model = tmp_path / "wake.onnx"
    model.write_bytes(b"onnx")

    def dump(wake_word_extra: dict, name: str) -> AppConfig:
        config_path = tmp_path / f"{name}.yaml"
        base_wake_word = {
            "provider": "livekit",
            "phrase": "SaySo",
            "model": str(model),
            "threshold": 0.5,
            "refractory_seconds": 2.0,
            "preroll_ms": 750,
            "post_tts_cooldown_ms": 500,
        }
        base_wake_word.update(wake_word_extra)
        config_path.write_text(
            yaml.safe_dump(
                {
                    "satellite": {
                        "name": "Living Room",
                        "device_name": "sayso-living-room",
                        "area": "Living Room",
                    },
                    "home_assistant": {"port": 6053},
                    "audio": {
                        "input_device": "mic",
                        "output_device": "pulse/speaker",
                        "sample_rate": 16000,
                        "channels": 1,
                        "noise_suppression": 0,
                        "auto_gain": 0,
                    },
                    "wake_word": base_wake_word,
                    "sounds": {
                        "wake": str(sound),
                        "failure": str(sound),
                        "unavailable": str(sound),
                    },
                }
            ),
            encoding="utf-8",
        )
        return load_config(config_path)

    explicit = dump(
        {"mine_detection_pre_context_ms": 10000, "mine_detection_post_context_ms": 2000},
        "explicit",
    )
    assert explicit.wake_word.mine_detection_pre_context_ms == 10000
    assert explicit.wake_word.mine_detection_post_context_ms == 2000

    fallback = dump({"mine_pre_context_ms": 750, "mine_post_context_ms": 650}, "fallback")
    assert fallback.wake_word.mine_detection_pre_context_ms == 750
    assert fallback.wake_word.mine_detection_post_context_ms == 650


def test_validate_config_rejects_negative_mine_detection_context(tmp_path: Path) -> None:
    sound = Path(__file__).parents[1] / "sounds" / "wake.wav"
    cfg = AppConfig(
        satellite=SatelliteCfg(
            name="Living Room", device_name="sayso-living-room", area="Living Room"
        ),
        home_assistant=HomeAssistantCfg(port=6053),
        audio=AudioCfg(
            input_device="mic",
            output_device="pulse/speaker",
            sample_rate=16000,
            channels=1,
            noise_suppression=0,
            auto_gain=0,
        ),
        wake_word=WakeWordCfg(
            provider="livekit",
            phrase="SaySo",
            model=tmp_path / "wake.onnx",
            threshold=0.5,
            refractory_seconds=2.0,
            preroll_ms=500,
            post_tts_cooldown_ms=500,
            mine_detection_pre_context_ms=-1,
        ),
        sounds=SoundsCfg(wake=sound, failure=sound, unavailable=sound),
        secrets={},
    )

    with pytest.raises(ValueError, match="mine_detection"):
        validate_config(cfg, check_port_bind=False)


def test_wake_arbitration_defaults_are_off(tmp_path: Path) -> None:
    sound = Path(__file__).parents[1] / "sounds" / "wake.wav"
    model = tmp_path / "wake.onnx"
    model.write_bytes(b"onnx")
    cfg = AppConfig(
        satellite=SatelliteCfg(
            name="Living Room",
            device_name="sayso-living-room",
            area="Living Room",
        ),
        home_assistant=HomeAssistantCfg(port=6053),
        audio=AudioCfg(
            input_device="mic",
            output_device="pulse/speaker",
            sample_rate=16000,
            channels=1,
            noise_suppression=0,
            auto_gain=0,
        ),
        wake_word=WakeWordCfg(
            provider="livekit",
            phrase="SaySo",
            model=model,
            threshold=0.5,
            refractory_seconds=2.0,
            preroll_ms=500,
            post_tts_cooldown_ms=500,
        ),
        sounds=SoundsCfg(wake=sound, failure=sound, unavailable=sound),
        secrets={},
    )

    assert cfg.wake_word.arbitration is False
    assert cfg.wake_word.arbitration_window_ms == 400
    assert cfg.wake_word.arbitration_offset_db == 0.0
    validate_config(cfg, check_port_bind=False)


def test_validate_config_rejects_arbitration_window_out_of_range(tmp_path: Path) -> None:
    sound = Path(__file__).parents[1] / "sounds" / "wake.wav"
    model = tmp_path / "wake.onnx"
    model.write_bytes(b"onnx")

    def cfg_with(window_ms: int) -> AppConfig:
        return AppConfig(
            satellite=SatelliteCfg(
                name="Living Room",
                device_name="sayso-living-room",
                area="Living Room",
            ),
            home_assistant=HomeAssistantCfg(port=6053),
            audio=AudioCfg(
                input_device="mic",
                output_device="pulse/speaker",
                sample_rate=16000,
                channels=1,
                noise_suppression=0,
                auto_gain=0,
            ),
            wake_word=WakeWordCfg(
                provider="livekit",
                phrase="SaySo",
                model=model,
                threshold=0.5,
                refractory_seconds=2.0,
                preroll_ms=500,
                post_tts_cooldown_ms=500,
                arbitration=True,
                arbitration_window_ms=window_ms,
            ),
            sounds=SoundsCfg(wake=sound, failure=sound, unavailable=sound),
            secrets={},
        )

    with pytest.raises(ValueError, match="arbitration_window_ms"):
        validate_config(cfg_with(50), check_port_bind=False)
    with pytest.raises(ValueError, match="arbitration_window_ms"):
        validate_config(cfg_with(600), check_port_bind=False)
    validate_config(cfg_with(100), check_port_bind=False)
    validate_config(cfg_with(500), check_port_bind=False)


def test_validate_config_rejects_non_finite_arbitration_offset(tmp_path: Path) -> None:
    sound = Path(__file__).parents[1] / "sounds" / "wake.wav"
    model = tmp_path / "wake.onnx"
    model.write_bytes(b"onnx")
    cfg = AppConfig(
        satellite=SatelliteCfg(
            name="Living Room",
            device_name="sayso-living-room",
            area="Living Room",
        ),
        home_assistant=HomeAssistantCfg(port=6053),
        audio=AudioCfg(
            input_device="mic",
            output_device="pulse/speaker",
            sample_rate=16000,
            channels=1,
            noise_suppression=0,
            auto_gain=0,
        ),
        wake_word=WakeWordCfg(
            provider="livekit",
            phrase="SaySo",
            model=model,
            threshold=0.5,
            refractory_seconds=2.0,
            preroll_ms=500,
            post_tts_cooldown_ms=500,
            arbitration_offset_db=float("nan"),
        ),
        sounds=SoundsCfg(wake=sound, failure=sound, unavailable=sound),
        secrets={},
    )

    with pytest.raises(ValueError, match="arbitration_offset_db"):
        validate_config(cfg, check_port_bind=False)


def test_validate_config_rejects_unknown_wake_provider(tmp_path: Path) -> None:
    sound = Path(__file__).parents[1] / "sounds" / "wake.wav"
    model = tmp_path / "wake.onnx"
    model.write_bytes(b"onnx")
    cfg = AppConfig(
        satellite=SatelliteCfg(
            name="Living Room",
            device_name="sayso-living-room",
            area="Living Room",
        ),
        home_assistant=HomeAssistantCfg(port=6053),
        audio=AudioCfg(
            input_device="mic",
            output_device="pulse/speaker",
            sample_rate=16000,
            channels=1,
            noise_suppression=0,
            auto_gain=0,
        ),
        wake_word=WakeWordCfg(
            provider="openwakeword",
            phrase="SaySo",
            model=model,
            threshold=0.5,
            refractory_seconds=2.0,
            preroll_ms=500,
            post_tts_cooldown_ms=500,
        ),
        sounds=SoundsCfg(wake=sound, failure=sound, unavailable=sound),
        secrets={},
    )

    with pytest.raises(ValueError, match="wake_word.provider must be"):
        validate_config(cfg, check_port_bind=False)
