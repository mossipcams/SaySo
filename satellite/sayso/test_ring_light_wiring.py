from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

from satellite.sayso.test_events import (
    _FakeMpvMediaPlayer,
    _failure_satellite,
    _install_failure_handlers,
    _sounds,
    _stub_thinking_led,
)
from satellite.sayso.test_launcher import _satellite_cfg, _stub_lva


def _deferred_wakeup(monkeypatch, tmp_path, wake_hook):
    _start, stop = _stub_thinking_led(monkeypatch)
    protocol, timers = _install_failure_handlers(monkeypatch, _sounds(tmp_path), wake_hook)
    tts_player = _FakeMpvMediaPlayer()
    tts_player.play("in-flight.wav", done_callback=Mock())
    satellite = _failure_satellite(tts_player)
    protocol.wakeup(satellite, SimpleNamespace(wake_word="SaySo"))
    return satellite, stop, timers


def test_abandon_stops_thinking(monkeypatch, tmp_path):
    satellite, stop, timers = _deferred_wakeup(monkeypatch, tmp_path, MagicMock())
    assert len(timers) == 1
    timers[0].fire()
    stop.assert_called_once_with()
    assert satellite._pipeline_active is False


def test_open_microphone_muted_stops_thinking(monkeypatch, tmp_path):
    satellite, stop, _timers = _deferred_wakeup(monkeypatch, tmp_path, MagicMock())
    satellite.state.muted = True
    satellite.state.tts_player._done_callback()
    stop.assert_called_once_with()


def test_open_microphone_inactive_stops_thinking(monkeypatch, tmp_path):
    satellite, stop, _timers = _deferred_wakeup(monkeypatch, tmp_path, MagicMock())
    satellite._pipeline_active = False
    satellite.state.tts_player._done_callback()
    stop.assert_called_once_with()


def test_launcher_main_stops_thinking_before_run(monkeypatch):
    upstream = _stub_lva(monkeypatch)
    import satellite.sayso.launcher as launcher

    order = []
    stop = Mock(side_effect=lambda: order.append("stop"))
    upstream.run.side_effect = lambda: order.append("run")
    cfg = SimpleNamespace(
        satellite=_satellite_cfg(),
        home_assistant=SimpleNamespace(port=6053),
        audio=SimpleNamespace(
            input_device="mic",
            output_device="pulse/speaker",
            channels=1,
            noise_suppression=0,
            auto_gain=0,
        ),
        wake_word=SimpleNamespace(
            provider="livekit",
            model="wake.onnx",
            phrase="SaySo",
            threshold=0.5,
            refractory_seconds=2.0,
            post_tts_cooldown_ms=500,
            preroll_ms=500,
            wake_skip_ms=500,
        ),
        sounds=SimpleNamespace(wake="ack.wav", failure="failure.wav", unavailable="unavailable.wav"),
    )
    monkeypatch.setattr(launcher, "load_config", lambda: cfg)
    monkeypatch.setattr(launcher, "wake_led", SimpleNamespace(stop_thinking=stop))
    monkeypatch.setattr(
        launcher,
        "LiveKitWakeWordProvider",
        lambda **_kwargs: SimpleNamespace(available=True, predict_window=Mock(return_value=None)),
    )
    monkeypatch.setattr(launcher, "install_wake_audio_path", Mock())
    monkeypatch.setattr(launcher, "install_native_rate_capture", Mock())
    monkeypatch.setattr(launcher, "install_voice_handlers", Mock())
    monkeypatch.setattr(launcher, "_configure_mpv", Mock())

    launcher.main()

    stop.assert_called_once_with()
    assert order == ["stop", "run"]
