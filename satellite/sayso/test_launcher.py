import importlib
import inspect
import os
import re
import sys
import textwrap
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

_PATCH_PATH = Path(__file__).resolve().parents[1] / "patches" / "0001-sayso-stable-device-name.patch"
_PATCH_0002_PATH = Path(__file__).resolve().parents[1] / "patches" / "0002-lva-external-wake-provider.patch"
_PATCH_0002_WAKE_HUNK = "@@ -1009,24 +1019,25 @@"


def _satellite_cfg(
    *,
    name: str = "Living Room",
    device_name: str = "sayso-living-room",
) -> SimpleNamespace:
    return SimpleNamespace(name=name, device_name=device_name)


@pytest.fixture(autouse=True)
def _upstream_microphone(monkeypatch: pytest.MonkeyPatch) -> None:
    class ReconnectingRecorder:
        def __init__(self, mic, n_channels, block_size, activity) -> None:
            self._mic = mic
            self._block_size = block_size

        def _refresh_mic(self) -> None:
            return None

    package = ModuleType("linux_voice_assistant")
    package.__path__ = []
    microphone = ModuleType("linux_voice_assistant.microphone")
    microphone.ReconnectingRecorder = ReconnectingRecorder
    monkeypatch.setitem(sys.modules, "linux_voice_assistant", package)
    monkeypatch.setitem(sys.modules, "linux_voice_assistant.microphone", microphone)


def test_stable_device_name_patch_uses_cli_option_not_env() -> None:
    content = _PATCH_PATH.read_text(encoding="utf-8")
    assert "SAYSO_STABLE_NAME" not in content
    assert "--device-name" in content
    assert "args.device_name" in content


def test_patch_0002_disables_builtin_wake_only_not_stop_word() -> None:
    content = _PATCH_0002_PATH.read_text(encoding="utf-8")
    assert 'dest="disable_builtin_wake_word"' in content
    assert "if state.disable_builtin_wake_word:\n                    continue" not in content
    assert "if not state.disable_builtin_wake_word:" in content
    assert (
        "+                    if satellite is not None and not state.disable_builtin_wake_word:\n"
        "                         satellite.pipeline.handle_audio(audio_chunk, audio_chunk_2)"
    ) in content
    assert (
        "+                    if not state.disable_builtin_wake_word:\n"
        "+                        wake_word_running = gate_wake_words("
    ) in content
    assert (
        "\n                     stopped, stop_word_running = process_stop_word(state, micro_inputs, stop_word_running)\n"
    ) in content
    assert "state.satellite.stop()" not in content


def _patch_0002_process_audio_wake_hunk_post_lines() -> list[str]:

    text = _PATCH_0002_PATH.read_text(encoding="utf-8")
    start = text.index(_PATCH_0002_WAKE_HUNK) + len(_PATCH_0002_WAKE_HUNK)
    raw: list[str] = []
    for line in text[start:].splitlines():
        if line.startswith("@@") or line.startswith("--- "):
            break
        if not line:
            raw.append("")
            continue
        if line[0] in " +-":
            raw.append(line)

    post: list[str] = []
    for line in raw:
        if line.startswith("-"):
            continue
        if line.startswith((" ", "+")):
            post.append(line[1:])
    return post


def _process_audio_hunk_body_before_stop_tail(hunk_post_lines: list[str]) -> str:
    lines: list[str] = []
    in_try_body = False
    for line in hunk_post_lines:
        if "stopped, stop_word_running = process_stop_word(" in line:
            break
        stripped = line.strip()
        if not in_try_body:
            if stripped == "try:":
                in_try_body = True
            continue
        lines.append(line)
    return textwrap.dedent("\n".join(lines)).strip("\n")


_LVA_STOP_WORD_TAIL = textwrap.dedent(
    """
    stopped, stop_word_running = process_stop_word(state, micro_inputs, stop_word_running)

    if stopped and state.stop_word_requests.active and not state.muted:
        _LOGGER.debug("Stop word detected")
        state.stop_word_requests.handle_detection()
    """
).strip("\n")


class _MicroWakeWord:
    pass


class _OpenWakeWord:
    pass


def _run_patched_wake_stop_control_flow(
    *,
    disable_builtin_wake_word: bool,
    wake_activated: bool,
    stop_detected: bool,
    muted: bool = False,
    satellite: Any | None = None,
    audio_chunk: bytes | None = None,
) -> tuple[Mock, Mock, Mock]:

    hunk_body = _process_audio_hunk_body_before_stop_tail(
        _patch_0002_process_audio_wake_hunk_post_lines()
    )
    loop_source = (
        "for _sayso_loop_once in (None,):\n"
        + textwrap.indent(hunk_body, "    ")
        + "\n"
        + textwrap.indent(_LVA_STOP_WORD_TAIL, "    ")
    )

    if satellite is None:
        satellite = Mock()
    pipeline = getattr(satellite, "pipeline", None) or Mock()
    wake_word = Mock()
    stop_word_requests = Mock(active=True)
    state = SimpleNamespace(
        disable_builtin_wake_word=disable_builtin_wake_word,
        muted=muted,
        stop_word_requests=stop_word_requests,
    )
    process_wake_words = Mock(
        return_value=([(wake_word, Mock())] if wake_activated else [], None)
    )
    chunk = audio_chunk if audio_chunk is not None else b"chunk"

    namespace = {
        "state": state,
        "satellite": satellite,
        "audio_chunk": chunk,
        "audio_chunk_unprocessed": chunk,
        "micro_features": Mock(process_streaming=Mock(return_value=[object()])),
        "micro_inputs": [],
        "oww_features": None,
        "oww_inputs": [],
        "has_oww": False,
        "wake_words": [wake_word],
        "wake_word_running": False,
        "last_active": None,
        "stop_word_running": False,
        "gate_wake_words": Mock(return_value=True),
        "process_wake_words": process_wake_words,
        "process_stop_word": Mock(return_value=(stop_detected, False)),
        "time": time,
        "MicroWakeWord": _MicroWakeWord,
        "OpenWakeWord": _OpenWakeWord,
        "_LOGGER": Mock(),
    }
    exec(compile(loop_source, "<patch-0002-process_audio-hunk>", "exec"), namespace)

    return (
        pipeline.wakeup,
        stop_word_requests.handle_detection,
        pipeline.handle_audio,
    )


def test_installed_lva_process_audio_guards_handle_audio_when_builtin_wake_disabled() -> None:

    guard = re.compile(
        r"if satellite is not None and not state\.disable_builtin_wake_word:\s*\n\s+satellite\.pipeline\.handle_audio\("
    )
    guard_msg = (
        "linux_voice_assistant.process_audio must guard handle_audio "
        "when builtin wake is disabled"
    )

    lva_src = os.environ.get("SAYSO_LVA_SRC")
    if lva_src:
        main_path = Path(lva_src) / "linux_voice_assistant" / "__main__.py"
        if not main_path.is_file():
            pytest.fail(f"SAYSO_LVA_SRC missing linux_voice_assistant/__main__.py: {main_path}")
        source = main_path.read_text(encoding="utf-8")
        assert guard.search(source), guard_msg
        return

    try:
        lva_main = importlib.import_module("linux_voice_assistant.__main__")
    except ImportError:
        pytest.skip("linux_voice_assistant is not installed")

    source = inspect.getsource(lva_main.process_audio)
    assert guard.search(source), guard_msg


def test_patch_0002_stop_word_still_stops_when_builtin_wake_disabled() -> None:
    wakeup, stop, handle_audio = _run_patched_wake_stop_control_flow(
        disable_builtin_wake_word=True,
        wake_activated=True,
        stop_detected=True,
    )

    wakeup.assert_not_called()
    stop.assert_called_once_with()
    handle_audio.assert_not_called()


def test_patch_0002_handle_audio_still_runs_when_builtin_wake_enabled() -> None:
    _, stop, handle_audio = _run_patched_wake_stop_control_flow(
        disable_builtin_wake_word=False,
        wake_activated=False,
        stop_detected=False,
    )

    stop.assert_not_called()
    handle_audio.assert_called_once_with(b"chunk", b"chunk")


def test_launcher_passes_device_name_separate_from_friendly_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    package = ModuleType("linux_voice_assistant")
    package.__path__ = []
    upstream = ModuleType("linux_voice_assistant.__main__")
    upstream.run = Mock()
    upstream.process_audio = Mock()
    satellite_module = ModuleType("linux_voice_assistant.satellite")
    satellite_module.VoiceSatelliteProtocol = object
    monkeypatch.setitem(sys.modules, "linux_voice_assistant", package)
    monkeypatch.setitem(sys.modules, "linux_voice_assistant.__main__", upstream)
    monkeypatch.setitem(sys.modules, "linux_voice_assistant.satellite", satellite_module)
    monkeypatch.delenv("SAYSO_STABLE_NAME", raising=False)

    launcher = importlib.import_module("satellite.sayso.launcher")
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
    monkeypatch.setattr(
        launcher,
        "LiveKitWakeWordProvider",
        lambda **_kwargs: SimpleNamespace(available=True, predict_window=Mock(return_value=None)),
    )
    monkeypatch.setattr(launcher, "install_wake_audio_path", Mock())
    monkeypatch.setattr(launcher, "install_voice_handlers", Mock())
    monkeypatch.setattr(launcher, "_configure_mpv", Mock())

    launcher.main()

    device_index = sys.argv.index("--device-name")
    name_index = sys.argv.index("--name")
    assert sys.argv[device_index + 1] == "sayso-living-room"
    assert sys.argv[name_index + 1] == "Living Room"
    assert "SAYSO_STABLE_NAME" not in os.environ
    upstream.run.assert_called_once_with()


def test_launcher_passes_verifier_to_livekit(monkeypatch: pytest.MonkeyPatch) -> None:
    package = ModuleType("linux_voice_assistant")
    package.__path__ = []
    upstream = ModuleType("linux_voice_assistant.__main__")
    upstream.run = Mock()
    upstream.process_audio = Mock()
    satellite_module = ModuleType("linux_voice_assistant.satellite")
    satellite_module.VoiceSatelliteProtocol = object
    monkeypatch.setitem(sys.modules, "linux_voice_assistant", package)
    monkeypatch.setitem(sys.modules, "linux_voice_assistant.__main__", upstream)
    monkeypatch.setitem(sys.modules, "linux_voice_assistant.satellite", satellite_module)

    launcher = importlib.import_module("satellite.sayso.launcher")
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
            verifier="verifier.npz",
            verifier_threshold=0.44,
        ),
        sounds=SimpleNamespace(wake="ack.wav", failure="failure.wav", unavailable="unavailable.wav"),
    )
    monkeypatch.setattr(launcher, "load_config", lambda: cfg)
    livekit_ctor = Mock(return_value=SimpleNamespace(available=True, predict_window=Mock()))
    monkeypatch.setattr(launcher, "LiveKitWakeWordProvider", livekit_ctor)
    monkeypatch.setattr(launcher, "install_wake_audio_path", Mock())
    monkeypatch.setattr(launcher, "install_voice_handlers", Mock())
    monkeypatch.setattr(launcher, "_configure_mpv", Mock())

    launcher.main()

    livekit_ctor.assert_called_once()
    kwargs = livekit_ctor.call_args.kwargs
    assert kwargs["verifier_path"] == "verifier.npz"
    assert kwargs["verifier_threshold"] == 0.44


def test_launcher_rejects_unavailable_wake_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    package = ModuleType("linux_voice_assistant")
    package.__path__ = []
    models = ModuleType("linux_voice_assistant.models")
    models.ServerState = object
    webrtc = ModuleType("linux_voice_assistant.webrtc")
    webrtc.WebRTCProcessor = object
    upstream = ModuleType("linux_voice_assistant.__main__")
    upstream.run = Mock()
    upstream.process_audio = Mock()
    monkeypatch.setitem(sys.modules, "linux_voice_assistant", package)
    monkeypatch.setitem(sys.modules, "linux_voice_assistant.models", models)
    monkeypatch.setitem(sys.modules, "linux_voice_assistant.webrtc", webrtc)
    monkeypatch.setitem(sys.modules, "linux_voice_assistant.__main__", upstream)

    launcher = importlib.import_module("satellite.sayso.launcher")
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
            model="invalid.onnx",
            phrase="SaySo",
            threshold=0.5,
            refractory_seconds=2.0,
            post_tts_cooldown_ms=500,
            preroll_ms=500,
            wake_skip_ms=500,
        ),
        sounds=SimpleNamespace(wake="wake.wav"),
    )
    monkeypatch.setattr(launcher, "load_config", lambda: cfg)
    monkeypatch.setattr(
        launcher,
        "LiveKitWakeWordProvider",
        lambda **_kwargs: SimpleNamespace(available=False),
    )

    with pytest.raises(SystemExit, match="Wake detection is not operational"):
        launcher.main()

    upstream.run.assert_not_called()


def test_launcher_keeps_wakeup_sound_out_of_stt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    package = ModuleType("linux_voice_assistant")
    package.__path__ = []
    upstream = ModuleType("linux_voice_assistant.__main__")
    upstream.process_audio = Mock()
    upstream.run = Mock()
    satellite_module = ModuleType("linux_voice_assistant.satellite")
    satellite_module.VoiceSatelliteProtocol = object
    monkeypatch.setitem(sys.modules, "linux_voice_assistant", package)
    monkeypatch.setitem(sys.modules, "linux_voice_assistant.__main__", upstream)
    monkeypatch.setitem(sys.modules, "linux_voice_assistant.satellite", satellite_module)

    launcher = importlib.import_module("satellite.sayso.launcher")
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
    monkeypatch.setattr(
        launcher,
        "LiveKitWakeWordProvider",
        lambda **_kwargs: SimpleNamespace(available=True, predict_window=Mock(return_value=None)),
    )
    install_wake = Mock()
    monkeypatch.setattr(launcher, "install_wake_audio_path", install_wake)
    install_handlers = Mock()
    monkeypatch.setattr(launcher, "install_voice_handlers", install_handlers)
    configure_mpv = Mock()
    monkeypatch.setattr(launcher, "_configure_mpv", configure_mpv)
    monkeypatch.setenv("PREFERENCES_FILE", "/tmp/sayso-preferences.json")

    launcher.main()

    assert "--disable-built-in-wake-word" in sys.argv
    assert sys.argv[sys.argv.index("--enable-sendspin-bridge") + 1] == "0"
    assert "--wakeup-sound" not in sys.argv
    assert "--listen-during-wake-sound" not in sys.argv
    preferences_index = sys.argv.index("--preferences-file")
    assert sys.argv[preferences_index + 1] == "/tmp/sayso-preferences.json"
    launcher.install_wake_audio_path.assert_called_once()
    install_handlers.assert_called_once()
    install_wake.assert_called_once()
    call_args = install_handlers.call_args.args
    assert call_args[0] is satellite_module.VoiceSatelliteProtocol
    assert call_args[1] is cfg.sounds
    assert isinstance(call_args[2], launcher.SaySoExternalWakeHook)
    configure_mpv.assert_called_once_with()
    upstream.run.assert_called_once_with()


def test_configure_mpv_uses_pulse_and_recovers_from_playback_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mpv_instance: dict[str, object] = {}

    class OriginalMPV:
        @staticmethod
        def _encode_options(options: dict[str, object]) -> dict[str, object]:
            return options

        def __init__(self, **kwargs: object) -> None:
            mpv_instance.update(kwargs)

        def __setitem__(self, key: str, value: object) -> None:
            mpv_instance[key] = value

    fake_mpv = SimpleNamespace(MPV=OriginalMPV)

    class FakeLibMpvPlayer:
        def __init__(self, device: str | None = None) -> None:
            self._mpv = fake_mpv.MPV(cache="yes")
            if device:
                self._mpv["audio-device"] = device
            self._done_callback = None

        def _on_end_file(self, event) -> None:
            if event.data.reason != 0:
                return
            callback = self._done_callback
            self._done_callback = None
            if callback:
                callback()

    package = ModuleType("linux_voice_assistant")
    package.__path__ = []
    player_package = ModuleType("linux_voice_assistant.player")
    player_package.__path__ = []
    libmpv = ModuleType("linux_voice_assistant.player.libmpv")
    libmpv.mpv = fake_mpv
    libmpv.LibMpvPlayer = FakeLibMpvPlayer
    monkeypatch.setitem(sys.modules, "linux_voice_assistant", package)
    monkeypatch.setitem(sys.modules, "linux_voice_assistant.player", player_package)
    monkeypatch.setitem(sys.modules, "linux_voice_assistant.player.libmpv", libmpv)

    from satellite.sayso.playback import END_FILE_ABORT, END_FILE_ERROR

    launcher = importlib.import_module("satellite.sayso.launcher")
    launcher._configure_mpv()

    player = FakeLibMpvPlayer(device="pulse/speaker")
    assert mpv_instance == {"cache": "yes", "ao": "pulse", "audio-device": "pulse/speaker"}

    pipeline = SimpleNamespace(active=True)
    completed = Mock(side_effect=lambda: setattr(pipeline, "active", False))
    player._done_callback = completed
    player._on_end_file(SimpleNamespace(data=SimpleNamespace(reason=END_FILE_ABORT)))
    assert pipeline.active
    player._on_end_file(SimpleNamespace(data=SimpleNamespace(reason=END_FILE_ERROR)))

    assert not pipeline.active
    completed.assert_called_once_with()


def _stub_lva(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    package = ModuleType("linux_voice_assistant")
    package.__path__ = []
    upstream = ModuleType("linux_voice_assistant.__main__")
    upstream.run = Mock()
    upstream.process_audio = Mock()
    satellite_module = ModuleType("linux_voice_assistant.satellite")
    satellite_module.VoiceSatelliteProtocol = object
    monkeypatch.setitem(sys.modules, "linux_voice_assistant", package)
    monkeypatch.setitem(sys.modules, "linux_voice_assistant.__main__", upstream)
    monkeypatch.setitem(sys.modules, "linux_voice_assistant.satellite", satellite_module)
    return upstream


def _miner_cfg(*, preroll_ms: int = 750, detection_pre_ms: int | None) -> SimpleNamespace:
    wake_word: dict[str, object] = {
        "provider": "livekit",
        "model": "wake.onnx",
        "phrase": "SaySo",
        "threshold": 0.5,
        "refractory_seconds": 2.0,
        "post_tts_cooldown_ms": 500,
        "preroll_ms": preroll_ms,
        "wake_skip_ms": 500,
        "mine_dir": "/tmp/sayso-mine",
    }
    if detection_pre_ms is not None:
        wake_word["mine_detection_pre_context_ms"] = detection_pre_ms
        wake_word["mine_detection_post_context_ms"] = 2000
    return SimpleNamespace(
        satellite=_satellite_cfg(),
        home_assistant=SimpleNamespace(port=6053),
        audio=SimpleNamespace(
            input_device="mic",
            output_device="pulse/speaker",
            sample_rate=16000,
            channels=1,
            noise_suppression=0,
            auto_gain=0,
            capture_rate=16000,
            mic_gain_db=0.0,
        ),
        wake_word=SimpleNamespace(**wake_word),
        sounds=SimpleNamespace(wake="ack.wav", failure="failure.wav", unavailable="unavailable.wav"),
    )


def _run_launcher_miner(
    monkeypatch: pytest.MonkeyPatch, cfg: SimpleNamespace
) -> tuple[Mock, list[int]]:
    _stub_lva(monkeypatch)
    launcher = importlib.import_module("satellite.sayso.launcher")
    miner_ctor = Mock()
    ring_caps: list[int] = []

    def fake_ring(capacity: int) -> Mock:
        ring_caps.append(int(capacity))
        return Mock()

    monkeypatch.setattr(launcher, "load_config", lambda: cfg)
    monkeypatch.setattr(launcher, "HardNegativeMiner", miner_ctor)
    monkeypatch.setattr(launcher, "WakeCaptureRing", fake_ring)
    monkeypatch.setattr(
        launcher,
        "LiveKitWakeWordProvider",
        lambda **_kwargs: SimpleNamespace(available=True, predict_window=Mock(return_value=None)),
    )
    monkeypatch.setattr(launcher, "install_wake_audio_path", Mock())
    monkeypatch.setattr(launcher, "install_voice_handlers", Mock())
    monkeypatch.setattr(launcher, "_configure_mpv", Mock())

    launcher.main()
    return miner_ctor, ring_caps


def test_launcher_miner_gets_livekit_hop(monkeypatch: pytest.MonkeyPatch) -> None:
    ctor, _ = _run_launcher_miner(monkeypatch, _miner_cfg(detection_pre_ms=10000))
    livekit_mod = importlib.import_module("satellite.sayso.wake.livekit")
    assert ctor.call_args.kwargs["hop_samples"] == livekit_mod.HOP_SAMPLES


def test_launcher_miner_follows_patched_livekit_hop(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("satellite.sayso.wake.livekit.HOP_SAMPLES", 1280)
    ctor, _ = _run_launcher_miner(monkeypatch, _miner_cfg(detection_pre_ms=10000))
    assert ctor.call_args.kwargs["hop_samples"] == 1280


def test_launcher_rings_cover_detection_pre_context(monkeypatch: pytest.MonkeyPatch) -> None:
    _, ring_caps = _run_launcher_miner(monkeypatch, _miner_cfg(preroll_ms=750, detection_pre_ms=10000))
    launcher = importlib.import_module("satellite.sayso.launcher")
    livekit_mod = importlib.import_module("satellite.sayso.wake.livekit")

    assert len(ring_caps) == 2
    for cap in ring_caps:
        assert cap >= 16 * 160 + livekit_mod.WINDOW_SAMPLES
        assert cap == launcher.wake_ring_capacity(10000)


def test_launcher_ring_uses_preroll_when_detection_unset_in_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, ring_caps = _run_launcher_miner(monkeypatch, _miner_cfg(preroll_ms=750, detection_pre_ms=500))
    launcher = importlib.import_module("satellite.sayso.launcher")

    assert ring_caps == [launcher.wake_ring_capacity(750)] * 2


def test_launcher_builds_dma_kws_verifier_factory(monkeypatch: pytest.MonkeyPatch) -> None:
    package = ModuleType("linux_voice_assistant")
    package.__path__ = []
    upstream = ModuleType("linux_voice_assistant.__main__")
    upstream.run = Mock()
    upstream.process_audio = Mock()
    satellite_module = ModuleType("linux_voice_assistant.satellite")
    satellite_module.VoiceSatelliteProtocol = object
    monkeypatch.setitem(sys.modules, "linux_voice_assistant", package)
    monkeypatch.setitem(sys.modules, "linux_voice_assistant.__main__", upstream)
    monkeypatch.setitem(sys.modules, "linux_voice_assistant.satellite", satellite_module)
    launcher = importlib.import_module("satellite.sayso.launcher")
    ctor = Mock()
    monkeypatch.setattr(launcher, "LiveKitWakeWordProvider", ctor)

    def cfg(**extra):
        return SimpleNamespace(wake_word=SimpleNamespace(
            provider="livekit", model="wake.onnx", phrase="Koda", threshold=0.4,
            refractory_seconds=2.0, **extra))

    launcher._build_wake_provider(cfg(), None)
    assert ctor.call_args.kwargs["verifier_factory"] is None

    launcher._build_wake_provider(cfg(
        dma_kws_model="/opt/m.onnx", dma_kws_phonemes=("K OW1 D AH0",), dma_kws_threshold=0.9), None)
    factory = ctor.call_args.kwargs["verifier_factory"]
    assert factory.args == ("/opt/m.onnx", ["K OW1 D AH0"], 0.9)
