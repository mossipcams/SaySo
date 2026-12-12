from __future__ import annotations

import argparse
import ast
import asyncio
import dataclasses
import importlib
import inspect
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

from satellite.sayso.process_audio import _ResamplingRecorder, install_native_rate_capture


class _EventType:
    VOICE_ASSISTANT_ERROR = 2
    VOICE_ASSISTANT_RUN_END = 4


class _LVAEvent:
    WAKE_WORD_DETECTED = "wake_word_detected"


class _UpstreamPipeline:
    def __init__(self, state, connection) -> None:
        self.state = state
        self._connection = connection
        self._pipeline_active = False
        self._is_streaming_audio = False
        self._tts_played = False
        self._wake_word_phrase = ""
        self.tts_finished_kwargs: list[dict] = []
        self.upstream_events: list[tuple] = []

    def _emit(self, event, data=None) -> None:
        return None

    def duck(self, owner: str = "conversation") -> None:
        return None

    def unduck(self, owner: str = "conversation") -> None:
        return None

    def mute(self) -> None:
        return None

    def stop_listening(self) -> None:
        return None

    def wakeup(self, wake_word, detection=None) -> None:
        return None

    def _start_audio_streaming(self, wake_word_phrase: str) -> None:
        return None

    def handle_audio(self, audio_chunk, audio_chunk_2=None) -> None:
        return None

    def handle_voice_event(self, event_type, data) -> None:
        self.upstream_events.append((event_type, data))

    def _tts_finished(self, pipeline_ended: bool = False) -> None:
        self.tts_finished_kwargs.append({"pipeline_ended": pipeline_ended})


class _UpstreamProtocol:
    def __init__(self, *args, **kwargs) -> None:
        return None

    def handle_message(self, msg):
        return iter(())

    def send_messages(self, msgs):
        return None


def _connection() -> SimpleNamespace:
    return SimpleNamespace(send_messages=Mock())


def _install_handlers(monkeypatch: pytest.MonkeyPatch, sounds, wake_hook=None, stt_capture=None):
    model = ModuleType("aioesphomeapi.model")
    model.VoiceAssistantEventType = _EventType
    events = ModuleType("linux_voice_assistant.events")
    events.LVAEvent = _LVAEvent
    standard = ModuleType("linux_voice_assistant.pipeline.standard")
    standard.StandardPipeline = type("StandardPipeline", (_UpstreamPipeline,), {})
    verification = ModuleType("linux_voice_assistant.pipeline.wake_word_verification")
    verification.WakeWordVerificationPipeline = type(
        "WakeWordVerificationPipeline", (_UpstreamPipeline,), {}
    )
    monkeypatch.setitem(sys.modules, "aioesphomeapi.model", model)
    monkeypatch.setitem(sys.modules, "linux_voice_assistant.events", events)
    monkeypatch.setitem(sys.modules, "linux_voice_assistant.pipeline.standard", standard)
    monkeypatch.setitem(
        sys.modules, "linux_voice_assistant.pipeline.wake_word_verification", verification
    )
    monkeypatch.setattr("satellite.sayso.events.threading.Timer", Mock())

    from satellite.sayso.events import install_voice_handlers

    protocol = type("VoiceSatelliteProtocol", (_UpstreamProtocol,), {})
    install_voice_handlers(protocol, sounds, wake_hook, stt_capture=stt_capture)
    return standard.StandardPipeline


def _sounds(tmp_path):
    return SimpleNamespace(
        wake=tmp_path / "ack.wav",
        failure=tmp_path / "failure.wav",
        unavailable=tmp_path / "unavailable.wav",
    )


def _state(**overrides) -> SimpleNamespace:
    values = {"muted": False, "tts_player": Mock(spec=["play"])}
    values.update(overrides)
    return SimpleNamespace(**values)


def test_tts_finished_forwards_pipeline_ended_kwarg(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    protocol = _install_handlers(monkeypatch, _sounds(tmp_path))
    satellite = protocol(_state(), _connection())

    satellite._tts_finished(pipeline_ended=True)

    assert satellite.tts_finished_kwargs == [{"pipeline_ended": True}]


def test_tts_finished_forwards_positional_arguments(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    protocol = _install_handlers(monkeypatch, _sounds(tmp_path))
    satellite = protocol(_state(), _connection())

    satellite._tts_finished(True)

    assert satellite.tts_finished_kwargs == [{"pipeline_ended": True}]


@pytest.mark.parametrize(
    ("configured", "expected"),
    [("speaker", "pulse/speaker"), ("pulse/speaker", "pulse/speaker")],
)
@pytest.mark.usefixtures("upstream_recorder")
def test_launcher_passes_pulse_output_device_and_no_pipeline_ended_sound(
    monkeypatch: pytest.MonkeyPatch, configured: str, expected: str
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
    monkeypatch.setattr(sys, "argv", list(sys.argv))

    launcher = importlib.import_module("satellite.sayso.launcher")
    cfg = SimpleNamespace(
        satellite=SimpleNamespace(name="Living Room", device_name="sayso-living-room"),
        home_assistant=SimpleNamespace(port=6053),
        audio=SimpleNamespace(
            input_device="mic",
            output_device=configured,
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

    argv = sys.argv
    assert argv[argv.index("--audio-output-device") + 1] == expected
    assert argv[argv.index("--pipeline-ended-sound") + 1] == ""
    upstream.run.assert_called_once_with()


class _FakeRecorder:
    def __init__(self, samplerate: int, channels: int, blocksize: int) -> None:
        self.samplerate = samplerate
        self.channels = channels
        self.blocksize = blocksize

    def __enter__(self) -> "_FakeRecorder":
        return self

    def __exit__(self, *exc) -> None:
        return None


class _FakeMic:
    def __init__(self, mic_id: str | None) -> None:
        self.id = mic_id
        self.name = "snowball"

    def recorder(self, samplerate, channels, blocksize):
        return _FakeRecorder(samplerate, channels, blocksize)


class _UpstreamReconnectingRecorder:
    def __init__(self, mic, n_channels: int, block_size: int, activity) -> None:
        self._mic = mic
        self._n_channels = n_channels
        self._block_size = block_size
        self._activity = activity
        self._recorder = None

    def __enter__(self):
        self._open()
        return self

    def __exit__(self, *exc_info) -> None:
        self._recorder = None

    def _open(self) -> None:
        self._recorder = self._mic.recorder(
            samplerate=16000, channels=self._n_channels, blocksize=self._block_size
        )

    def _refresh_mic(self) -> None:
        mic_id = getattr(self._mic, "id", None)
        if mic_id is not None:
            self._mic = _FakeMic(mic_id)


@pytest.fixture
def upstream_recorder(monkeypatch: pytest.MonkeyPatch) -> type:
    recorder_cls = type("ReconnectingRecorder", (_UpstreamReconnectingRecorder,), {})
    package = ModuleType("linux_voice_assistant")
    package.__path__ = []
    microphone = ModuleType("linux_voice_assistant.microphone")
    microphone.ReconnectingRecorder = recorder_cls
    monkeypatch.setitem(sys.modules, "linux_voice_assistant", package)
    monkeypatch.setitem(sys.modules, "linux_voice_assistant.microphone", microphone)
    return recorder_cls


def _install_reconnecting_lva(recorder_cls: type, opened: list) -> ModuleType:
    lva_main = ModuleType("linux_voice_assistant.__main__")

    def process_audio(state, mic, blocksize, microphone_activity):
        with recorder_cls(mic, 1, blocksize, microphone_activity) as recorder:
            recorder._refresh_mic()
            recorder._open()
            opened.append(recorder._recorder)

    lva_main.process_audio = process_audio
    install_native_rate_capture(lva_main, capture_rate=44100, gain_db=0.0, channels=1)
    return lva_main


def test_recorder_opened_after_mic_refresh_keeps_resampling_wrapper(
    upstream_recorder: type,
) -> None:
    opened: list = []
    lva_main = _install_reconnecting_lva(upstream_recorder, opened)

    lva_main.process_audio(SimpleNamespace(), _FakeMic("snowball"), 1024, None)

    assert isinstance(opened[-1], _ResamplingRecorder)


def test_refresh_without_new_mic_does_not_stack_resampling_wrappers(
    upstream_recorder: type,
) -> None:
    opened: list = []
    lva_main = _install_reconnecting_lva(upstream_recorder, opened)

    lva_main.process_audio(SimpleNamespace(), _FakeMic(None), 1024, None)

    assert isinstance(opened[-1], _ResamplingRecorder)
    assert not isinstance(opened[-1]._recorder, _ResamplingRecorder)


@pytest.mark.usefixtures("upstream_recorder")
def test_install_uses_lva_microphone_reconnecting_recorder() -> None:
    lva_main = ModuleType("linux_voice_assistant.__main__")
    lva_main.process_audio = lambda state, mic, blocksize, microphone_activity: None

    install_native_rate_capture(lva_main, capture_rate=44100, gain_db=0.0, channels=1)

    assert callable(lva_main.process_audio)


def test_wakeup_records_wake_word_phrase(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    protocol = _install_handlers(monkeypatch, _sounds(tmp_path))
    satellite = protocol(_state(), _connection())
    satellite._wake_word_phrase = ""

    satellite.wakeup(SimpleNamespace(wake_word="Koda"))

    assert satellite._wake_word_phrase == "Koda"


def test_duplicate_wake_up_error_plays_no_failure_sound_and_still_finishes(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    sounds = _sounds(tmp_path)
    wake_hook = Mock()
    stt_capture = Mock()
    protocol = _install_handlers(monkeypatch, sounds, wake_hook=wake_hook, stt_capture=stt_capture)
    state = _state()
    satellite = protocol(state, _connection())
    satellite._sayso_capture_id = "cmd-1"
    satellite._connection._sayso_wake_capture_id = None

    satellite.handle_voice_event(_EventType.VOICE_ASSISTANT_ERROR, {"code": "duplicate_wake_up_detected"})
    satellite._tts_finished(pipeline_ended=False)

    state.tts_player.play.assert_not_called()
    wake_hook.rearm.assert_called_once_with()
    stt_capture.end_command.assert_called_once()
    assert stt_capture.end_command.call_args.args[0] == "cmd-1"


def test_patched_lva_tree_exports_lva_event() -> None:
    lva_src = os.environ.get("SAYSO_LVA_SRC")
    if not lva_src:
        pytest.skip("SAYSO_LVA_SRC is not set")

    events_path = Path(lva_src) / "linux_voice_assistant" / "events.py"
    assert events_path.is_file(), f"missing {events_path}"
    tree = ast.parse(events_path.read_text(encoding="utf-8"))
    exported = [
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module == "peripheral_api"
        for alias in node.names
    ]
    assert "LVAEvent" in exported


_V221_HOOK_ARGUMENTS = {
    "handle_voice_event": ["self", "event_type", "data"],
    "handle_audio": ["self", "audio_chunk", "audio_chunk_2"],
    "wakeup": ["self", "wake_word", "detection"],
    "_tts_finished": ["self", "pipeline_ended"],
    "mute": ["self"],
    "stop_listening": ["self"],
    "duck": ["self", "owner"],
}


@pytest.mark.parametrize(
    ("module", "class_name"),
    [("standard", "StandardPipeline"), ("wake_word_verification", "WakeWordVerificationPipeline")],
)
def test_patched_lva_pipeline_hooks_have_v221_arguments(module: str, class_name: str) -> None:
    lva_src = os.environ.get("SAYSO_LVA_SRC")
    if not lva_src:
        pytest.skip("SAYSO_LVA_SRC is not set")

    path = Path(lva_src) / "linux_voice_assistant" / "pipeline" / f"{module}.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    classes = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name]
    assert len(classes) == 1, f"{class_name} missing from {path}"
    arguments = {
        node.name: [arg.arg for arg in node.args.args]
        for node in classes[0].body
        if isinstance(node, ast.FunctionDef)
    }
    for name, expected in _V221_HOOK_ARGUMENTS.items():
        assert arguments.get(name) == expected, f"{class_name}.{name} in {path}"


class _ParserCaptured(Exception):
    pass


def _real_lva(module_name: str) -> ModuleType:
    try:
        importlib.import_module("linux_voice_assistant")
    except Exception as exc:
        reason = f"linux_voice_assistant is not importable: {exc!r}"
        if os.environ.get("CI"):
            pytest.fail(reason)
        pytest.skip(reason)
    return importlib.import_module(module_name)


def _param_names(func) -> list[str]:
    return list(inspect.signature(func).parameters)


def _launcher_flags() -> list[str]:
    tree = ast.parse(Path(__file__).with_name("launcher.py").read_text(encoding="utf-8"))
    main = next(
        node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "main"
    )
    return sorted(
        {
            node.value
            for node in ast.walk(main)
            if isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and node.value.startswith("--")
        }
    )


def test_real_lva_main_entry_points_have_overlay_signatures() -> None:
    lva_main = _real_lva("linux_voice_assistant.__main__")

    assert _param_names(lva_main.process_audio) == [
        "state",
        "mic",
        "block_size",
        "microphone_activity",
    ]
    assert _param_names(lva_main.run) == []


def test_real_reconnecting_recorder_matches_overlay_contract() -> None:
    microphone = _real_lva("linux_voice_assistant.microphone")
    recorder = microphone.ReconnectingRecorder

    assert _param_names(recorder.__init__) == [
        "self",
        "mic",
        "n_channels",
        "block_size",
        "activity",
    ]
    assert callable(getattr(recorder, "_refresh_mic", None))
    assert callable(getattr(recorder, "_open", None))


def test_real_voice_satellite_protocol_has_overlay_methods() -> None:
    satellite = _real_lva("linux_voice_assistant.satellite")
    protocol = satellite.VoiceSatelliteProtocol

    for name in ("__init__", "handle_message", "send_messages", "_emit"):
        assert callable(getattr(protocol, name, None)), name


@pytest.mark.parametrize(
    ("module_name", "class_name"),
    [
        ("linux_voice_assistant.pipeline.standard", "StandardPipeline"),
        (
            "linux_voice_assistant.pipeline.wake_word_verification",
            "WakeWordVerificationPipeline",
        ),
    ],
)
def test_real_pipelines_expose_overlay_hooks(module_name: str, class_name: str) -> None:
    pipeline = getattr(_real_lva(module_name), class_name)

    for name in (
        "handle_voice_event",
        "stop_listening",
        "mute",
        "duck",
        "unduck",
        "_start_audio_streaming",
    ):
        assert callable(getattr(pipeline, name, None)), name
    assert isinstance(inspect.getattr_static(pipeline, "active"), property)
    assert _param_names(pipeline.handle_audio) == ["self", "audio_chunk", "audio_chunk_2"]
    assert inspect.signature(pipeline.handle_audio).parameters["audio_chunk_2"].default is None
    assert _param_names(pipeline.wakeup) == ["self", "wake_word", "detection"]
    assert inspect.signature(pipeline.wakeup).parameters["detection"].default is None
    assert _param_names(pipeline._tts_finished) == ["self", "pipeline_ended"]
    assert inspect.signature(pipeline._tts_finished).parameters["pipeline_ended"].default is False


def test_real_lva_events_and_external_wake_resolve() -> None:
    events = _real_lva("linux_voice_assistant.events")
    external_wake = _real_lva("linux_voice_assistant.external_wake")

    assert hasattr(events.LVAEvent, "WAKE_WORD_DETECTED")
    assert hasattr(events.LVAEvent, "IDLE")
    assert callable(external_wake.set_provider)
    assert callable(external_wake.feed)


def test_real_mpv_player_accepts_device_keyword() -> None:
    mpv_player = _real_lva("linux_voice_assistant.mpv_player")

    assert "device" in inspect.signature(mpv_player.MpvMediaPlayer).parameters


def test_real_libmpv_player_end_file_signature() -> None:
    libmpv = _real_lva("linux_voice_assistant.player.libmpv")

    assert _param_names(libmpv.LibMpvPlayer._on_end_file) == ["self", "event"]


def test_real_server_state_has_overlay_fields() -> None:
    models = _real_lva("linux_voice_assistant.models")
    field_names = {field.name for field in dataclasses.fields(models.ServerState)}

    assert {
        "disable_builtin_wake_word",
        "muted",
        "mic_volume",
        "mic_auto_gain",
        "mic_noise_suppression",
    } <= field_names
    for name in ("persist_mic_volume", "persist_mic_gain", "persist_mic_noise"):
        assert callable(getattr(models.ServerState, name, None)), name


def test_real_argparse_accepts_every_launcher_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    lva_main = _real_lva("linux_voice_assistant.__main__")
    captured: list[argparse.ArgumentParser] = []

    def capture(parser, args=None, namespace=None):
        captured.append(parser)
        raise _ParserCaptured

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", capture)
    with pytest.raises(_ParserCaptured):
        asyncio.run(lva_main.main())

    known = captured[0]._option_string_actions
    flags = _launcher_flags()
    assert {"--device-name", "--disable-built-in-wake-word", "--enable-sendspin-bridge"} <= set(flags)
    assert [flag for flag in flags if flag not in known] == []


@pytest.mark.parametrize(
    "module_name",
    [
        "linux_voice_assistant.pipeline.standard",
        "linux_voice_assistant.pipeline.wake_word_verification",
    ],
)
def test_real_pipeline_start_request_pins_unity_audio_settings(module_name: str) -> None:
    pipeline_module = _real_lva(module_name)

    request = pipeline_module._pipeline_start_request("Koda")

    assert request.start is True
    assert request.HasField("audio_settings")
    assert request.audio_settings.volume_multiplier == 1.0
    assert request.audio_settings.auto_gain == 0
    assert request.audio_settings.noise_suppression_level == 0


def test_real_protocol_advertises_wake_word_audio_feature() -> None:
    satellite = _real_lva("linux_voice_assistant.satellite")

    from aioesphomeapi.model import VoiceAssistantFeature

    from satellite.sayso.events import WAKE_WORD_AUDIO_FEATURE

    assert VoiceAssistantFeature.WAKE_WORD_AUDIO == WAKE_WORD_AUDIO_FEATURE
    init_source = inspect.getsource(satellite.VoiceSatelliteProtocol.__init__)
    assert "VoiceAssistantFeature.WAKE_WORD_AUDIO" in init_source
