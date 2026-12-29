from __future__ import annotations

import ctypes
import fcntl
import logging
import os
import struct
import tempfile
import threading
import time

import pytest

from satellite.sayso import respeaker, wake_led

_EVENT = struct.Struct("llHHi")


def _wait_until(predicate, timeout_s: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


def _led_values(data: bytes) -> list[int]:
    values = []
    for offset in range(0, len(data), _EVENT.size):
        _, _, etype, _, value = _EVENT.unpack_from(data, offset)
        if etype == wake_led.EV_LED:
            values.append(value)
    return values


def _recorded_commands(transfers: list[dict]) -> list[tuple[int, bytes]]:
    return [(record["wValue"], record["payload"]) for record in transfers]


@pytest.fixture(autouse=True)
def _reset_ring(monkeypatch):
    wake_led.stop_ring_worker()
    monkeypatch.setattr(wake_led, "_respeaker_warn_logged", False)
    yield
    wake_led.stop_ring_worker()
    monkeypatch.setattr(wake_led, "_respeaker_warn_logged", False)


def _make_respeaker(tmp_path, monkeypatch, busnum: str = "1", devnum: str = "5"):
    devices = tmp_path / "devices"
    devices.mkdir()
    device = devices / "1.1"
    device.mkdir()
    (device / "idVendor").write_text("2886\n")
    (device / "idProduct").write_text("001a\n")
    (device / "busnum").write_text(busnum + "\n")
    (device / "devnum").write_text(devnum + "\n")
    usb_root = tmp_path / "bus" / "usb"
    usb_path = usb_root / f"{int(busnum):03d}" / f"{int(devnum):03d}"
    usb_path.parent.mkdir(parents=True)
    usb_path.write_bytes(b"")
    monkeypatch.setattr(respeaker, "RESPEAKER_GLOB", str(devices / "*"))
    monkeypatch.setattr(respeaker, "USBFS_ROOT", str(usb_root))
    return usb_path


def _install_fake_ioctl(monkeypatch, transfers: list[dict], opened: list[str]):
    real_open = os.open
    real_ioctl = fcntl.ioctl

    def fake_open(path, flags, *args, **kwargs):
        opened.append(str(path))
        return real_open(path, flags, *args, **kwargs)

    def fake_ioctl(fd, request, arg):
        if not isinstance(arg, respeaker._UsbControl):
            return real_ioctl(fd, request, arg)
        record = arg
        transfers.append(
            {
                "request": request,
                "bRequestType": record.bRequestType,
                "bRequest": record.bRequest,
                "wValue": record.wValue,
                "wIndex": record.wIndex,
                "wLength": record.wLength,
                "timeout": record.timeout,
                "payload": ctypes.string_at(record.data, record.wLength),
            }
        )
        return 0

    monkeypatch.setattr(os, "open", fake_open)
    monkeypatch.setattr(fcntl, "ioctl", fake_ioctl)


@pytest.fixture
def ring(tmp_path, monkeypatch):
    transfers: list[dict] = []
    opened: list[str] = []
    usb_path = _make_respeaker(tmp_path, monkeypatch)
    _install_fake_ioctl(monkeypatch, transfers, opened)
    return transfers, opened, usb_path


def test_ioctl_struct_not_byref():
    request = respeaker._UsbControl()
    request.bRequestType = 0x40
    request.bRequest = 0
    request.wValue = 1
    request.wIndex = 20
    request.wLength = 0
    request.timeout = 500
    request.data = ctypes.c_void_p(0)
    with tempfile.NamedTemporaryFile() as handle:
        with pytest.raises(OSError):
            fcntl.ioctl(handle.fileno(), respeaker.USBDEVFS_CONTROL, request)
        with pytest.raises(TypeError):
            fcntl.ioctl(
                handle.fileno(), respeaker.USBDEVFS_CONTROL, ctypes.byref(request)
            )


def test_flash_sends_doa_color_then_direction_effect(ring):
    transfers, opened, usb_path = ring
    wake_led.flash()
    assert _wait_until(lambda: len(transfers) >= 2)
    assert opened and opened[0] == str(usb_path)
    assert _recorded_commands(transfers)[:2] == [
        (wake_led.LED_DOA_COLOR, struct.pack("<II", 0x000020, 0x00FFFF)),
        (wake_led.LED_EFFECT, bytes([4])),
    ]
    for record in transfers:
        assert record["request"] == 0xC0185500
        assert record["bRequestType"] == 0x40
        assert record["bRequest"] == 0
        assert record["wIndex"] == 20
        assert record["timeout"] == 500
        assert record["wLength"] == len(record["payload"])


def test_start_and_stop_thinking_send_expected_sequence(ring, monkeypatch):
    transfers, _, _ = ring
    monkeypatch.setattr(wake_led, "RING_FLASH_HALF_PERIOD_S", 0.01)
    wake_led.start_thinking()
    assert _wait_until(lambda: len(transfers) >= 2)
    wake_led.stop_thinking()
    assert _wait_until(
        lambda: transfers
        and transfers[-1]["wValue"] == wake_led.LED_EFFECT
        and transfers[-1]["payload"] == bytes([0])
    )
    commands = _recorded_commands(transfers)
    assert commands[0] == (wake_led.LED_COLOR, struct.pack("<I", 0x00FF00))
    assert wake_led.LED_EFFECT in (c[0] for c in commands[1:])
    assert all(c[0] not in (13, 15) for c in commands)
    assert commands[-1] == (wake_led.LED_EFFECT, bytes([0]))


def test_calls_run_in_order_on_single_worker(ring):
    transfers, _, _ = ring
    wake_led.flash()
    wake_led.start_thinking()
    wake_led.stop_thinking()
    assert _wait_until(lambda: len(transfers) >= 5)
    commands = _recorded_commands(transfers)
    assert commands[0] == (wake_led.LED_DOA_COLOR, struct.pack("<II", 0x000020, 0x00FFFF))
    assert commands[1] == (wake_led.LED_EFFECT, bytes([4]))
    assert (wake_led.LED_COLOR, struct.pack("<I", 0x00FF00)) in commands
    assert commands[-1] == (wake_led.LED_EFFECT, bytes([0]))


def test_public_functions_do_not_wait_for_usb(tmp_path, monkeypatch):
    opened: list[str] = []
    _make_respeaker(tmp_path, monkeypatch)
    entered = threading.Event()
    release = threading.Event()

    def blocking_ioctl(fd, request, arg):
        entered.set()
        release.wait(timeout=2.0)
        return 0

    monkeypatch.setattr(fcntl, "ioctl", blocking_ioctl)
    wake_led.flash()
    assert entered.wait(timeout=2.0)
    release.set()
    assert _wait_until(lambda: entered.is_set())


def test_respeaker_present_never_touches_hidraw_or_mute_led(
    tmp_path, monkeypatch, ring
):
    transfers, _, _ = ring
    hidraw_dir = tmp_path / "hidraw"
    hidraw_dir.mkdir()
    hidraw_file = hidraw_dir / "hidraw0"
    hidraw_file.write_bytes(b"")
    leds = tmp_path / "leds"
    leds.mkdir()
    led_file = leds / "event0"
    led_file.write_bytes(b"")
    monkeypatch.setattr(wake_led, "HIDRAW_GLOB", str(hidraw_dir / "hidraw*"))
    monkeypatch.setattr(wake_led, "LED_GLOB", str(leds / "event*"))
    monkeypatch.setattr(wake_led, "INPUT_DIR", str(leds))
    wake_led.flash()
    wake_led.start_thinking()
    wake_led.stop_thinking()
    assert _wait_until(lambda: len(transfers) >= 5)
    assert hidraw_file.read_bytes() == b""
    assert led_file.read_bytes() == b""
    assert wake_led._blink_thread is None
    assert wake_led._blink_stop is None


def test_thinking_cap_turns_ring_off(tmp_path, monkeypatch, ring):
    transfers, _, _ = ring
    monkeypatch.setattr(wake_led, "THINKING_CAP_S", 0.05)
    monkeypatch.setattr(wake_led, "RING_FLASH_HALF_PERIOD_S", 0.01)
    wake_led.start_thinking()
    assert _wait_until(
        lambda: _recorded_commands(transfers)[-1:]
        == [(wake_led.LED_EFFECT, bytes([0]))]
        if transfers
        else False
    )


def test_listening_cap_turns_ring_off(tmp_path, monkeypatch, ring):
    transfers, _, _ = ring
    monkeypatch.setattr(wake_led, "THINKING_CAP_S", 0.05)
    wake_led.flash()
    assert _wait_until(lambda: len(transfers) >= 3)
    assert _recorded_commands(transfers)[-1] == (wake_led.LED_EFFECT, bytes([0]))


def test_older_cap_does_not_turn_off_newer_state(tmp_path, monkeypatch, ring):
    transfers, _, _ = ring
    monkeypatch.setattr(wake_led, "THINKING_CAP_S", 0.1)
    monkeypatch.setattr(wake_led, "RING_FLASH_HALF_PERIOD_S", 0.01)
    wake_led.start_thinking()
    assert _wait_until(lambda: len(transfers) >= 2)
    monkeypatch.setattr(wake_led, "THINKING_CAP_S", 1.0)
    wake_led.flash()
    assert _wait_until(
        lambda: _recorded_commands(transfers)[-1:]
        == [(wake_led.LED_EFFECT, bytes([4]))]
    )
    time.sleep(0.15)
    assert _recorded_commands(transfers)[-1] == (wake_led.LED_EFFECT, bytes([4]))


def test_second_start_thinking_keeps_one_steady_flash(tmp_path, monkeypatch, ring):
    transfers, _, _ = ring
    monkeypatch.setattr(wake_led, "RING_FLASH_HALF_PERIOD_S", 0.05)
    wake_led.start_thinking()
    assert _wait_until(lambda: len(transfers) >= 2)
    color_count = sum(
        1 for record in transfers if record["wValue"] == wake_led.LED_COLOR
    )
    wake_led.start_thinking()
    time.sleep(0.12)
    assert sum(
        1 for record in transfers if record["wValue"] == wake_led.LED_COLOR
    ) == color_count


def test_open_failure_warns_once_then_debug(tmp_path, monkeypatch, caplog):
    transfers: list[dict] = []
    opened: list[str] = []
    _make_respeaker(tmp_path, monkeypatch)
    real_open = os.open

    def failing_open(path, flags, *args, **kwargs):
        opened.append(str(path))
        raise PermissionError(13, "permission denied", str(path))

    real_ioctl = fcntl.ioctl

    def fake_ioctl(fd, request, arg):
        if not isinstance(arg, respeaker._UsbControl):
            return real_ioctl(fd, request, arg)
        transfers.append({"request": request})
        return 0

    monkeypatch.setattr(os, "open", failing_open)
    monkeypatch.setattr(fcntl, "ioctl", fake_ioctl)
    with caplog.at_level(logging.DEBUG, logger="satellite.sayso.wake_led"):
        wake_led.flash()
        assert _wait_until(lambda: len(opened) >= 1)
        wake_led.flash()
        assert _wait_until(lambda: len(opened) >= 2)
    wake_led.stop_ring_worker()
    assert caplog.text.count("60-sayso-respeaker.rules") == 1
    assert sum(1 for record in caplog.records if record.levelno == logging.WARNING) == 1
    assert "ReSpeaker LED ring write failed" in caplog.text
    assert wake_led._respeaker_warn_logged is True
    assert transfers == []


def test_absent_respeaker_keeps_emeet_flash(tmp_path, monkeypatch):
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setattr(respeaker, "RESPEAKER_GLOB", str(empty / "*"))
    leds = tmp_path / "leds"
    leds.mkdir()
    device = leds / "event0"
    device.write_bytes(b"")
    monkeypatch.setattr(wake_led, "LED_GLOB", str(leds / "event*"))
    monkeypatch.setattr(wake_led, "INPUT_DIR", str(leds))
    monkeypatch.setattr(wake_led, "FLASH_HALF_PERIOD_S", 0.01)
    wake_led.flash()
    assert _wait_until(lambda: _led_values(device.read_bytes()) == [1, 0, 1, 0])


def test_absent_respeaker_keeps_emeet_thinking(tmp_path, monkeypatch):
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setattr(respeaker, "RESPEAKER_GLOB", str(empty / "*"))
    monkeypatch.setattr(wake_led, "HIDRAW_GLOB", str(empty / "hidraw*"))
    leds = tmp_path / "leds"
    leds.mkdir()
    device = leds / "event0"
    device.write_bytes(b"")
    monkeypatch.setattr(wake_led, "LED_GLOB", str(leds / "event*"))
    monkeypatch.setattr(wake_led, "INPUT_DIR", str(leds))
    monkeypatch.setattr(wake_led, "FLASH_HALF_PERIOD_S", 0.01)
    wake_led.start_thinking()
    thread = wake_led._blink_thread
    assert thread is not None
    assert _wait_until(lambda: device.read_bytes() != b"")
    wake_led.stop_thinking()
    thread.join(timeout=2.0)
    assert not thread.is_alive()
    assert _led_values(device.read_bytes())[-1] == 0


def test_device_scan_uses_busnum_and_devnum(tmp_path, monkeypatch):
    transfers: list[dict] = []
    opened: list[str] = []
    usb_path = _make_respeaker(tmp_path, monkeypatch, busnum="2", devnum="17")
    _install_fake_ioctl(monkeypatch, transfers, opened)
    wake_led.flash()
    assert _wait_until(lambda: len(transfers) >= 1)
    assert opened[0] == str(usb_path)
    assert opened[0].endswith("/002/017")
    wake_led.stop_ring_worker()


def test_non_respeaker_device_is_ignored(tmp_path, monkeypatch):
    devices = tmp_path / "devices"
    devices.mkdir()
    device = devices / "1.1"
    device.mkdir()
    (device / "idVendor").write_text("328f\n")
    (device / "idProduct").write_text("0109\n")
    (device / "busnum").write_text("1\n")
    (device / "devnum").write_text("2\n")
    monkeypatch.setattr(respeaker, "RESPEAKER_GLOB", str(devices / "*"))
    assert respeaker.device_path() is None