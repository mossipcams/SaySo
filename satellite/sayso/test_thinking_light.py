from __future__ import annotations

import builtins
import struct
import time

from satellite.sayso import wake_led

_EVENT = struct.Struct("llHHi")


def _led_values(data: bytes) -> list[int]:
    values = []
    for offset in range(0, len(data), _EVENT.size):
        _, _, etype, _, value = _EVENT.unpack_from(data, offset)
        if etype == wake_led.EV_LED:
            values.append(value)
    return values


def _wait_until(predicate, timeout_s: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


class _Capture:
    def __init__(self, writes: dict[str, list[bytes]], path: str) -> None:
        self._writes = writes
        self._path = path

    def __enter__(self) -> _Capture:
        return self

    def __exit__(self, *exc) -> bool:
        return False

    def write(self, data: bytes) -> int:
        self._writes.setdefault(self._path, []).append(bytes(data))
        return len(data)


def test_start_thinking_blinks_ring_signal_and_leaves_mute_led_untouched(
    tmp_path, monkeypatch
):
    hidraw_dir = tmp_path / "hidraw"
    hidraw_dir.mkdir()
    (hidraw_dir / "hidraw1").write_bytes(b"")
    (hidraw_dir / "hidraw0").write_bytes(b"")
    leds = tmp_path / "leds"
    leds.mkdir()
    led_device = leds / "event0"
    led_device.write_bytes(b"")
    monkeypatch.setattr(wake_led, "HIDRAW_GLOB", str(hidraw_dir / "hidraw*"))
    monkeypatch.setattr(wake_led, "LED_GLOB", str(leds / "event*"))
    monkeypatch.setattr(wake_led, "INPUT_DIR", str(leds))
    monkeypatch.setattr(wake_led, "FLASH_HALF_PERIOD_S", 0.01)
    writes: dict[str, list[bytes]] = {}
    real_open = builtins.open

    def fake_open(path, *args, **kwargs):
        if str(path).startswith("/dev/hidraw"):
            return _Capture(writes, str(path))
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", fake_open)
    wake_led.start_thinking()
    thread = wake_led._blink_thread
    assert thread is not None
    assert _wait_until(lambda: writes.get("/dev/hidraw0"))
    wake_led.stop_thinking()
    thread.join(timeout=2.0)
    assert not thread.is_alive()
    assert wake_led._blink_stop is None
    ring_writes = writes["/dev/hidraw0"]
    assert bytes([2, 2]) in ring_writes
    assert all(write in (bytes([2, 2]), bytes([2, 0])) for write in ring_writes)
    assert ring_writes[-1] == bytes([2, 0])
    assert "/dev/hidraw1" not in writes
    assert led_device.read_bytes() == b""


def test_start_thinking_falls_back_to_mute_led_without_hidraw(tmp_path, monkeypatch):
    empty = tmp_path / "empty"
    empty.mkdir()
    leds = tmp_path / "leds"
    leds.mkdir()
    led_device = leds / "event0"
    led_device.write_bytes(b"")
    monkeypatch.setattr(wake_led, "HIDRAW_GLOB", str(empty / "hidraw*"))
    monkeypatch.setattr(wake_led, "LED_GLOB", str(leds / "event*"))
    monkeypatch.setattr(wake_led, "INPUT_DIR", str(leds))
    monkeypatch.setattr(wake_led, "FLASH_HALF_PERIOD_S", 0.01)
    wake_led.start_thinking()
    thread = wake_led._blink_thread
    assert thread is not None
    assert _wait_until(lambda: led_device.read_bytes() != b"")
    wake_led.stop_thinking()
    thread.join(timeout=2.0)
    assert not thread.is_alive()
    assert wake_led._blink_stop is None
    values = _led_values(led_device.read_bytes())
    assert 1 in values
    assert values[-1] == 0
