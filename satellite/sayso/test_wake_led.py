from __future__ import annotations

import logging
import struct
import time

import pytest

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


@pytest.fixture
def fake_led(tmp_path, monkeypatch):
    leds = tmp_path / "leds"
    leds.mkdir()
    device = leds / "event0"
    device.write_bytes(b"")
    monkeypatch.setattr(wake_led, "LED_GLOB", str(leds / "event*"))
    monkeypatch.setattr(wake_led, "INPUT_DIR", str(leds))
    monkeypatch.setattr(wake_led, "FLASH_HALF_PERIOD_S", 0.01)
    return device


def test_start_thinking_blinks_and_stop_leaves_led_off(fake_led):
    wake_led.start_thinking()
    thread = wake_led._blink_thread
    assert thread is not None
    assert _wait_until(lambda: fake_led.read_bytes() != b"")
    wake_led.stop_thinking()
    thread.join(timeout=2.0)
    assert not thread.is_alive()
    assert wake_led._blink_stop is None
    values = _led_values(fake_led.read_bytes())
    assert 1 in values
    assert values[-1] == 0


def test_stop_without_start_is_a_no_op():
    wake_led.stop_thinking()
    wake_led.stop_thinking()
    assert wake_led._blink_stop is None
    assert wake_led._blink_thread is None


def test_stop_is_idempotent(fake_led):
    wake_led.start_thinking()
    thread = wake_led._blink_thread
    wake_led.stop_thinking()
    wake_led.stop_thinking()
    thread.join(timeout=2.0)
    assert not thread.is_alive()
    assert wake_led._blink_stop is None
    assert _led_values(fake_led.read_bytes())[-1] == 0


def test_start_while_blinking_does_not_start_a_second_thread(fake_led):
    wake_led.start_thinking()
    first = wake_led._blink_thread
    wake_led.start_thinking()
    assert wake_led._blink_thread is first
    wake_led.stop_thinking()
    first.join(timeout=2.0)
    assert not first.is_alive()


def test_thinking_cap_ends_blinking_on_its_own(fake_led, monkeypatch):
    monkeypatch.setattr(wake_led, "THINKING_CAP_S", 0.05)
    wake_led.start_thinking()
    thread = wake_led._blink_thread
    thread.join(timeout=3.0)
    assert not thread.is_alive()
    assert wake_led._blink_stop is None
    values = _led_values(fake_led.read_bytes())
    assert 1 in values
    assert values[-1] == 0


def test_start_after_stop_joins_previous_blink_thread(fake_led):
    wake_led.start_thinking()
    first = wake_led._blink_thread
    assert first is not None

    wake_led.stop_thinking()
    wake_led.start_thinking()

    second = wake_led._blink_thread
    assert second is not None
    assert second is not first
    assert not first.is_alive()

    wake_led.stop_thinking()
    second.join(timeout=2.0)
    assert not second.is_alive()
    assert _led_values(fake_led.read_bytes())[-1] == 0


def test_no_led_device_is_a_no_op(tmp_path, monkeypatch):
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setattr(wake_led, "LED_GLOB", str(empty / "event*"))
    wake_led.start_thinking()
    assert wake_led._blink_stop is None
    assert wake_led._blink_thread is None


def test_device_open_error_is_debug_only(tmp_path, monkeypatch, caplog):
    leds = tmp_path / "leds"
    leds.mkdir()
    (leds / "event0").write_bytes(b"")
    notdir = tmp_path / "notdir"
    notdir.write_bytes(b"")
    monkeypatch.setattr(wake_led, "LED_GLOB", str(leds / "event*"))
    monkeypatch.setattr(wake_led, "INPUT_DIR", str(notdir))
    with caplog.at_level(logging.DEBUG, logger="satellite.sayso.wake_led"):
        wake_led.start_thinking()
        thread = wake_led._blink_thread
        assert thread is not None
        thread.join(timeout=2.0)
    assert not thread.is_alive()
    assert "thinking blink skipped" in caplog.text