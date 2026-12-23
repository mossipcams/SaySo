from __future__ import annotations

import glob
import logging
import os
import struct
import threading
import time

_LOGGER = logging.getLogger(__name__)

LED_GLOB = "/sys/class/leds/input*::mute/device/event*"
INPUT_DIR = "/dev/input"
HIDRAW_GLOB = "/sys/bus/hid/devices/0003:328F:0109.*/hidraw/hidraw*"
RING_BIT = 0x02

EV_SYN = 0
EV_LED = 0x11
LED_MUTE = 0x07
FLASHES = 2
FLASH_HALF_PERIOD_S = 0.15
THINKING_CAP_S = 30.0

_blink_lock = threading.Lock()
_blink_stop: threading.Event | None = None
_blink_thread: threading.Thread | None = None

_EVENT = struct.Struct("llHHi")


def _led_frame(value: int) -> bytes:
    return _EVENT.pack(0, 0, EV_LED, LED_MUTE, value) + _EVENT.pack(0, 0, EV_SYN, 0, 0)


def _pulse(path: str) -> None:
    try:
        with open(path, "wb", buffering=0) as device:
            for _ in range(FLASHES):
                device.write(_led_frame(1))
                time.sleep(FLASH_HALF_PERIOD_S)
                device.write(_led_frame(0))
                time.sleep(FLASH_HALF_PERIOD_S)
    except OSError as exc:
        _LOGGER.debug("eMeet mute LED flash skipped: %s", exc)


def _flash() -> None:
    matches = sorted(glob.glob(LED_GLOB))
    if not matches:
        _LOGGER.debug("No eMeet mute LED found; skipping wake flash")
        return
    _pulse(os.path.join(INPUT_DIR, os.path.basename(matches[0])))


def flash() -> None:
    threading.Thread(target=_flash, daemon=True).start()


def _blink_loop(
    path: str, stop: threading.Event, on_bytes: bytes, off_bytes: bytes
) -> None:
    global _blink_stop, _blink_thread
    deadline = time.monotonic() + THINKING_CAP_S
    try:
        with open(path, "wb", buffering=0) as device:
            while not stop.is_set() and time.monotonic() < deadline:
                device.write(on_bytes)
                if stop.wait(FLASH_HALF_PERIOD_S):
                    break
                device.write(off_bytes)
                if stop.wait(FLASH_HALF_PERIOD_S):
                    break
            device.write(off_bytes)
    except OSError as exc:
        _LOGGER.debug("eMeet thinking blink skipped: %s", exc)
    with _blink_lock:
        if _blink_stop is stop or _blink_thread is threading.current_thread():
            _blink_stop = None
            _blink_thread = None


def start_thinking() -> None:
    global _blink_stop, _blink_thread
    with _blink_lock:
        if _blink_stop is not None:
            return
        previous = _blink_thread
    if previous is not None:
        previous.join(timeout=1.0)
    with _blink_lock:
        if _blink_stop is not None:
            return
        hidraw_matches = sorted(glob.glob(HIDRAW_GLOB))
        if hidraw_matches:
            path = os.path.join("/dev", os.path.basename(hidraw_matches[0]))
            on_bytes = bytes([2, RING_BIT])
            off_bytes = bytes([2, 0])
        else:
            matches = sorted(glob.glob(LED_GLOB))
            if not matches:
                _LOGGER.debug("No eMeet mute LED found; skipping thinking blink")
                return
            path = os.path.join(INPUT_DIR, os.path.basename(matches[0]))
            on_bytes = _led_frame(1)
            off_bytes = _led_frame(0)
        stop = threading.Event()
        thread = threading.Thread(
            target=_blink_loop,
            args=(path, stop, on_bytes, off_bytes),
            daemon=True,
        )
        _blink_stop = stop
        _blink_thread = thread
        thread.start()


def stop_thinking() -> None:
    global _blink_stop
    with _blink_lock:
        stop = _blink_stop
        _blink_stop = None
        if stop is not None:
            stop.set()
