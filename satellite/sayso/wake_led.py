from __future__ import annotations

import glob
import logging
import os
import queue
import struct
import threading
import time

from . import respeaker

_LOGGER = logging.getLogger(__name__)

LED_RESOURCE = 20
LED_GLOB = "/sys/class/leds/input*::mute/device/event*"
INPUT_DIR = "/dev/input"
HIDRAW_GLOB = "/sys/bus/hid/devices/0003:328F:0109.*/hidraw/hidraw*"
RING_BIT = 0x02

LED_EFFECT = 12
LED_COLOR = 16
LED_DOA_COLOR = 17

EV_SYN = 0
EV_LED = 0x11
LED_MUTE = 0x07
FLASHES = 2
FLASH_HALF_PERIOD_S = 0.15
THINKING_CAP_S = 30.0
RING_FLASH_HALF_PERIOD_S = 0.25

_blink_lock = threading.Lock()
_blink_stop: threading.Event | None = None
_blink_thread: threading.Thread | None = None

_ring_queue: queue.Queue[object] = queue.Queue()
_ring_thread: threading.Thread | None = None
_ring_stop = object()
_state_listen = object()
_state_think = object()
_state_off = object()
_thinking_active = False
_respeaker_warn_logged = False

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


def _ring_write(usb_path: str, writes: list[tuple[int, int, bytes]]) -> None:
    global _respeaker_warn_logged
    try:
        respeaker.send_writes(usb_path, writes)
    except OSError as exc:
        if not _respeaker_warn_logged:
            _respeaker_warn_logged = True
            _LOGGER.warning(
                "ReSpeaker LED ring write failed (%s); check satellite/udev/60-sayso-respeaker.rules is installed",
                exc,
            )
        else:
            _LOGGER.debug("ReSpeaker LED ring write failed: %s", exc)


def _wait_or_replace(timeout: float) -> object | None:
    try:
        return _ring_queue.get(timeout=timeout)
    except queue.Empty:
        return None


def _run_listen(usb_path: str) -> bool:
    _ring_write(
        usb_path,
        [
            (LED_RESOURCE, LED_DOA_COLOR, struct.pack("<II", 0x000020, 0x00FFFF)),
            (LED_RESOURCE, LED_EFFECT, bytes([4])),
        ],
    )
    deadline = time.monotonic() + THINKING_CAP_S
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            _ring_write(usb_path, [(LED_RESOURCE, LED_EFFECT, bytes([0]))])
            return False
        newer = _wait_or_replace(remaining)
        if newer is None:
            _ring_write(usb_path, [(LED_RESOURCE, LED_EFFECT, bytes([0]))])
            return False
        if newer is _ring_stop:
            return True
        if newer is _state_off:
            _ring_write(usb_path, [(LED_RESOURCE, LED_EFFECT, bytes([0]))])
            return False
        if newer is _state_think:
            return _run_think(usb_path, fresh=True)
        if newer is _state_listen:
            return _run_listen(usb_path)


def _run_think(usb_path: str, *, fresh: bool) -> bool:
    global _thinking_active
    already = _thinking_active
    _thinking_active = True
    try:
        if fresh and not already:
            _ring_write(
                usb_path, [(LED_RESOURCE, LED_COLOR, struct.pack("<I", 0x00FF00))]
            )
        deadline = time.monotonic() + THINKING_CAP_S
        on = True
        while time.monotonic() < deadline:
            effect = 3 if on else 0
            _ring_write(usb_path, [(LED_RESOURCE, LED_EFFECT, bytes([effect]))])
            on = not on
            remaining = min(RING_FLASH_HALF_PERIOD_S, deadline - time.monotonic())
            if remaining <= 0:
                break
            newer = _wait_or_replace(remaining)
            if newer is None:
                continue
            if newer is _ring_stop:
                return True
            if newer is _state_off:
                _ring_write(usb_path, [(LED_RESOURCE, LED_EFFECT, bytes([0]))])
                return False
            if newer is _state_think:
                deadline = time.monotonic() + THINKING_CAP_S
                continue
            if newer is _state_listen:
                return _run_listen(usb_path)
        _ring_write(usb_path, [(LED_RESOURCE, LED_EFFECT, bytes([0]))])
        return False
    finally:
        _thinking_active = False


def _ring_worker() -> None:
    while True:
        state = _ring_queue.get()
        if state is _ring_stop:
            return
        usb_path = respeaker.device_path()
        if usb_path is None:
            continue
        if state is _state_off:
            _ring_write(usb_path, [(LED_RESOURCE, LED_EFFECT, bytes([0]))])
        elif state is _state_listen:
            if _run_listen(usb_path):
                return
        elif state is _state_think:
            if _thinking_active:
                continue
            if _run_think(usb_path, fresh=True):
                return


def _ensure_ring_worker() -> None:
    global _ring_thread
    if _ring_thread is None or not _ring_thread.is_alive():
        _ring_thread = threading.Thread(target=_ring_worker, daemon=True)
        _ring_thread.start()


def _post_ring(state: object) -> None:
    _ensure_ring_worker()
    _ring_queue.put(state)


def stop_ring_worker() -> None:
    global _ring_thread, _thinking_active
    _thinking_active = False
    if _ring_thread is not None and _ring_thread.is_alive():
        _ring_queue.put(_ring_stop)
        _ring_thread.join(timeout=2.0)
    _ring_thread = None
    while True:
        try:
            _ring_queue.get_nowait()
        except queue.Empty:
            break


def _flash() -> None:
    matches = sorted(glob.glob(LED_GLOB))
    if not matches:
        _LOGGER.debug("No eMeet mute LED found; skipping wake flash")
        return
    _pulse(os.path.join(INPUT_DIR, os.path.basename(matches[0])))


def flash() -> None:
    if respeaker.device_path() is not None:
        _post_ring(_state_listen)
        return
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
    if respeaker.device_path() is not None:
        _post_ring(_state_think)
        return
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
    if respeaker.device_path() is not None:
        _post_ring(_state_off)
        return
    with _blink_lock:
        stop = _blink_stop
        _blink_stop = None
        if stop is not None:
            stop.set()
