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

EV_SYN = 0
EV_LED = 0x11
LED_MUTE = 0x07
FLASHES = 2
FLASH_HALF_PERIOD_S = 0.15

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
