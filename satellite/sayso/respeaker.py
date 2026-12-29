from __future__ import annotations

import ctypes
import fcntl
import glob
import os

RESPEAKER_GLOB = "/sys/bus/usb/devices/*"
USBFS_ROOT = "/dev/bus/usb"
RESPEAKER_VENDOR = "2886"
RESPEAKER_PRODUCT = "001a"
USBDEVFS_CONTROL = 0xC0185500
USB_CONTROL_TIMEOUT_MS = 500


class _UsbControl(ctypes.Structure):
    _fields_ = [
        ("bRequestType", ctypes.c_ubyte),
        ("bRequest", ctypes.c_ubyte),
        ("wValue", ctypes.c_uint16),
        ("wIndex", ctypes.c_uint16),
        ("wLength", ctypes.c_uint16),
        ("timeout", ctypes.c_uint32),
        ("data", ctypes.c_void_p),
    ]


def _read_sysfs(path: str) -> str:
    with open(path, "r", encoding="ascii") as handle:
        return handle.read().strip()


def device_path() -> str | None:
    for entry in sorted(glob.glob(RESPEAKER_GLOB)):
        try:
            if _read_sysfs(os.path.join(entry, "idVendor")) != RESPEAKER_VENDOR:
                continue
            if _read_sysfs(os.path.join(entry, "idProduct")) != RESPEAKER_PRODUCT:
                continue
            busnum = int(_read_sysfs(os.path.join(entry, "busnum")))
            devnum = int(_read_sysfs(os.path.join(entry, "devnum")))
        except (OSError, ValueError):
            continue
        return f"{USBFS_ROOT}/{busnum:03d}/{devnum:03d}"
    return None


def _transfer(fd: int, resource: int, command: int, payload: bytes) -> None:
    buffer = ctypes.create_string_buffer(payload, max(len(payload), 1))
    request = _UsbControl()
    request.bRequestType = 0x40
    request.bRequest = 0
    request.wValue = command
    request.wIndex = resource
    request.wLength = len(payload)
    request.timeout = USB_CONTROL_TIMEOUT_MS
    request.data = ctypes.cast(buffer, ctypes.c_void_p)
    fcntl.ioctl(fd, USBDEVFS_CONTROL, request)


def send_writes(
    usb_path: str, writes: list[tuple[int, int, bytes]]
) -> None:
    fd = os.open(usb_path, os.O_RDWR)
    try:
        for resource, command, payload in writes:
            _transfer(fd, resource, command, payload)
    finally:
        os.close(fd)
