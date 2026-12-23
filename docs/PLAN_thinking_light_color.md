# Plan: thinking light in a colour other than red

## Problem

While the model is thinking, `satellite/sayso/wake_led.py` blinks the eMeet's
mute LED, which is red. The user wants green or blue.

## Findings

- The eMeet OfficeCore M0 Plus (USB `328F:0109`) accepts HID output report 2
  with five bits: off-hook, ring, hold, microphone, mute (bits 0 to 4).
- Linux only exposes the mute bit as an LED. The other four need a write to the
  device's `hidraw` node. The satellite user is in the `input` group and can
  write to it.
- All four were accepted on the live device on 2026-12-23 with no error and no
  effect on the running satellite.
- A published copy of the M0 Plus manual lists "Caller display: Flash blue",
  which matches the ring signal. The colour has not been seen on the device yet.

## Change

- `start_thinking` blinks the ring bit: write `02 02` for on and `02 00` for
  off to the first match of
  `/sys/bus/hid/devices/0003:328F:0109.*/hidraw/hidraw*`, opened as
  `/dev/<name>`.
- When no such node exists, keep today's mute LED blink.
- The wake flash, blink speed, 30 s cap and stop behaviour stay the same.

## Files

- `satellite/sayso/wake_led.py`
- `satellite/sayso/test_thinking_light.py` (new; existing tests unchanged)
- `satellite/README.md` (the wake LED paragraph)

## Verification

- New tests: the ring bit is written on and ends off; the mute LED is not
  touched; without a hidraw node the mute LED blink is used.
- `pytest -q -p no:homeassistant satellite/sayso`
- `scripts/check` before the pull request.
- On the device: someone looks at the light during a command. If it is not blue
  or it makes a sound, change the one bit constant.
