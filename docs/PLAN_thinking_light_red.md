# Plan: thinking light back to the red mute LED

## Problem

On 2026-12-25 the eMeet passed only a 2375 Hz tone and no voice, so Koda could
not wake the satellite. Replugging the eMeet fixed it with the same satellite
process running. Since 2026-12-23 the thinking blink has sent the eMeet a
telephony ring signal on and off every 0.15 s. That signal is the leading
suspect. It is not proven: one more blink after the replug left the microphone
normal.

## Change

Undo commit 6410015 in code, tests and README. The thinking blink uses the red
mute LED again and nothing writes to the eMeet's hidraw node.

## Files

- `satellite/sayso/wake_led.py`: the content before 6410015
- `satellite/README.md`: the wake LED paragraph before 6410015
- `satellite/sayso/test_thinking_light.py`: removed, it only tests the ring blink
- `docs/PLAN_thinking_light_color.md`: kept as history

## Verification

- `git diff 6410015^ -- satellite/sayso/wake_led.py satellite/README.md` is empty
- `pytest -q -p no:homeassistant satellite/sayso`
- `ruff check` and `ruff format --check` on `satellite/sayso`
- On the Pi: `wake_led.py` matches the pre-change hash, the service restarts, and
  a spoken Koda command still wakes and is answered
