# Plan: ReSpeaker ring lights, raw audio and range

## Problem

The satellite's mic is now a ReSpeaker XVF3800 (USB `2886:001a`); the eMeet is
only the speaker and its mic is muted. `satellite/sayso/wake_led.py` still
blinks the eMeet mute LED and ends by writing it off, so the eMeet can look
unmuted when it is not. The ReSpeaker's 12-LED ring is not controlled at all.
The LED path is also the first `input*::mute` match, which can become the
ReSpeaker after a reboot.

## Facts

Checked 2026-12-29 on the Pi and in Seeed's `python_control/xvf_host.py`,
`host_control/README.md` and `xmos_firmwares/usb/readme.md`.

- A light command is a USB vendor control write to the device:
  `bmRequestType` `0x40`, `bRequest` 0, `wValue` command id, `wIndex` 20,
  little-endian payload.
- Command ids: `LED_EFFECT` 12 (1 byte), `LED_BRIGHTNESS` 13 (1 byte),
  `LED_SPEED` 15 (1 byte), `LED_COLOR` 16 (one uint32 `0xRRGGBB`),
  `LED_DOA_COLOR` 17 (two uint32: base, direction).
- Effects: 0 off, 1 breath, 2 rainbow, 3 single colour, 4 direction, 5 ring.
- The device reports `bcdDevice` 2.06. Ring mode needs firmware 2.0.7, so this
  plan does not use effect 5 or `LED_RING_COLOR`.
- The firmware animates the direction effect itself. It has no flash effect, so
  flashing means switching between effect 3 and effect 0 from the satellite.
- `fcntl.ioctl` rejects `ctypes.byref(...)`; it needs the structure itself.
- The Pi has no `pyusb`. Linux usbfs accepts the same transfer with the
  `USBDEVFS_CONTROL` ioctl, so the standard library is enough. A
  device-recipient request does not claim an interface or disturb the audio
  driver.
- `/dev/bus/usb/001/005` is `root:root 0664`. The service runs as `pi` (repo
  unit: group `audio`; `pi` is in `audio`), so it needs a udev rule.
- `test_events.py` stubs `wake_led` with only `flash`, `start_thinking` and
  `stop_thinking`. Those stay the whole interface.

## Behaviour

| State | Trigger | Ring |
|---|---|---|
| Listening | `flash()` at wake | direction effect: dim blue base, bright cyan toward the voice |
| Thinking | `start_thinking()` | green flashing, 0.25 s on and 0.25 s off (user, 2026-12-29) |
| Idle | `stop_thinking()`, 30 s cap, satellite start | off |

- ReSpeaker connected: only the ring is used; the eMeet lights are never
  written.
- ReSpeaker not connected: today's eMeet behaviour, unchanged.
- ReSpeaker connected but not writable: log one warning naming the udev rule;
  never raise and never fall back to the eMeet.
- Writes run in order on one worker thread, so the voice path never waits on
  USB and a late write cannot overwrite a newer state.
- Nothing is saved to the board's flash.

## Files

Slice 1:
- `satellite/sayso/respeaker.py` (new: find the board, send one control write)
- `satellite/sayso/wake_led.py`
- `satellite/sayso/test_ring_light.py` (new; existing tests unchanged)
- `satellite/udev/60-sayso-respeaker.rules` (new, group `audio`, mode `0660`)
- `satellite/README.md` (light paragraph and rule install)

Slice 2:
- `satellite/sayso/events.py`: `stop_thinking()` on the two wake paths that end
  without a pipeline event (`_abandon`, and muted or inactive in
  `_open_microphone`); otherwise the listening light would stay on to the cap.
- `satellite/sayso/launcher.py`: `stop_thinking()` once at start, so the ring
  is off after a boot or a crash.
- `satellite/sayso/test_ring_light_wiring.py` (new)

## Verification

- Tests check the exact transfer bytes and order for each state, the 30 s cap,
  a newer state surviving an older cap, no eMeet write when the ReSpeaker is
  present, eMeet behaviour when it is absent, and the one-time warning.
- `pytest -q -p no:homeassistant satellite/sayso`, then `scripts/check`.
- On the Pi (needs the user's approval: sudo for the udev rule, file copy,
  restart): send each state once, then one spoken command while the user watches
  colours and brightness. Confirm the mic stream stays running during writes.

## Raw audio and range

The user wants raw audio and commands that work from farther away (2026-12-29).

Facts from Seeed's `host_control/README.md` and `python_control/readme.md`:

- By default the left channel is the fully processed beam (echo cancelling,
  beamforming, noise suppression, automatic gain) and the right channel is the
  speech-recognition beam. The satellite records one channel, so PipeWire mixes
  the two. Today's audio is therefore processed, against the no-processing rule.
- `AUDIO_MGR_OP_L` (resource 35, command 15) and `AUDIO_MGR_OP_R` (35, 19) take
  two bytes, category and source. No firmware change is needed.
- Category 1 is a raw microphone before any amplification. Category 3 is the
  same microphone after the board's fixed gain (Seeed default 90, about 39 dB)
  and before echo cancelling, beamforming, suppression and automatic gain.
- One raw microphone has no beamforming, so raw audio alone does not add range
  and may reduce it. This has not been measured on this board.

Measured 2026-12-29 on the Pi:

- Board defaults: left (8, 0), right (7, 3), fixed gain 90, automatic gain on
  (up to 64 times), suppression on.
- Room noise: category 1 at -92 dBFS, category 3 at -54 dBFS. At 39 dB below
  normal, speech recognition returned nothing for 6 of 7 real commands, so
  category 1 is out.
- The left signal is about 8 dB louder than the right one. They line up exactly
  (0 samples apart), so mixing them does not cancel sound.
- Koda clearly missed the user at 4:36 PM CT on the default mix (scores 0.9915,
  0.9981, 0.9973 and 0.8079 against 0.998167).

Decision (user, 2026-12-29): multi-mic, not one microphone. Both channels carry
category 7, source 3: the speech-recognition output of the beam the board
selects, before its suppression and automatic gain stage. The fixed microphone
gain still applies. Set on the board at 4:46 PM CT as a temporary setting.

Steps:

1. Compare wake scores, transcripts and levels from normal use on this signal
   with the default-mix captures from 4:25 to 4:44 PM CT. No staged repeats.
2. If Koda still misses, check a lower threshold for this mic against the saved
   TV negatives before changing it.
3. Once the user is happy, make it permanent: save it on the board
   (`SAVE_CONFIGURATION`, 48, 9) so it survives a reboot and a replug, then
   reboot the board and read it back. Ask first; document it in the README.

## Status, 2026-12-29 4:54 PM CT

- Lights are live on the Pi, merged into its local copies (backup:
  `/opt/sayso-satellite/backup-ring-light-20261229`). Each state read back
  correctly from the board: 4 listening, 3 and 0 alternating while thinking,
  0 idle and after the restart.
- Four-mic signal, first two minutes at 1 to 2 ft: 4 wakes, about 5 misses.
  Miss peaks: 0.9981, 0.9975, 0.9963, 0.9952, 0.7213.
- Replaying those misses at a cutoff of 0.995 through the second-stage Koda
  check: 3 wake, 1 is rejected by the check, 1 stays too low.
- Saved v7 near misses on the eMeet, 2026-11-30 to 2026-12-29 (27 days with
  records): 0.995 adds about 10 wakes after the check. Some may be real Kodas;
  the user has not confirmed any. No ReSpeaker TV audio has been tested.
- Changing the cutoff waits for the user's agreement.
- Left to do: trailing newlines in `wake_led.py` and `respeaker.py`, README
  notes for the microphone routing, `scripts/check`, commit.
