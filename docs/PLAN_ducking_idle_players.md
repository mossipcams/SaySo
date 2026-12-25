# Plan: do not duck idle media players

## Problem

Ducking mutes idle players. Each command then waits up to 2 s for them to
unmute, and a late mute report can leave the Echo speakers at volume 0.

## Scope

- `custom_components/sayso/ducking.py`: add `MediaPlayerState.IDLE` to
  `INACTIVE_STATES`, which `_is_target` already skips.
- `tests/test_ducking_idle.py` (new): an idle player that supports mute gets no
  service call through listening and back to idle, and `async_wait_for_restores`
  has nothing to wait for; an "on" player in the same area is still muted and
  restored. Existing tests are not edited.

Unchanged: players that are playing, paused, buffering or on.

## Verification

- The new idle test fails without the change and passes with it.
- `pytest tests/test_ducking.py tests/test_volume_wait.py tests/test_ducking_idle.py tests/test_no_comments.py`
- `scripts/check`
- After deployment: one real command, checking that the action no longer waits
  2 s and that the Echo volume is untouched.
