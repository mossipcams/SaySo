# Plan: wait only for media actions, and keep the one-retry limit

Two code defects, each fixed where it starts.

## 1. Every action waits for media restores

`_Turn.execute` in `conversation.py` awaits `async_wait_for_restores` (up to 2 s)
before every tool call. Only actions that can touch a media player need it: a
late play or volume restore could undo them.

Change: skip the wait when every call in the batch is known not to touch media.

- Known not to touch media: any tool whose base name contains `Timer`, and any
  call whose `grounding.call_domain` is one of climate, cover, fan, light, lock,
  switch, todo, vacuum.
- Everything else still waits: media players, scenes, scripts, state questions
  and calls without a single known domain.

`volume_step.py` keeps its own wait for intents that do not come through SaySo.

## 2. A slow model defeats the one-retry limit

`_retry_window` reads the clock after the model has run. If the second failure
takes long, the 17 s window looks expired and the microphone opens a third time.

Change: read the clock when the turn starts and use that time to decide whether
the window is still open. A new window still starts from the time the turn ends.

## Files

- `custom_components/sayso/conversation.py`
- `tests/test_action_wait.py` (new)
- `tests/test_retry_slow_model.py` (new)

No existing test is edited. No change to `ARCHITECTURE.md`: ownership and the
single tool-execution call site stay the same.

## Verification

- Each new regression test fails on the old code.
- `tests/test_retry_listen.py`, `tests/test_volume_wait.py`,
  `tests/test_ducking.py`, `tests/test_ducking_idle.py`,
  `tests/test_architecture_boundaries.py`, `tests/test_no_comments.py`
- `scripts/check`
- After installation: one real light command with the TV on.
