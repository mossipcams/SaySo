# Plan: repeat a failed command without the wake word

User requirement (2026-12-05): "If it says it's a failure or to repeat, I should
be able to say the command again without saying Koda." Retries must follow one
rule, owned in one place.

## Architecture (decided 2026-12-05)

SaySo owns the retry through HA's native follow-up contract. The satellite adds
no retry of its own.

- HA keeps the satellite listening when the agent's `ConversationResult` has
  `continue_conversation=True` (`conversation/models.py:80`); the pipeline
  routes the next turn back to the same agent
  (`assist_pipeline/pipeline.py:1346-1347`); LVA reopens the mic after TTS
  without the wake word (`linux_voice_assistant/satellite.py:622, 1039-1057`).
  Clarifying questions already use this path.
- Only SaySo knows a turn failed. The satellite stays a thin audio overlay with
  no language understanding (ARCHITECTURE.md).
- Not covered: pipeline errors before SaySo (STT recognised nothing; failure
  chime, no spoken reply). They never reach the agent. 1 of 46 turns
  Nov 29 - Dec 5.

## Rule

- A failed SaySo turn keeps listening: any error result, or a text-only reply
  with no tool run this turn that is one of the model's "did not get that"
  phrases (`DID_NOT_GET_THAT_REPLIES`).
- Exactly one retry per failure: if the retry turn also fails, the result does
  not continue and the mic closes.
- The retry window is the follow-up only: `RETRY_WINDOW_TTL = 30` seconds
  (reply + settle + the user's repeat). No memory carries into a later wake.
- Successful actions, information answers and clarifying questions unchanged.

## Slice A — SaySo (mostly done)

Already in the tree: `_retry_window` / `_failed_turn` (current-turn tool check),
`_plain_speech`, `_is_did_not_get_that`, `DID_NOT_GET_THAT_REPLIES`,
`tests/test_retry_listen.py`.

Change: `RETRY_WINDOW_TTL` 300 -> 30. Tests: a failure 31 s after an
un-retried failure gets a retry window again; a failure within the window does
not.

Scope: `custom_components/sayso/const.py`, `tests/test_retry_listen.py`.

## Slice B — satellite: remove the retry, keep the deaf-guard

Remove the satellite retry run: `_start_continued_conversation`,
`_abort_continued_run`, `retry_wake` / `_sayso_wake_started`,
`_sayso_retry_guard_token` and the RUN_START clearing, and their tests.

Keep the failure-chime fallback: after `_fail_turn`, a token- and lock-guarded
watchdog (`PLAYBACK_HANDOFF_TIMEOUT_S`) rearms the wake hook exactly once if the
chime's done callback is dropped, and never acts if a newer run started.
Keep its tests (dropped callback rearms once; normal path rearms once and the
late watchdog does nothing; newer run blocks it). Keep the thinking LED.

Scope: `satellite/sayso/events.py`, `satellite/sayso/test_events.py`.

## Verification

- `ruff check .`, `ruff format --check .` (no explicit paths)
- `pytest tests evals/tests --ignore=tests/test_realistic_v3.py`
- `pytest -q satellite/sayso -p no:homeassistant`
- Live, after deploy (user): make a command fail, repeat it without Koda, confirm
  it runs; make the retry fail too, confirm the mic closes.
