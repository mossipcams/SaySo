# Plan: PR #241 review fixes

User approved all 8 review findings (2026-12-05). Two router slices, each a
follow-up commit on `ajax/open-defects`; no force push.

## Slice 1 — satellite failure path and LED (implemented)

Scope: `satellite/sayso/events.py`, `satellite/sayso/wake_led.py`,
`satellite/sayso/test_events.py`, `satellite/sayso/test_wake_led.py`.

1. `stop()` / `wakeup()` invalidate the failure token but leave
   `_chime_rearm_pending=True`, so later `_tts_finished` never rearms Koda.
   Every path that invalidates the token must also clear the flag (the new
   run or the stop owns the rearm from then on).
2. `_run_failure_step` returns for good when `_pipeline_active` is True:
   no reschedule, flag left True. No path may leave the flag True without an
   owner; if a run is active, that run's `_tts_finished` (or a rescheduled
   step) must rearm.
3. `_fail_turn` forces `_pipeline_active=False` before HA's RUN_END, which
   lets a new wake overlap the old run and the old RUN_END unduck/idle the new
   run. Leave `_pipeline_active` to LVA; the failure step keys off its own
   token/state.
4. `wake_led`: `start_thinking` must not run two blink threads at once (join
   the previous thread, or keep one long-lived thread); the LED ends off.

Tests: stop during the chime then a normal reply rearms; step while a run is
active still rearms exactly once; `_fail_turn` does not touch
`_pipeline_active`; back-to-back stop/start leaves one blink thread. Existing
watchdog tests keep passing.

Status (slice 1): done. `stop()`/`wakeup()` clear `_chime_rearm_pending` when
they invalidate the failure token; `_run_failure_step` always owns the rearm
(done mark + watchdog cancel first, then rearm) so the flag is never left True
with no owner even when a run is still active; `_fail_turn` no longer touches
`_pipeline_active` (LVA owns it); `start_thinking` joins the previous blink
thread before starting a new one and the LED ends off. New tests cover each;
`_tts_finished` keeps its original pending-chime gate, so a chime-time
playback end does not rearm; the failure step rearms exactly once. Existing
watchdog tests pass unchanged in assertions (the newer-run test now
simulates the ended run by clearing `_pipeline_active`, since RUN_END owns it).

## Slice 2 — SaySo retry window, dicts, clarification answers, test clock

Scope: `custom_components/sayso/conversation.py`,
`custom_components/sayso/const.py`, `tests/test_retry_listen.py`,
`tests/test_grounding_flow.py`.

1. Retry window keyed by `conversation_id` eats a fresh wake's retry because
   HA reuses the id across wakes for ~5 min. A failing turn continues unless
   it is the immediate follow-up to the previous failure. Preferred: a real HA
   signal that the turn came from a continued conversation (check HA 2026.8.3
   source in `~/.cache/sayso-venvs/ha-2026.11`, read-only). If none exists,
   bound the window by HA's follow-up listen (no-speech timeout + reply), so an
   unanswered retry listen cannot reach a fresh wake's turn. Delegate reports
   which.
2. `_retry_windows` and `_held` grow without bound: drop expired entries on
   insert.
3. `_names_only` rejects "the shelf lamp in the living room" and drops the
   held call. Accept area names and filler/location words; if an answer still
   does not resolve, keep the held call rather than losing it.
4. `tests/test_retry_listen.py` patches global `time.monotonic`; patch the
   module's clock instead (`custom_components.sayso.conversation`).

Tests: fresh-wake failure after an unanswered retry listen gets its own retry;
retry-of-retry still closes the mic; expired entries pruned; the long answer
resolves to the Shelf lamp; existing assertions unchanged.

Status (slice 2): done. No per-turn "continued conversation" signal exists in
HA 2026.8.3 (`ConversationInput` in conversation/models.py:23-38 carries only
context/text/conversation_id/device_id/satellite_id; `PipelineConversationData`
in assist_pipeline/pipeline.py is per-pipeline-run and never reaches the
agent; the satellite reuses one conversation_id across wakes). So the window
is bounded instead: `RETRY_WINDOW_TTL` is now 17.0 s = HA's
`VoiceCommandSegmenter.timeout_seconds` (assist_pipeline/vad.py:85, the
segmenter pipeline STT uses at pipeline.py:955) + 2 s margin, measured from
when the failing result is returned, so an unanswered retry listen cannot
reach a fresh wake's turn. `_retry_windows` and `_held` prune expired entries
on insert (`_prune`). `_names_only` now accepts the option's area name and
location filler words, so "the shelf lamp in the living room" resolves to the
Shelf lamp; an answer that still does not resolve keeps the held call when it
names an option, and a full new command that names an option still runs fresh
(the held entry is popped on the fresh path). `tests/test_retry_listen.py`
now swaps `custom_components.sayso.conversation.time` for a stub instead of
patching the global `time` module.

## Verification (each slice)

- `ruff check .`, `ruff format --check .` (no explicit paths)
- Slice 1: `pytest -q satellite/sayso -p no:homeassistant`
- Slice 2: `pytest tests evals/tests --ignore=tests/test_realistic_v3.py`
- No comments/docstrings; diff inside scope; one commit per slice, normal push.
- Live (user, after deploy): stop word during a failure chime, then Koda still
  works; failure + silence + new Koda failure gets a retry.
