# Plan: #219 volume reply, #224 text-turn grounding, thinking LED

Three independent slices, dispatched one at a time through the model router
(each ≤ 4 files). No commits or PR unless asked.

## Slice 1 — #219 absolute volume reply says "Done."

Cause: HA's `HassSetVolume` slot schema ends with `lambda val: val / 100`
(HA `components/media_player/intent.py:126`), so `_executed_args`
(`conversation.py:300`) hands `0.26` to `_set_volume`
(`success_speech.py:111`), which requires an int.

Scope:
- `custom_components/sayso/success_speech.py`
- `tests/test_success_speech.py`

Fix: `_set_volume` maps a normalized float in `0 <= level <= 1` back to an
integer percent (`round(level * 100)`); ints keep working. Bools rejected.

Tests (added, none weakened): the HassSetVolume stub uses HA's real slot
composition `All(Coerce(int), Range(0, 100), lambda v: v / 100)`; 26 →
`Volume at 26.`, 0 → `Volume at 0.`, 100 → `Volume at 100.`.

## Slice 2 — #224 text turns skip name grounding

Cause: the grounding block (`drop_unspoken_area`, `resolve_names`,
`is_grounded`/`clarify`) is gated by `_is_voice_turn(...)` at
`conversation.py:635`.

Scope:
- `custom_components/sayso/conversation.py`
- `tests/test_grounding_flow.py` and/or `tests/test_name_resolver_flow.py`

Fix: run the block on text turns too. On text turns a mismatch or shared
alias fails closed with the clarification/refusal text and no tool runs.
Held-call follow-up behavior on voice turns is unchanged; text turns may also
hold the call (same conversation id answers work for text clients) unless that
breaks existing tests — delegate decides and reports.

Tests: text turn whose call names a device the utterance does not mention
does not execute and returns a clarification; text turn with two same-named
exposed entities asks; existing voice tests unchanged.

## Slice 3 — blink the satellite LED while the model is thinking

Existing: `satellite/sayso/wake_led.py` flashes the eMeet mute LED twice on
wake (`events.py:237`).

Behavior:
- Start blinking when STT ends with a non-empty transcript (`events.py`
  `event_stt_end` branch — the intent/model stage begins).
- Stop on `VOICE_ASSISTANT_INTENT_END` (command finished), on
  `VOICE_ASSISTANT_ERROR`, on empty-transcript failure, Koda-check reject,
  `_tts_finished`, and `stop()`. LED ends off.
- Safety cap: blinking stops by itself after 30 s if no stop event arrives.
- Best effort: no LED device → no-op; OSError → debug log, never raises.

Scope:
- `satellite/sayso/wake_led.py`
- `satellite/sayso/events.py`
- `satellite/sayso/test_events.py` (or a new `satellite/sayso/test_wake_led.py`)

Tests: start/stop toggles a stop event and writes LED off; stop without start
is a no-op; cap ends blinking; event handler starts on non-empty STT end and
stops on INTENT_END and ERROR (stub `wake_led`).

## Verification (each slice)

- `ruff check .` and `ruff format --check .`
- Slices 1–2: `pytest tests evals/tests --ignore=tests/test_realistic_v3.py`
- Slice 3: `pytest -q satellite/sayso -p no:homeassistant`
- No comments or docstrings added; diff stays inside scope.
- Slice 3 needs a hardware check on the Pi after deploy (not done by the
  delegate; deploy is a separate step).
