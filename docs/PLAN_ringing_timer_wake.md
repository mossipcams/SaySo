# Let the wake word silence a ringing timer

## Problem

When a timer ends, Home Assistant drops it from its timer list and the
satellite rings on its own. "Stop the timer" then cancels nothing, and the
alarm keeps playing over the command. Upstream LVA ends the ringing as soon as
the wake word starts a conversation (`_begin_conversation`). The SaySo
`wakeup` override replaces that path and never ends the ringing.

## Change

- `satellite/sayso/events.py`: `wakeup` calls
  `state.timer_alarm.stop_ringing(report_idle=False)` where upstream does, right
  after ducking. A wake that is ignored (muted, a turn already running, a reply
  still playing) leaves the alarm alone, as upstream does.
- `satellite/sayso/test_ringing_timer.py` (new).

## Not in scope

- The built-in stop word, its model and its threshold.
- Prompts, models and Home Assistant tools.

## Verification

- `scripts/check`.
- The new test fails without the change.
- On the satellite: let a short timer ring and say the wake word.
