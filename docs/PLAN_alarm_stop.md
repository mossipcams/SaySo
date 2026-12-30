# Plan: stop a ringing timer with "Koda, stop the timer"

## Problem

On 2026-12-29 a timer alarm rang from 6:07:02 to 6:08:45 PM CT through nine
wakes and every spoken attempt to stop it.

## Cause

- LVA v2.2.1 stops a ringing timer on wake in `_begin_conversation`
  (`pipeline/standard.py:556`). `satellite/sayso/events.py` replaces `wakeup`
  and never reaches that call. LVA v1 used `_timer_finished = False`; commit
  956865b removed those writes without adding the new call.
- The finished timer no longer exists in Home Assistant, so a cancel command
  has nothing to cancel ("No timer was running.").
- LVA's own "stop" word scored 0.03 to 0.28 on the five commands recorded
  during the alarm, against a cutoff of 0.5.

## Behaviour (user, 2026-12-29)

The wake word alone does not stop the alarm. The wake word followed by "stop
the timer", "shut up" and similar does.

| Moment | Alarm |
|---|---|
| Wake accepted | silent while the turn runs, still ringing |
| Transcript is a stop phrase | stopped; the run is aborted, so there is no reply |
| Any other transcript, an error, silence or a rejected wake | audible again when the turn ends |

## Change

- `satellite/sayso/alarm_stop.py` (new): `is_alarm_stop(text, timer_names)`.
  Lowercase, delete apostrophes (straight and curly), turn other punctuation
  into spaces, split into words. True when every word is in a
  fixed allowed set (plus the words of the ringing timers' names) and at least
  one is a trigger.
  - Triggers: stop, cancel, end, quiet, silence, shut, shush, hush, enough,
    dismiss, kill, off, timer, timers, alarm, alarms.
  - Other allowed words: koda, coda, dakota, cola, hey, ok, okay, please, now,
    the, that, thats, this, it, its, my, all, be, in, turn, up, going,
    running, ringing, beeping, currently, already, right, sound, noise.
  - `in` and a bare "the timer" are there because "end the timer" was heard
    that way three times.
- `satellite/sayso/events.py`
  - Wrap `duck` on both pipelines. For the `conversation` owner only, also call
    `state.alarm_player.duck("conversation", factor=0.0)`. Always, so an alarm
    that starts during a turn waits for its end. `unduck` needs no wrapper:
    LVA's own already releases the alarm player.
  - On `STT_END`, if `state.timer_alarm.ringing` and the transcript is a stop
    phrase: finish the capture with the transcript, call
    `state.timer_alarm.stop_ringing(report_idle=False)`, then LVA's original
    `stop_listening`, which aborts the run. Finish the trace, turn the ring
    off, rearm the wake word. No thinking light and no chime.
  - Every path that ends a turn must reach `unduck`, or the alarm would stay
    silent. LVA does this in `_tts_finished` and `stop_listening`, and keeps
    the duck when a follow-up question comes next, so add nothing there. Add
    it to the muted or inactive return in `_open_microphone` and to
    `_fail_turn`.
- `ARCHITECTURE.md`: the satellite may silence its own ringing timer by
  matching Home Assistant's transcript against a fixed word list. It still does
  no language understanding and runs no Home Assistant action.
- `docs/PLAN_lva_v2.md` section 6.3: correct the claim that `standard.py` has
  no `stop_ringing` call.

## Verification

- Tests first, shown failing, then passing: all eight distinct transcripts from
  the incident stop the alarm ("Stop. Cancel.", "Stop the timer.", "In the
  timer.", "the timer.", "Coda, in the timer.", "Coda, stop the timer that's
  running.", "Stop the timer that's running currently.", "Shut off the timer
  that's going off."); "shut up" and "Koda, shut up" do; "turn off the
  living room TV", "set a three minute timer", "stop the music", "how long is
  left on the timer", "is the timer running" and "cancel the egg timer" (egg not ringing) do not.
- Alarm silent after wake, audible again after each kind of turn end.
- `pytest -q -p no:homeassistant satellite/sayso`, then `scripts/check`.
- On the Pi: a short timer, then "Koda, stop the timer"; the "Timer ringing"
  switch in Home Assistant must go off with no spoken reply.
