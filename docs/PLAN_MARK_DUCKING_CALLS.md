# Plan: mark ducking calls so automations can recognise them

## Goal

A Home Assistant automation can tell from a media player's state change that
SaySo ducked it or restored it. Today `MediaDucker._async_send` passes no
context, so a duck looks like any other context-free service call.

## Contract

- Every duck call uses a new `Context` whose id contains `:sayso:duck:`.
- Every restore call uses a new `Context` whose id contains `:sayso:rest:`.
- Id layout, exactly 26 characters: `ulid_now()[:10]` + 12-character tag +
  4-digit counter (`count % 10000`, zero padded). Unique per call.
- `parent_id` is the id of the satellite event's context when a satellite event
  caused the call, otherwise `None` (timeout, teardown, Home Assistant stop).
- `user_id` is `None`.
- Voice commands are not touched: they run through the HA LLM tool call site
  with the conversation context, never through `MediaDucker`.

## Facts checked in HA 2026.8.3 and ulid-transform 2.2.9

- `services.async_call` puts the given context on the `call_service` event and
  on the target entity, which writes it to its next states.
- An entity keeps that context for 5 seconds, hence separate duck and restore
  marks.
- The recorder stores `ulid_to_bytes_or_none(context.id)`. That decoder rejects
  only a wrong length or non-ASCII text, so these ids are accepted. `:` and `u`
  are outside the ULID alphabet and decode lossily: `01MAHWX974:sayso:duck:0000`
  reads back as `01MAHWX974ZSAYS7ZDZCQZ0000`, and `:sayso:rest:` as
  `ZSAYS7ZRESZZ`. The counter survives, so 20,000 sample ids stay distinct.
  The mark is therefore readable on live events and states, not as written in
  recorder history.

## Scope

- `custom_components/sayso/ducking.py`: build the context in `_async_send`, the
  one place that calls the service; pass it the tag and the parent id from
  `_async_duck`, `_async_duck_after_restore` and `_schedule_restores`.
- `tests/test_ducking.py`: new tests appended; existing tests unchanged.

No new entity, option, setting or module. No `ARCHITECTURE.md` change: ownership
and boundaries stay the same.

## Tests

- Real `hass` and a real `MediaPlayerEntity`: pause, volume and mute plans each
  put the duck mark, then the restore mark, on the `call_service` event and on
  the player's resulting state, with the satellite event's context id as parent
  and no user.
- Restores from timeout, teardown and HA stop carry the restore mark and no
  parent.
- A duck that waited on a pending restore carries the duck mark and the parent.
- Two consecutive ducks have different ids; every id is 26 characters.
- A direct `media_player.media_pause` call with its own context carries neither
  mark on the player's state, including right after a duck and restore.
- With the real recorder running, duck and restore states are stored without a
  warning or error, and the stored ids are the lossy forms above.

## Verification

- `pytest tests/test_ducking.py`
- `scripts/check`

## Release

Open a PR. Merging, releasing and restarting Home Assistant wait for Matt.
