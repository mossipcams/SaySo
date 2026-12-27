# Grounding check: score it in the evals, then stop it blocking the only device

## Problem

The live path runs `drop_unspoken_area`, `resolve_names`, then `is_grounded` on
every call. The eval runner runs only `resolve_names`, so promotion scores do
not show what the check blocks. The check also blocks correct calls when the
user says only the device type and that word is not in the device's name.

## Constraints

- Change 1 lands before change 2, so change 2 has a before and after.
- Change 2 only loosens. Nothing that passes today may become blocked.
- Homes with two or more matching devices behave exactly as today.
- No edits to cases, golds, `scorer.py`, or existing tests.
- Do not open the outside benchmark or derive words, rules or tests from it.
- Do not extend `NOUN` or `GENERIC`: `support()` removes those words from the
  utterance, so new entries can block calls that pass today.
- No comments or docstrings in `.py` files.

## Change 1: one shared function

Files: `custom_components/sayso/name_resolver.py`,
`custom_components/sayso/conversation.py`, `evals/runner.py`,
`evals/tests/test_runner_grounding.py` (new).

- Move the live sequence (drop unspoken area, resolve names, ask, ground each
  call, clarify) into one function that both callers use. It returns either the
  calls to run or the speech to say. Live tracing, history, held-call and retry
  behaviour stay as they are.
- In the runner, a blocked call scores as the spoken clarification with no
  calls, as the resolver's `ask` does now. This includes calls with only an
  `area`, which the runner's early return skips today.
- `raw_results` stays the pre-check result.
- Satellite area: make the runner's `GroundingHome` match what live passes for
  the same home. Recount blocked golds with `satellite_area` alone and with the
  `sayso_entity_area` fallback, and report both.
- Test: replace the shared function's grounding step with one that blocks
  everything and assert that the eval result changes. The test must fail if the
  runner stops calling the shared function.

## Change 2: allow the only device

Files: `custom_components/sayso/grounding.py`,
`custom_components/sayso/conversation.py` (fills `device_class`),
`evals/runner.py` (passes `device_class` when a home has it),
`tests/test_grounding_sole_device.py` (new).

`is_grounded` becomes today's result `or` a new sole-device rule, so it can only
loosen. The rule applies only when the call's `name` matches exactly one exposed
entity. It allows the call when all of these hold.

1. **Only one.** The target is the only entity of its domain in scope, not
   counting the satellite's own device. The target may not be the satellite.
   - A room was said and the target has an area: scope is that room, and the
     target must be in it.
   - No room was said, or the target has no area: scope is the home.
   - Vacuums and lawn mowers: scope is always the home, because the room said
     is where to clean.
   - Another controllable entity in scope whose label contains the spoken type
     word also counts as a match. Example: a switch named "Porch Light" when the
     user says "light".
2. **Type.** The user said a word for the target's type, or said no type word at
   all and the tool works on only that domain. Reuse `_TOOL_DOMAIN` if it fits.
   - If type words were said and none fits the target, block.
   - In a run of adjacent type words, only the last counts: "fan light" is a
     light.
   - With no type word, block if the user said the full label of another exposed
     entity. Example: "pause the Roomba" with a media tool.
3. **Kind.** A type word can carry device classes. "Garage door" and "gate" do
   not fit a blind, "blinds" do not fit a garage door, and "TV" does not fit a
   media player whose class is speaker. Add `device_class: str | None = None` to
   `GroundingEntity`. A cover with no known class is judged by its own name, and
   if that does not settle it, behaves as today.

### Locks, garage doors and gates stay strict

- Lock: only the locking action can use the new rule. Unlocking, opening and
  toggling keep today's check.
- Garage door, gate or door cover: only closing can use the new rule. Opening,
  toggling and setting a position keep today's check.
- Locks and covers always need the type word. The tool alone is not enough.

Reason: a wrong unlock or open is a security problem, and the cost of staying
strict is one spoken question. List the permitted actions, so an unknown action
stays strict.

### Type words

Ordinary usage, in a new table separate from `NOUN`, covering every controllable
domain Home Assistant exposes: light, switch, fan, lock, cover, vacuum, climate,
media_player, valve, humidifier, water_heater, lawn_mower, scene, and any other
domain the pinned tool catalog can act on.

### Known limit

"Turn on the porch light" in a home whose only light is "Kitchen Pendant" is
allowed when "porch" is not an area of the home. The approved rule permits this.
Report it; do not add a rule for it.

## Verification

- `scripts/check`.
- Blocked golds in the promotion suite by category: after change 1, and again
  after change 2.
- Property tests over every controllable domain, with names that contain the
  type word, names that do not, and brand-style names. One device: allowed. Two
  devices: same result as today's check. Any call today's check passes still
  passes.
- Tests for: wrong kind, wrong room, satellite device, unlock, garage opening,
  two matching devices across domains.
- v26 promotion scores: raw, check on before change 2, check on after. Reuse one
  set of saved model outputs for all three, so model noise is not a factor.

## Delivery

Commit change 1 and change 2 separately and open one PR. The PR says promotion
scores from before change 1 are not comparable with scores after it, and that
the ajax-optimization champion needs rescoring when that repo picks up the new
version. No merge, release or live Home Assistant change without Matt.
