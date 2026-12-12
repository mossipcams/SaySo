# PLAN: SaySo reload hangs in unload_in_progress

## Problem

Live HA 2026.12.2, integration 1.24.0. On 2026-12-11 at about 9:31 PM CT an
options change (v16d to v20 with the compact prompt) left the entry stuck in
`unload_in_progress`. The conversation platform unloaded, because
`conversation.sayso_local` was not found, but `entry.runtime_data` was never
cleared, since diagnostics still reported loaded with v16d. The unload is
stuck after `async_unload_platforms`.

The main suspect is `async_teardown_vad_sensitivity` in
`custom_components/sayso/vad_sensitivity.py`. After `registry.async_remove` it
calls `await hass.async_block_till_done()`. That waits for every tracked
task in all of Home Assistant, so any long-lived task elsewhere blocks the
unload forever.

## Scope

- `custom_components/sayso/vad_sensitivity.py`: remove the hass-wide wait and
  keep entity removal correct (registry removal already removes the entity).
- New test file under `tests/` that proves teardown completes while an
  unrelated tracked task is still pending. Do not edit existing tests. If an
  existing test pins the old behaviour, stop and report.

Out of scope: the `compact_area` check at `inference.py:356` (separate issue)
and HA voice research (handled by the parent).

## Verification

- New test fails before the change and passes after it.
- `pytest tests/` passes in the local HA venv.
- `scripts/check` passes.
- Live: after an HA restart, changing an option reloads the entry to `loaded`.

## Slice 2: compact_area inference path (withdrawn)

Withdrawn. Inlining tools before the area block for `compact_area` is
intentional (PR #253). `tests/test_inference.py` (TestCompactAreaPrefix) and
`evals/runner.py` / `evals/tests/test_compact_area_prompt_eval.py` pin it for
the prefix-cache split, so runtime and evals already agree.

## Slice 3: PR

A delegate runs `scripts/check`, commits slice 1 together with this plan,
pushes `ajax/broken`, and opens the PR.
