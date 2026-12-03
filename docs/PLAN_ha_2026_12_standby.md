# Plan: SaySo setup fails on HA 2026.12 (MediaPlayerState.STANDBY removed)

## Problem
HA 2026.12 removed `MediaPlayerState.STANDBY`. `custom_components/sayso/ducking.py`
references it in `INACTIVE_STATES` at import time, so `async_setup_entry` raises
`AttributeError` and the config entry lands in `setup_error`.

## Scope
- `custom_components/sayso/ducking.py`: drop `MediaPlayerState.STANDBY` from `INACTIVE_STATES`.
- Any other `STANDBY` references under `custom_components/`, `tests/`, `evals/`
  (found via `rg -n STANDBY`), handled the same way. Existing test assertions are not
  edited; if a test depends on STANDBY, stop and report.

## Out of scope
Commit, push, PR, release. Tool-list inspection and timer probe after the upgrade.

## Verification
- `rg -n "MediaPlayerState.STANDBY"` returns nothing.
- `ruff check .`
- `ruff format --check .`
- `pytest tests evals/tests --ignore=tests/test_realistic_v3.py`
- `pytest -q satellite/sayso`
