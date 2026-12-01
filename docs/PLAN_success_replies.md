# Plan: deterministic spoken success replies on voice turns

Status: shipped in PR #216 (branch `ajax/spoken-success-replies`, base `7fac0bb`). Plan written 2026-12-01. Code: `custom_components/sayso/success_speech.py`, `custom_components/sayso/conversation.py`. Tests: `tests/test_success_speech.py`. Deviations from the plan text are listed under Implementation notes, and the review fixes applied before merge are listed there too.

## Goal

When Home Assistant reports that a single executed tool call succeeded on a voice turn, SaySo speaks a reply built in code from the executed call's arguments and HA's result. Today the spoken text is "Done." for action tools, and the model's own text after the tool result for query tools (only HassTimerStatus among HA intents).

## Findings from the code (current main tree)

### conversation.py

- `_Turn.execute` at `custom_components/sayso/conversation.py:247-287`. It awaits `async_wait_for_restores`, builds one `AssistantContent` with a `ToolInput` per validated call (`tool_name=tool_map[call.name].name`), then iterates `chat_log.async_add_assistant_content(content)`. Per result it calls `tool_result_data(result)` and `tool_result_failed(result)`. It tracks `batch_failed`, `ha_error`, `ha_error_text` and `resolved_target` (`first_target(data)`), and returns the 4-tuple `(batch_failed, ha_error, ha_error_text, results)`. Results arrive one per tool call. Each carries `tool_call_id` (`ToolResultContent` in HA `components/conversation/chat_log.py:303-310`).
- `_is_voice_turn` at `conversation.py:293-294`: `bool(satellite_id or device_id)`.
- Tool loop: `_async_run_tool_calls` starts at `conversation.py:535`.
  - Grounding and clarify for voice turns: `:625-655`.
  - `execute` call: `:661-663`.
  - Failure branch: `:667-679`. It returns `boundary_failure(TOOL_EXECUTION_FAILED, ..., speech=execution_failure_speech(...))`.
  - Success: `tools_executed = True`, then the voice branch (`:685-694`), then the single-action shortcut `if len(validated) == 1 and _is_action_tool(tool_map[validated[0][0].name]): return turn.text("Done.")`. This applies to voice and non-voice turns, and it already skips the second model generation for single action tools.
  - Otherwise `phase = FOLLOW_UP` and `turn.complete(turn.messages, tools=...)`, then either another iteration or `return turn.text(follow_up.content)`.
- `execution_failure_speech` (further down in `conversation.py`) is the pattern to mirror. It returns `ERROR_NO_TIMERS` for `TimerNotFoundError` on timer intents with no name. Tool names are matched by suffix: `tool_name = call.name.rsplit("__", 1)[-1]`. Multi-call batches get `ERROR_ACTION_FAILED`.
- `_Turn.text` adds assistant content without tools and returns the result. That is the right way to return a templated reply.
- `_is_action_tool`: `llm.ActionTool`/`llm.IntentTool` and not `_is_query_tool`. `_is_query_tool` in `custom_components/sayso/schema.py` returns True only for `intent.INTENT_TIMER_STATUS` among IntentTools.
- Constants live in `custom_components/sayso/const.py` (`ERROR_*`, `DOMAIN_PLURALS`).

### boundary.py helpers

- `validate_arguments` (`custom_components/sayso/boundary.py`) stores `dict(tool_call.arguments)` for each validated call. This is the model's raw arguments. The normalized output of `tool.parameters(...)` is computed in `schema.py` for validation and then discarded, so the raw values (for example `'30'` or `40.0`) are what reaches `execute` and the success branch.
- `tool_result_failed` (`boundary.py`): `result.error` or `is_tool_execution_failure(result.data)`.
- `first_target(tool_result)` (`boundary.py`) reads `data["data"]["success"]`, so `data` is the whole intent response dict.
- `tool_result_data(content)` (`boundary.py`) returns `content.result.data`, or `content.tool_result` for the deprecated shape. Reused.

### Live tool names

- HA exposes namespaced names such as `intent__HassStartTimer` and `media_player__HassSetVolume`. Use the suffix after the last `__`, as `execution_failure_speech` does. `media_player__HassSetVolumeRelative` must not match `HassSetVolume`, and the exact suffix comparison already handles that.

### What HA 2026.11.1 returns

Pinned by `pyproject.toml` (`homeassistant>=2026.8.3`). Checked against the HA 2026.11 package in the local HA venv (`~/.cache/sayso-venvs/ha-2026.11`, `const.py` MINOR_VERSION 11, dist-info 2026.11.1).

- Result shape. `llm.IntentTool.async_call` returns `ToolResult(data=IntentResponseDict(intent_response))` (`helpers/llm.py`). `IntentResponseDict` is `IntentResponse.as_dict()` minus `language` and `card`. `as_dict` (`helpers/intent.py`) produces:
  - `speech`, `response_type`, `reprompt` if set,
  - `speech_slots` if set (top level),
  - `data: {"success": [...], "failed": [...]}`, where each target is `{name, type, id}`. For errors it is `data: {"code": ...}`.
- `HassStartTimer` (`components/intent/timers.py`). Arguments: `hours`, `minutes`, `seconds` (each `cv.positive_int`), optional `name`, optional `conversation_command`. The handler returns `create_response()` with no speech slots and no success targets. So `data["success"]` is `[]`. The action is confirmed by the absence of an error. The start response carries no timer id or duration.
- `HassCancelTimer` (`timers.py`). Arguments: `start_hours`/`start_minutes`/`start_seconds`, optional `name`, `area`. Empty success targets. Unnamed cancel with nothing running gives `TimerNotFoundError`.
- `HassTimerStatus` (`timers.py`). Arguments: `start_*`, optional `name`, `area`. It calls `response.async_set_speech_slots({"timers": statuses})`. Each status has `id`, `name` (empty string if unnamed), `is_active`, `hours_left`, `minutes_left`, `seconds_left`, `total_seconds_left` (exact), and rounded fields. Timer status therefore appears at top level as `data["speech_slots"]["timers"]`, with `data["success"] == []`. Use `total_seconds_left` for exact wording. An empty match raises `TimerNotFoundError`.
- `HassSetVolume` (`components/media_player/intent.py`, `ServiceIntentHandler`). The slot is `volume_level` (`media_player/const.py`). It is `Coerce(int)`, `Range(0, 100)`. Target success entries are `{name, type: entity, id}` from the matched media player. The value is an integer 0-100 once normalized.
- `HassLightSet` (`components/light/intent.py`, `ServiceIntentHandler`). Optional slots `color`, `temperature`, `brightness` (`Coerce(int)`, `Range(0, 100)`). Brightness is a percentage. Success targets are the matched lights.
- `HassClimateSetTemperature` (`components/climate/const.py`, handler `components/climate/intent.py`). Argument `temperature` is `Coerce(float)`, required. The handler returns one success target `{name, type: entity, id}`.
- Argument normalization. SaySo validation runs `tool.parameters(arguments)` (`schema.py`, `validate_tool_arguments`), which coerces `volume_level`, `temperature` and the timer components. Its output is discarded, so the success branch re-applies the same schema (see Implementation notes, fix 1). HA's own intent layer also validates slots against the intent schema before execution. `volume_step.py` handles only `HassSetVolumeRelative` (fallback handler). The absolute path is unchanged.

### Evals and tests

- `evals/scorer.py` does not compare reply text for action or status expectations. `classify` grades tool calls for ACTION and STATUS. Text matters only for CLARIFICATION (`_names_every_candidate`, needs a `?` and the candidate names) and REFUSAL (`is_refusal`). `"Done."` is not an eval expectation. No file under `evals/cases` or `evals/suites` contains "Done".
- `evals/runner.py` calls the model adapter directly. It never runs `_Turn.execute`, so spoken success text is outside the eval path. A change to success speech cannot change eval numbers.
- Existing `tests/` assertions on `"Done."`:
  - `tests/test_grounding_flow.py`. Tool: HassTurnOn.
  - `tests/test_conversation.py`. Tool: HassTurnOn/Off (correction test uses HassTurnOn).
  - `tests/test_area_arg_drop.py`. Tool: HassTurnOn.
  - `tests/test_tool_result_error.py`. Tool: HassTurnOn.
  - `tests/test_schema_identity.py`. Tool: HassTurnOn.
  - `tests/test_tracing.py`, `tests/test_client.py`, `tests/test_inference.py` assert model text "Done.", not success speech.
  - `tests/test_live_command_smoke.py` has its own `"Timer started."` fixture, which does not touch conversation.py.
  - None of these use a timer, volume, climate or light-set tool with a success assertion. The plan keeps HassTurnOn/Off as "Done.", so no existing assertion should break.
- Test layout. There are no `custom_components/sayso/test_*.py` files, and pytest `testpaths` are `tests`, `evals/tests`, `satellite/sayso` (`pyproject.toml`). A colocated file would not run in the CI gate. AGENTS.md says to extend `tests/`. This plan therefore uses `tests/test_success_speech.py`. Flagged as a deviation for the maintainer.

### Skipping the second model generation

Feasible, and mostly already in place.
- Single action tools already return before the follow-up on voice and non-voice turns. That covers HassStartTimer, HassCancelTimer, HassClimateSetTemperature, HassSetVolume, HassLightSet and all the on/off intents. So the handoff's "possible latency win" is already realised for those.
- The only query intent with a second generation is HassTimerStatus. A voice-only branch that returns a templated timer reply before `phase = FOLLOW_UP` skips that generation. It needs no protocol change, because `turn.text` already appends assistant content without tools.
- Latency should be measured with the existing trace spans before and after, not assumed.

## Scope

In:
- New pure module `custom_components/sayso/success_speech.py` with `success_speech(...)` and a duration formatter. No HA imports, so it is unit-testable.
- `custom_components/sayso/conversation.py`: collect per-call results from `execute`, branch at the success point, and pass the executed arguments normalized by the tool's schema.
- New test file `tests/test_success_speech.py`.

Out:
- `execution_failure_speech`, `boundary_failure`, validation, grounding, clarify, held calls, area drop, correction retries. None of these change.
- Multi-call batches (keep today's behaviour).
- Non-voice turns (keep today's behaviour).
- Training labels or the ajax-optimization repo.
- Eval cases, scorer, runner, or `evals/generate_realistic.py`.
- Any change to existing test assertions. None are edited.
- ARCHITECTURE.md (ownership and invariants do not change; the HA result remains the source of truth).
- Commit, push, PR (only when the maintainer asks).

## Files to touch

| File | Change | Current refs |
|---|---|---|
| `custom_components/sayso/success_speech.py` | New. `success_speech(suffix, args, data) -> str \| None` plus `_duration(...)` helpers. Review fixes: paused timer and temperature rounding. | n/a |
| `custom_components/sayso/conversation.py` | `execute` returns the per-call data list alongside the existing values. Success branch: voice-only, single call, `success_speech` non-None returns `turn.text(speech)`, with arguments normalized through the tool schema. Otherwise current behaviour. | `execute` `:247-287`; success branch `:685-694`; `_is_voice_turn` `:293` |
| `tests/test_success_speech.py` | New. Pure unit cases plus `SaySoConversationEntity` flow cases modelled on `tests/test_tool_result_error.py`. | n/a |
| `docs/PLAN_success_replies.md` | This file. | n/a |

No change to `const.py`, `boundary.py`, `schema.py`, `tracing.py`, `evals/`, or existing tests.

## Reply table

Suffix = HA intent name after the last `__`. Fallback = what happens when `success_speech` returns None.

| Suffix | Voice reply | Source | Fallback (None) |
|---|---|---|---|
| HassTurnOn, HassTurnOff | `Done.` | none | n/a (action, `Done.`) |
| HassMediaPause, HassMediaUnpause, HassMediaNext, HassMediaPrevious | `Done.` | none | `Done.` |
| HassFanSetSpeed, HassSetVolumeRelative, relative brightness | `Done.` | none | `Done.` |
| HassCancelTimer, HassCancelAllTimers | `Done.` (the maintainer's label choice) | none | `Done.` |
| HassStartTimer, named | `{Name} timer set for {duration}.` | args `name`, `hours`, `minutes`, `seconds` | `Done.` |
| HassStartTimer, unnamed | `Timer set for {duration}.` | args `hours`, `minutes`, `seconds` | `Done.` |
| HassTimerStatus, one timer, named, active | `The {name} timer has {duration} left.` | `speech_slots.timers[0]` `name`, `total_seconds_left` | follow-up model call (today) |
| HassTimerStatus, one timer, unnamed, active | `{Duration} left.` | `speech_slots.timers[0]` `total_seconds_left` | follow-up model call (today) |
| HassTimerStatus, one timer, paused (`is_active` false) | none | `speech_slots.timers[0]` `is_active` | follow-up model call (today) |
| HassClimateSetTemperature | `Set to {temp}.` | args `temperature` (rounded to one decimal); require `data.success` non-empty and `data.failed` empty | `Done.` |
| HassSetVolume (absolute) | `Volume at {n}.` | args `volume_level` (int 0-100); require success non-empty and failed empty | `Done.` |
| HassLightSet, brightness only | `Brightness at {n} percent.` | args `brightness` (int 0-100); only when `color` and `temperature` are absent; require success non-empty and failed empty | `Done.` |

Notes on the table:
- Start-timer wording is `set for`, not the handoff's `started` alternative. Plan default, see open questions.
- Timer status is the only row that changes the call path. With a single active timer it returns before the follow-up model call on voice turns.
- A start with `conversation_command` (delayed command) returns None, so it keeps `Done.`.
- Status with zero or several timers returns None, so it keeps today's follow-up. Multi-timer wording is out of scope.
- A paused timer (`is_active` false) returns None, so it keeps today's follow-up. The wording for paused timers is out of scope.
- Temperature with no unit, per the handoff: `Set to 72.` Plan default.
- Name in replies comes from HA's result (status `name`) or from the executed args (start). It is not model text.

## Formatting rules (`_duration`)

- Units: `hour`/`hours`, `minute`/`minutes`, `second`/`seconds`. Singular only for exactly 1. Examples: `1 minute`, `15 minutes`, `1 second`.
- Zero components are dropped: `5 minutes`, never `5 minutes and 0 seconds`.
- Join: one part as is; two parts as `A and B`; three as `A, B and C`. Only start-timer args can produce three parts.
- Start-timer duration: use the given `hours`/`minutes`/`seconds` as they are. No rounding. A start with all components zero returns None.
- Timer status, under one hour (`total < 3600`): minutes and seconds, zeros dropped. Examples: `6 minutes and 5 seconds`, `5 minutes`, `45 seconds`.
- Timer status, one hour or more: round to the nearest minute (half up on seconds). Drop seconds. If rounding carries 60 minutes into an hour, carry it. Examples: `1 hour and 5 minutes`, `2 hours`. Hours are never split into minutes past `1 hour and 0 minutes`.
- Timer status with `total_seconds_left == 0` returns None (keeps today's follow-up). A finished timer is not announced by this path.
- Numbers are digits, since TTS reads them correctly.
- Temperature: the value is rounded with `round(value, 1)` (Python semantics: round-half-even on the binary float, so `21.95` rounds to `21.9` because the float is slightly below 21.95, while `21.96` gives `22.0`). A rounded value with no fractional part renders as an int (`72.04` gives `72`, `72.0` gives `72`). Otherwise it renders with one decimal (`72.5` gives `72.5`, `72.06` gives `72.1`).
- Name capitalisation: upper-case the first character only; leave the rest as given. Start-timer names are capitalised because they open the sentence. Timer-status names are used as given ("The kitchen oven timer has ...").
- Trailing `timer` word: a name whose last space-separated word is `timer` (case-insensitive) drops that word before formatting, in both start and status replies. `pizza timer` gives `Pizza timer set for 15 minutes.` and `The Pizza timer has ...`, never `timer timer`. A name that is only `timer` is treated as unnamed. A `timer` that is not the last word is kept (`timer lamp` gives `Timer lamp timer set for ...`). Surrounding whitespace is stripped.

## Tool-name handling

- `suffix = call.name.rsplit("__", 1)[-1]`, the same expression as `execution_failure_speech`. It works for bare and namespaced names. No new mapping table.
- Compare suffixes exactly against string constants defined in `success_speech.py` (`START_TIMER`, `TIMER_STATUS`, `SET_TEMPERATURE`, `SET_VOLUME`, `LIGHT_SET`). The module has no HA imports so it stays unit-testable. The values equal the HA intent names (see Implementation notes).
- Do not use `tool_map[call.name].name` for the match. It is the HA name after namespacing and could differ from the constant. (Suffix match is what the failure path already trusts.)

## Call-site behaviour (summary)

Single call, voice turn:
1. Executed arguments are normalized through the tool's voluptuous schema (fix 1). If normalization raises, the raw arguments are used.
2. `success_speech(...)` returns text: return `turn.text(text)`. The follow-up model call is skipped. This applies to timer status too.
3. Returns None and the tool is an action tool: `turn.text("Done.")`, unchanged.
4. Returns None and the tool is not an action tool (only timer status with 0 or several timers, paused, or `total == 0`): follow-up as today.

Single call, non-voice turn: unchanged everywhere.

Multi-call batch: unchanged.

Failure path (`batch_failed`): unchanged. `execution_failure_speech` still runs first.

Clarify, held calls, grounding: unchanged.

## Verification steps

Before implementation (baseline):
1. Run the gate on the current tree and record results: `ruff check .`, `ruff format --check .`, `pytest tests evals/tests --ignore=tests/test_realistic_v3.py`, `pytest -q satellite/sayso`. Use the local HA 2026.11 venv if it is the one the tests use.

After implementation:
2. `pytest tests/test_success_speech.py -q` passes.
3. Run the gate unchanged. All assertions in `tests/` still pass with no edits to existing tests. `git diff -- tests/` shows only the new file and the stub changes in `tests/test_success_speech.py`.
4. `rg -n '^\s*#|"""' custom_components/sayso/success_speech.py` finds no comments or docstrings. Same check on the changed hunks of `conversation.py`.
5. `git status --short` shows only the intended new or changed files, plus the pre-existing untracked router files.

Test cases in `tests/test_success_speech.py`:
- Duration: singular and plural (`1 minute`, `15 minutes`, `1 hour`, `2 hours`), zero seconds dropped (`5 minutes`), three-part join (start with h/m/s), rounding at the hour boundary (`3570` seconds is `59 minutes and 30 seconds`, `3600` seconds is `1 hour`, `3930` seconds is `1 hour and 6 minutes`, `7200` seconds is `2 hours`), under-a-minute (`45 seconds`), `total == 0` returns None.
- Start timer: named and unnamed; `conversation_command` returns None; all-zero returns None.
- Timer status: named and unnamed single timer; paused single timer (None); zero timers (None); two timers (None); missing `speech_slots` (None).
- Climate: `Set to 72.` for `72` and `72.0`; `Set to 72.5.` for `72.5`; rounding cases `72.04` (`72`), `72.06` (`72.1`), `21.96` (`22`), `21.95` (`21.9`); empty `success` returns None.
- Volume: `Volume at 30.`; empty `success` returns None.
- Light: `Brightness at 40 percent.`; with `color` returns None.
- Cancel and on/off: return None (so the caller's action path gives `Done.`).
- Namespaced names: `intent__HassStartTimer` and `media_player__HassSetVolume` match; `media_player__HassSetVolumeRelative` returns None.
- Flow tests (modelled on `tests/test_tool_result_error.py`, using generic names such as "Test Lamp" and "Pizza timer"; no real device names, the repo is public):
  - Voice `HassStartTimer` returns the templated text.
  - Non-voice `HassStartTimer` still returns `Done.`.
  - Voice `HassTimerStatus` (one timer) returns the templated text and the model's follow-up `complete` is not called a second time.
  - Voice failure (`TimerNotFoundError` on an unnamed cancel) still returns `ERROR_NO_TIMERS`, unchanged.
  - Multi-call voice batch still goes through the existing path.
  - Fix 1 (model sends strings or floats): voice `HassStartTimer` with `minutes: "15"` gives the templated text; voice `HassSetVolume` with `volume_level: "30"` gives `Volume at 30.`; voice `HassLightSet` with `brightness: 40.0` gives `Brightness at 40 percent.`; voice `HassClimateSetTemperature` with `temperature: "72"` gives `Set to 72.`. Each skips the follow-up.

Optional, only when the maintainer asks: live voice check on the satellite with seed D (`SaySo-LFM-v16d-Q4_K_M.gguf`). Trace-span comparison of timer-status turns before and after, on the embedded engine.

Lint and format: the new module and test file pass `ruff check` and `ruff format --check`.

## Open questions for the maintainer (before shipping)

1. On/off device naming ("Kitchen lights off.") vs "Done.". Plan default: `Done.`.
2. Start wording: `Pizza timer set for 15 minutes.` (plan default) vs `Fifteen-minute timer started.`. The plan uses digits for numbers.
3. Temperature unit: `Set to 72.` (plan default, no unit) or `Set to 72 degrees.`.
4. Test location. The handoff asks for `custom_components/sayso/test_success_speech.py`. That file would not run in CI, and AGENTS.md says to extend `tests/`. Plan uses `tests/test_success_speech.py`.
5. Multi-timer status: plan keeps the follow-up. Confirm that is acceptable.
6. Absolute volume/brightness/temperature when HA returns success but also `failed` entries: plan falls back to `Done.`. Alternative is to treat it as a failure with `ERROR_ACTION_FAILED`. Confirm which.

## Risks

- Changing voice `HassStartTimer` from `Done.` to a sentence adds a few words of TTS. Expected acceptable, the maintainer's call.
- The timer status skip removes the model's second generation for that path. The model's text was previously free-form; the templated text is deterministic. Nothing else reads that text.
- `execute` return shape change touches one call site. No other callers were found in `custom_components/sayso`. Re-check with `rg -n "\.execute\(" custom_components tests` before editing.
- Namespacing: the suffix match mirrors the failure path, so a future HA intent name collision with a suffix would hit both paths together.

## Implementation notes

- `_Turn.execute` now returns `(batch_failed, ha_error, ha_error_text, results)`, where `results` holds the data of each tool result in order. The only call site is `_async_run_tool_calls`.
- The voice branch sits after the failure branch and before the existing single-action shortcut. It runs only when there is one validated call, one result, and `_is_voice_turn`. `success_speech` returning None falls through to the unchanged `Done.` or follow-up path.
- `success_speech.py` uses string literals for intent names rather than importing HA constants, so it has no HA imports. This is a deliberate deviation from the Tool-name handling suggestion.
- Verification gate for the review fixes was run in the local HA 2026.11 venv (`ruff check .`, `ruff format --check .`, `pytest tests evals/tests --ignore=tests/test_realistic_v3.py`, and `pytest -q satellite/sayso` with a pinned LVA checkout). The earlier baseline run used a clean venv that mirrors CI: `homeassistant==2026.8.3` (CI's `CURRENT_HA_VERSION`).
- Review fix 1 (coerced arguments). `validate_arguments` keeps the model's raw arguments, so `success_speech` previously saw `'30'`, `'15'`, `40.0` or `'72'` and fell back to `Done.`. The success branch now passes `_executed_args(tool_map[name], args)`, which runs the tool's voluptuous schema over the arguments and returns the coerced dict. If the schema raises `vol.Invalid`, the raw arguments are used. Validation and `boundary.py` are unchanged. Tests: string and float values in `tests/test_success_speech.py` (flow level).
- Review fix 2 (paused timer). `_timer_status` returns None when the single timer has `is_active` false, so a paused timer keeps the model follow-up. Test: `test_timer_status_paused_timer_returns_none`.
- Review fix 4 (temperature rounding). `_temperature` rounds with `round(value, 1)` first, then drops a trailing `.0`. Rules and examples are under Formatting rules. Tests: `test_climate_set_temperature_rounds_to_one_decimal`.
- Review fix 3 (this document). Personal names and home-directory paths removed; the status line and the argument-normalization claim are corrected.
