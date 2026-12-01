# Plan: code speaks after successful action batches (option C)

Status: implemented (uncommitted, 2026-12-01). Written 2026-12-01 on branch `ajax/spoken-success-replies` at `758898e` (PR #216 = `d3e6cb5` + `758898e`). Source: `evals/results/success_separation_report.md`, option C, approved by the maintainer. This plan supersedes the non-voice and multi-call "out of scope" rules in `docs/PLAN_success_replies.md` (lines 84-85, 159-161). That file is not edited here.

## Implementation status and deviations

Implemented in `conversation.py` (routing 4.1, payload rule 4.2, `_is_action_tool` unchanged 4.3, `Done.` for multi-call 4.4) and `success_speech.py` (timer wording 4.5). Routing applies to voice and text. The 12 approved test edits in section 7 are applied, and the section 6 tests are added, including the real-HA `HassTurnOn` check. Real HA does not set plain speech for `HassTurnOn`, so the speech-based payload check stays.

Deviations and open items:

- **D-paused (resolved 2026-12-01).** T3 and T4 are implemented per maintainer approval. `_timer_sentence` now renders paused items: a named paused single timer gives `The <name> timer is paused with N left.`, an unnamed single gives `The timer is paused with N left.`, and a paused item in a several-timers readback uses the same wording, with `A timer is paused with N left.` when unnamed. `test_timer_status_paused_timer_returns_none` was renamed to `test_timer_status_paused_named_single_timer_says_paused`, because its old name asserted None. Its body now asserts the T3 wording. Name casing follows the HA name as given, as T1 does, so the result is `The Pizza timer is paused with 5 minutes left.`. Unit tests added: unnamed single paused and several timers with one paused.
- **D-unlisted-tests (resolved 2026-12-01).** The maintainer approved the `GetLiveContext` addition to `tests/test_conversation.py::test_model_turn_compiled_schema_and_fingerprint` and `tests/test_diagnostics.py::test_boundary_diagnostics_record_iteration_limit`. The first batch in each now includes a query tool, and the assertions are unchanged.
- **Row 5 capture.** `multiple_success` now captures the transcript through a patched `conversation.async_get_result_from_chat_log`, because the success path no longer calls the follow-up model.
- **Row 6.** The follow-up payload block (`follow_up_messages`) was removed, because under C there is no follow-up call. The assertion moved to one model call and `Done.`.
- **Rows 8-12.** `GetLiveContext` was added as a third call in the first batch, not swapped in for `HassTurnOff`/`HassTurnOn`. The `HassTurnOn` handle counts and state assertions stay the same.
- **Test names.** No test was renamed. `test_non_voice_start_timer_stays_done`, `test_voice_multi_timer_status_keeps_follow_up` and `test_voice_multi_call_batch_keeps_follow_up` keep their old names, although their assertions now expect the template or `Done.`. Renaming is a follow-up if the maintainer wants it.
- **Real HassStartTimer not tested.** Real `HassStartTimer` raises `TimersNotSupportedError` without a timer-capable device, so only the real `HassTurnOn` check is in the suite.
- **Multi-call timer status.** A multi-call batch containing `HassTimerStatus` goes to FOLLOW_UP, as decision 6 proposed.

## Decisions needing maintainer confirmation before implementation

1. **Timer readbacks are code-spoken, an explicit carve-out from the information-tool rule.** `HassTimerStatus` is a query tool (`schema.py:123-124`). Read literally, "information tools keep FOLLOW_UP" would send single timer readbacks to the model and kill the voice template. The report's option C says "code speaks after action success and timer readback", and the brief asks for timer status in code for all cases. This plan follows that. Confirm.
2. **Existing test assertions change.** Option C changes 12 existing assertions in `tests/test_success_speech.py`, `tests/test_conversation.py` and `tests/test_diagnostics.py` (table in section 7). The global CLAUDE.md says never modify `tests/` unless explicitly asked, and never weaken assertions. Nothing in this plan is implemented until those edits are approved. Where an edit is approved, coverage of the follow-up and iteration-limit paths is kept by switching the first batch to a query tool, not by deleting the test.
3. **Multi-call wording stays `Done.`.** No better deterministic multi-call wording is proposed (section 4.4).
4. **Timer wording table** (section 5) is marked needs maintainer confirmation.
5. **Script and intent_script payloads route to FOLLOW_UP**, as the brief specifies. An alternative is to speak the configured `intent_script` speech verbatim, since it is author-written text. Not recommended now; revisit later.
6. **Multi-call batches that contain a timer status go to FOLLOW_UP** (rule in section 4.1). Proposed, not decided.

## Goal

After a batch in which every call succeeded and no call is an information tool, SaySo code speaks and the FOLLOW_UP model generation is skipped. This applies to voice and text turns, single and multi-call. Failure paths are unchanged.

## Verified references (tree at 758898e)

Verified by reading the files in this session. Several refs in `docs/PLAN_success_replies.md` are stale and are corrected here.

| Item | Ref now | Old plan said |
|---|---|---|
| `_Turn.execute` | `conversation.py:249-291` | `:247-287` (stale) |
| `_Turn.text` | `conversation.py:154` | n/a |
| `_is_voice_turn` | `conversation.py:294-295` | `:293` (stale) |
| `_async_run_tool_calls` | `conversation.py:546` | `:535` (stale) |
| Grounding and clarify (voice only) | `conversation.py:633-664` | `:625-655` (stale) |
| Batch failure branch | `conversation.py:675-688` | `:667-679` (stale) |
| Success: `tools_executed`, `suppress_grounding` reset | `conversation.py:690-692` | n/a |
| Success: voice template branch (voice only today) | `conversation.py:693-705` | `:685-694` (stale) |
| Success: single-action shortcut | `conversation.py:706-707` | n/a |
| FOLLOW_UP model call and iteration limit | `conversation.py:709-734`; limit check `:718` | n/a |
| `execution_failure_speech` | `conversation.py:761-833` | n/a |
| Grounding import, `_is_query_tool` import | `conversation.py:79`; `success_speech` import `:85` | n/a |
| `_is_action_tool` | `conversation.py:874-878` | n/a |
| `_is_query_tool` | `schema.py:120-131` (IntentTool timer-status check `:123-124`) | n/a |
| `success_speech` dispatch and `TIMER_STATUS` | `success_speech.py:8`, `:16-30` | n/a |
| `_timer_status` | `success_speech.py:50-67` | n/a |
| `_targets_succeeded` | `success_speech.py:95-100` | n/a |
| `_remaining`, `_duration` | `success_speech.py:113-120`, `:123-137` | n/a |
| `is_tool_execution_failure`, `tool_result_failed`, `tool_result_data` | `boundary.py:155-156`, `:159-164`, `:178-181` | n/a |
| `ERROR_ACTION_FAILED`, `ERROR_NO_TIMERS`, `ERROR_NAME_NOT_FOUND` | `const.py:85`, `:90`, `:91` | n/a |

`ERROR_NO_TIMERS` is `"There are no timers running."` (`const.py:90`). It is on the error path and conflicts with the no-"there is/are" wording rule. It stays unchanged here (`const.py` is out of scope). See decision D7.

## HA facts (read only, from the local HA test venv)

Paths are relative to the venv's `site-packages/homeassistant/`.

- **Action results.** `llm.IntentTool.async_call` returns `IntentResponseDict(intent_response)` (`helpers/llm.py:285-305`). It is `as_dict()` minus `language` and `card`. Speech lives at `data["speech"]["plain"]["speech"]` (`helpers/intent.py:1378-1388` `async_set_speech`; `as_dict` `:1443-1472`). Success and failure targets live under `data["data"]`.
- **Script results.** `script/llm.py:14` defines `ScriptTool(ActionTool)`. Its `ActionTool.async_call` returns `{"success": True, "result": result}` (`helpers/llm.py:672-681`, `hass.services.async_call(..., return_response=True)`). The script service handler returns `response or {}` when `return_response` is set (`components/script/__init__.py:730-737`, with `_async_start_run` at `:676-688`). So `result` is `{}` unless the script sets a response, and non-empty when it does. `is_tool_execution_failure` needs `"error"` and no `"success"` (`boundary.py:155-156`), so a script result is never classed as a failure.
- **intent_script results.** `intent_script/llm.py:45-52` wraps `ScriptIntentHandler` in an `IntentTool`. The handler sets speech when configured (`intent_script/__init__.py:264-267`). With no speech configured, `speech` is empty.
- **Timer status.** `components/intent/timers.py:1104-1137` always returns success with `speech_slots.timers` (a list, possibly empty). A paused timer's `seconds_left` is its frozen `self.seconds` (`timers.py:105-106`), so `total_seconds_left` is the remaining time at pause. Name or area misses return an empty match list (`timers.py:674-695`), so a missed name and zero timers have the same result shape. Only the args tell them apart.

## Design

### 4.1 Routing, replacing the success branch (`conversation.py:690-707`)

Applies only when the batch did not fail (the failure branch at `:675-688` is unchanged).

Definitions:
- `code_spoken(tool, name)` = `_is_action_tool(tool)` or the call's suffix equals `TIMER_STATUS`. The suffix is `name.rsplit("__", 1)[-1]`, the same rule the failure path uses.
- Information tool = not code-spoken. That is `GetLiveContext`, `GetDateTime`, `TodoGetItems`, calendar and any plain `llm.Tool`, because `_is_action_tool` requires `ActionTool` or `IntentTool` (`conversation.py:874-878`).
- `carries_payload(data)` = `"result"` is a non-empty value (ScriptTool), or `data["speech"]["plain"]["speech"]` is a non-empty string (intent_script). Both are the shapes in the HA section.

Decision, in order:

```
if any call is not code_spoken, or any result carries_payload:
    FOLLOW_UP (unchanged loop, :709-734)
if len(validated) == 1:
    spoken = success_speech(name, executed_args, results[0])     # voice AND text
    if spoken is not None: return turn.text(spoken)
    if the call is HassTimerStatus: FOLLOW_UP                    # malformed readback only
    return turn.text("Done.")
if any call is HassTimerStatus: FOLLOW_UP                        # decision D6
return turn.text("Done.")
```

Resulting behaviour:

| Batch (no failure) | Reply | Model call |
|---|---|---|
| Single action with a template (StartTimer, SetTemperature, SetVolume, LightSet brightness) | template, voice and text | no |
| Single action without a template (TurnOn/Off, media, cover, lock, cancel timer, etc.) | `Done.` | no |
| Multi-call, all actions, no payload | `Done.` | no |
| Any information tool, alone or in a batch (GetLiveContext, GetDateTime, TodoGetItems, calendar) | model | yes |
| ScriptTool or intent_script with payload | model | yes |
| Single HassTimerStatus, readback template exists | readback template | no |
| Single HassTimerStatus, malformed (no template) | model (safety fallback) | yes |
| Multi-call containing HassTimerStatus | model | yes |

Notes:
- `_is_action_tool` is not changed (see 4.3).
- Voice-only gating of `success_speech` (`:696`) is removed. Text single StartTimer, SetVolume, etc. now get the template. That is intended.
- The grounding and clarify path (`:633-664`) and `suppress_grounding` (`:692`) are unchanged.
- `results` is always non-empty after a successful batch. The existing `and results` guard stays.

### 4.2 Script and intent_script rule

The payload check goes in `conversation.py` next to `_is_action_tool` (`:874-878`), as shape checks on the data (no HA imports):
- ScriptTool: `data.get("result")` truthy, i.e. not `{}`, `None` or absent, routes to FOLLOW_UP. `{}` routes to `Done.`.
- intent_script: `data.get("speech")` has a non-empty `plain.speech` string routes to FOLLOW_UP. Absent or empty routes to `Done.`.

Shape checks are chosen over class checks, which would need HA imports in `conversation.py` or module-name matching. Risk: a standard HA action intent that happens to set speech would also route to FOLLOW_UP. That is the safe direction (the model speaks rather than discarding speech). Checked by a test that a standard `HassTurnOn` result (no speech, no `result` key) still gives `Done.`.

### 4.3 `_is_action_tool` default

Keep the default-true behaviour (`conversation.py:874-878`). Reasons:
- Every HA intent offered to the LLM is an action except `HassTimerStatus` (`intent/llm.py:22-39`, per the report, local HA test venv).
- intent_script IntentTools are actions by default. Their speech is handled by the payload rule (4.2), not by classification.
- ScriptTool is an ActionTool, handled by the same rule.

No change to `_is_action_tool` is needed. A future read-only intent would be misclassified as an action. That is a latent risk, not a current one, and it is out of scope.

### 4.4 Multi-call wording

Keep `Done.` (approved, decision D3). Naming the items would need a per-item template for each tool, and a list is long for TTS. No better deterministic multi-call wording is proposed.

### 4.5 Timer readback wording (needs maintainer confirmation, decision D4)

Implemented in `success_speech.py` by changing `_timer_status` to take `(args, data)`. The dispatch at `:22-23` already has `args` in scope. The same wording is used on voice and text. "There is/are" is avoided.

| ID | Case (HA data) | Proposed reply | Status |
|---|---|---|---|
| T1 | one active, named | `The pizza timer has 5 minutes left.` | existing (`success_speech.py:66`) |
| T2 | one active, unnamed | `5 minutes left.` | existing (`:67`); not changed |
| T3 | one paused, named | `The pizza timer is paused with 5 minutes left.` | new |
| T4 | one paused, unnamed | `The timer is paused with 5 minutes left.` | new |
| T5 | zero timers, no name, no area | `You have no timers running.` | new; not reusing `ERROR_NO_TIMERS` |
| T6 | named miss (empty list, `name` in args) | `I couldn't find a pizza timer.` | new; name from `_timer_name(args name)` |
| T7 | area miss (empty list, `area` in args, no name) | `I couldn't find a timer in the kitchen.` | new; area as given in args |
| T8 | two or more active or paused | `You have 2 timers. The pizza timer has 5 minutes left. A timer has 2 minutes left.` | new; each item uses T1-T4 wording, unnamed items use `A timer has {d} left.` |
| T9 | one hour or more | `The pizza timer has 1 hour and 5 minutes left.` | existing rounding (`_remaining`); unchanged |
| T10 | malformed, `total_seconds_left` of zero or below, or no `speech_slots` | none, so the model answers (fallback) | unchanged behaviour |

Decisions:
- **Paused: templated (T3, T4).** HA freezes the remaining time at pause (`timers.py:105-106`), so the number is exact and needs no synthesis. Falling back would leave a common readback to the model.
- **Several: templated (T8), no cap.** A fallback to the model would leave another timer readback outside code. Length grows with timer count; HA rarely has more than a few. Decision D5 asks for a cap.
- **Zero, named miss, area miss: templated (T5-T7).** HA reports them as success with an empty list, so they never reach the error path. Without a template they would fall to the model.
- **Hour or more: unchanged.**

### 4.6 What does not change

- `execute` (`conversation.py:249-291`), the failure path (`:675-688`, `execution_failure_speech`), validation, correction retries, grounding and clarify, held calls, area drop, and `boundary.py`.
- `schema.py` (`_is_query_tool` is used as-is).
- `const.py`, `evals/`, training data, ARCHITECTURE.md (no ownership, runtime communication, trust boundary or invariant changes. The model's role after action success changes, which is a flow change. Maintainer may still want a note).

## 5. Files to touch

Allowed scope only:
- `custom_components/sayso/conversation.py`: import `TIMER_STATUS` alongside `success_speech` (`:85`). Replace the success branch `:690-707` with the routing in 4.1. Add the `code_spoken` and `carries_payload` helpers near `_is_action_tool` (`:874-878`). `_is_voice_turn` stays because grounding uses it (`:633`).
- `custom_components/sayso/success_speech.py`: `_timer_status(args, data)`, and the T3-T8 templates. The T6/T7 names are derived from `args`.
- `tests/test_success_speech.py`: approved edits in section 7, plus new flow and unit tests in section 6.
- `docs/PLAN_success_replies_c.md`: this file.

Not touched: `schema.py`, `boundary.py`, `const.py`, `ARCHITECTURE.md`, `evals/`, `docs/PLAN_success_replies.md`, any other test file except the approved edits in section 7.

## 6. New tests (tests/test_success_speech.py)

Unit (no HA flow):
- `_timer_status` cases T3, T4, T5, T6, T7, T8, plus T9 unchanged. Zero and several move from the None list (`:157-170`) to these positive cases.
- Malformed and total-zero cases stay None (`:169-170`).

Flow (`_run` helper, `tests/test_success_speech.py:~300-330`):
- Text single StartTimer gives the template (no follow-up).
- Text single HassTurnOn gives `Done.` (no follow-up).
- Voice and text multi-call all-action batch gives `Done.` (no follow-up).
- Single GetLiveContext (information tool) gives the model reply (follow-up made).
- Mixed batch of HassTurnOn and GetLiveContext gives the model reply (follow-up made).
- Multi-call batch containing HassTimerStatus gives the model reply (follow-up made).
- ScriptTool result `{"result": {"x": 1}}` gives the model reply.
- ScriptTool result `{"result": {}}` gives `Done.`.
- intent_script result with `speech.plain.speech` gives the model reply.
- Standard HassTurnOn result with no speech and no `result` key gives `Done.`.
- Failure cases unchanged, including `ERROR_NO_TIMERS` on unnamed cancel.

Shape of stub tools: a small `llm.Tool` subclass that returns the payload. The ScriptTool case returns `{"success": True, "result": ...}` directly, with no HA ScriptTool import needed.

## 7. Existing test assertions that would change (need maintainer approval)

No edit is made without approval. Lines are current (758898e).

| # | File:lines | Test | Current assertion | Under C |
|---|---|---|---|---|
| 1 | `tests/test_success_speech.py:455-476` | `test_non_voice_start_timer_stays_done` | `speech == "Done."` (`:473`) | template `Pizza timer set for 15 minutes.` |
| 2 | `tests/test_success_speech.py:488-499` | `test_voice_multi_timer_status_keeps_follow_up` | follow-up text `You have two timers.` and `complete` awaited once (`:492-498`) | T8 template, `complete` not awaited |
| 3 | `tests/test_success_speech.py:515-527` | `test_voice_multi_call_batch_keeps_follow_up` | follow-up text `Both timers are set.`, `complete` awaited once | `Done.`, `complete` not awaited |
| 4 | `tests/test_success_speech.py:157-170` | timer status `None` parametrize | `_timers()` and `_timers(_timer(300), _timer(120))` expect None | T5 and T8 (positive); remaining cases stay None |
| 5 | `tests/test_conversation.py:650-775` | `test_batched_tool_calls_transcript_and_follow_up`, `multiple_success` | follow-up required; `_speech == "Both calls done."` (`:757-775`) | text multi-call, no follow-up, `Done.`; the `expect_follow_up` branch changes |
| 6 | `tests/test_conversation.py:781-828` | `test_multi_tool_follow_up_inference_payload` | two model calls (`:819`), follow-up payload (`:820-827`), `Both lights are off.` (`:828`) | one model call, `Done.` |
| 7 | `tests/test_conversation.py:1159-1199` | `test_sequential_tool_calls_succeed` | two model calls (`:1195`), `The living room light is off.` (`:1199`) | one model call, `Done.` |
| 8 | `tests/test_conversation.py:1260-1306` | `test_tool_follow_up_reuses_compiled_schema_without_reconversion` | two model calls (`:1306`) and tool-payload identity | first batch must include a query tool to keep the follow-up path |
| 9 | `tests/test_conversation.py:1314-1365` | `test_max_tool_iterations_fails_closed` | two model calls, `ERROR_TOOL_ITERATION_LIMIT` (`:1363-1365`) | first batch must include a query tool to keep the loop |
| 10 | `tests/test_conversation.py:1804-1845` | `test_follow_up_timeout_never_retries_after_tool_execution` | follow-up timeout `ERROR_REQUEST_TIMEOUT` after a two-call batch (`:1841-1845`) | first batch must include a query tool, or the timeout is never reached |
| 11 | `tests/test_conversation.py:1848-1897` | `test_invalid_follow_up_after_tool_execution_never_retries` | invalid follow-up after a two-call batch (`:1893-1897`) | same as 10 |
| 12 | `tests/test_diagnostics.py:362-381` | `follow_up_timeout` case | two-call `HassTurnOn` batch, expected phase `follow_up` | first batch must include a query tool |

Tests 8-12 keep their coverage by switching the first batch to a query tool (for example `GetLiveContext`), not by deleting or weakening them. The global rules forbid weakening assertions, so each switch needs explicit approval.

Confirmed unaffected (single-call text or voice actions, failure paths, or query-only):
- `tests/test_grounding_flow.py:189, 222, 259, 308` (voice single HassTurnOn)
- `tests/test_area_arg_drop.py:150` (voice single HassTurnOn)
- `tests/test_schema_identity.py:222` and `:195-224` (text single HassTurnOn)
- `tests/test_tool_result_error.py:129, 152` (single)
- `tests/test_conversation.py:897, 963, 1543` (text single HassTurnOn or correction)
- `tests/test_conversation.py:966-1045` (GetLiveContext, query-only)
- `tests/test_success_speech.py:477-486` (single timer status, voice, follow-up not expected)
- `tests/test_success_speech.py:530-575` (voice climate, partial failure, voice TurnOn)
- `tests/test_failure_speech.py:280-302` (failure path)
- `tests/test_tracing.py:420-480` (single HassTurnOn; the `"Done."` model content is not reached)

## 8. Verification steps

Before implementation (baseline):
1. Run the gate on the current tree and record results.

After implementation:
2. `ruff check .` and `ruff format --check .`.
3. `pytest tests evals/tests --ignore=tests/test_realistic_v3.py`, in the local HA test venv. Also in a clean venv pinned to `homeassistant==2026.8.3` (CI parity, `CURRENT_HA_VERSION`).
4. `pytest -q satellite/sayso` in a separate CI-style satellite venv outside the repo. The satellite is not changed by this plan.
5. `pytest tests/test_success_speech.py -q` for the new unit and flow tests.
6. `git diff -- tests/` shows only the approved edits in section 7 and the new tests in section 6.
7. `rg -n '^\s*#|"""' custom_components/sayso/success_speech.py` and the changed hunks of `conversation.py` find no comments or docstrings.
8. `git status --short` shows only the intended files plus the pre-existing untracked router files.

Optional, only when the maintainer asks: live voice and text check on the satellite, comparing FOLLOW_UP counts and latency by batch type using the existing trace spans (`conversation.py:240-245`).

## 9. Risks

- The approved test edits (section 7) are the largest risk. Without approval, option C cannot land as written.
- Text turns change for single StartTimer and other templated actions. This is intended, but it is user-visible on text.
- The shape-based payload check (4.2) could route a standard intent with speech to the model. That is the safe direction.
- Timer readbacks become code-owned for all cases, so the training labels for timer readback wording (`rendering.py:336-343`) diverge from code. The report already lists this as optional cleanup at the next corpus rebuild.
- `ERROR_NO_TIMERS` still reads "There are no timers running." (`const.py:90`). It is on the error path and is left unchanged (D7).
- Single-action template wording on text may now be read by TTS on text clients. Digit style is already the rule.
