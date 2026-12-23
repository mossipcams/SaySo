# Plan: stop re-reading the whole prompt on every command

## Problem

With the embedded backend and the `compact` prompt, a command takes about 15 to
22 s in the model. `conversation.py` puts `current_date_line(dt_util.now())` in
the system prompt, ahead of the tool list. The line changes every minute. The
engine reuses a saved prefix only when all of it matches, so each new minute
re-reads about 4,900 tokens on a 2-CPU Home Assistant VM. Traces: 14592 ms with 0
tokens reused, then 151 ms with 4892 reused in the same minute. 11 of 13 commands
since Dec 12 2026 re-read everything. 5 of those 11 were also the first command
after a load or restart, which nothing preloads.

## Scope

Slice 1, constant date line (first PR):

- `custom_components/sayso/compact_prompt.py`: a constant holding the trained
  line, `The current time and date is 12:00 PM on Thursday January 01, 2026`.
- `custom_components/sayso/conversation.py`: use the constant instead of the clock.
- `tests/test_prompt_prefix_reuse.py` (new).

Slice 2, preload (second PR, engine part first, then the satellite trigger):

- `custom_components/sayso/inference.py`, `conversation.py`, `__init__.py`: after
  Home Assistant has started and the model is loaded, evaluate the same system
  prompt and tool list a satellite command will use, in the background.
- `tests/test_prompt_prefix_reuse.py`.

Each PR: run `scripts/check`, commit, push, open the PR.

## Constraints

- Existing tests stay unmodified and pass. New tests are approved.
- Preload builds its prompt through the same code path as a real command. A
  separate copy could drift and never match.
- Preload never delays Home Assistant startup or entry setup, never calls a tool,
  never writes a chat log entry or trace that looks like a command, and only logs
  on failure.
- A command arriving during preload must not hit the 30 s timeout because of it.
- Unload, reload and shutdown during preload stay clean.
- Only the embedded backend preloads. The HTTP backend is unchanged.
- No new option, dependency, comment or docstring. Validation, ambiguity and
  capability barriers are untouched.

## Time questions

The prompt states a fixed time, so "what time is it" must use the `GetDateTime`
tool. The Assist API offers it unconditionally in Home Assistant 2026.8.3, and
SaySo keeps it in the tool list. Offline, v20 answered 44 time and date phrasings
with the live clock and with the constant line: 0 answers that were right became
wrong, and no reply stated the constant time. Date questions get the time instead
of the date with either line; that is a separate defect.

## Not covered

A change to the exposed devices or the tool list still causes one full re-read.

## Verification

1. Two commands at 9:57 and 9:58 send identical system messages and tools.
2. The preloaded token prefix equals the prefix a following satellite command uses.
3. Existing tests and `scripts/check` pass.
4. After the user deploys: the second of two commands several minutes apart shows
   `reused_tokens` near 4892 and `model_ms` under 1 s. So does the first command
   after a restart once preload finishes. "What time is it" gives the real time.
