# Voice guards: repair or stop a wrong tool call before Home Assistant runs it

## Problem

The small model often picks the right device but the wrong action, adds an
argument the tool rejects, acts on a question, or answers a clear command with
text. The user hears "Sorry, I didn't understand that" or the wrong thing runs.

## Scope

- `custom_components/sayso/guards.py` (new): `guard_calls` takes the model's
  calls, the utterance and the exposed home. It returns the calls to run, or a
  question or refusal to speak. It is deterministic and never calls the model.
- `custom_components/sayso/conversation.py`: run the guards on the first batch
  of calls, before validation, and on a reply that has no calls.
- `custom_components/sayso/grounding.py`: accept a device when a word unique to
  it was spoken, and accept the satellite for "your volume" and "the speaker".
- Tests: `tests/test_guards.py`, `tests/test_guards_flow.py` (both new).

## Rules

- Guards run before the existing tool contract, argument validation, name
  resolver and grounding check. All of those still run on the guarded calls.
- Guards do not run on a call the user already confirmed, or after a tool ran.
- A "which one" question holds the call, so the answer completes it.
- Commands with "and", "then" or a comma are not rewritten.
- Text without a clear command never becomes an action.
- Locks and covers never gain a looser match.

## Not in scope

- No changes to eval cases, the scorer, gates or the eval runner.
- No prompt or model changes.

## Verification

- `scripts/check`.
- Offline replay of the saved answers to the 722 commands: nothing that was
  right may become wrong.
- Ordinary conversation lines: no invented actions.
- A fresh command set written after the rules are final.
