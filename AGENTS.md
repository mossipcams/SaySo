# Agent notes

Prioritize completing the end-to-end voice path over future-proofing. Do not cut
pre-execution tool validation, fail-closed safety/ambiguity/capability barriers,
HA tool execution, state verification, metric scoring, or the existing basic eval
path.

## How to apply that

The MVP succeeds when a standard Home Assistant voice pipeline can reach SaySo,
call user-managed llama.cpp, execute real device actions, and return speech
through Home Assistant TTS. Prefer the next increment that unblocks a real Home
Assistant device demo.

End-to-end path (Home Assistant owns everything except the llama.cpp HTTP call):

```text
wake word -> STT -> SaySo ConversationEntity -> llama.cpp -> HA LLM tools ->
HA intent/action execution -> ConversationResult -> TTS -> satellite
```

SaySo is a Home Assistant conversation agent (`custom_components/sayso`). It
does not own audio transport, wake word, STT, TTS, satellites, or model
hosting. llama.cpp is user-managed inference only.

Keep (do not skip to “save time”):

- Pre-execution tool validation and the existing fail-closed
  safety/ambiguity/capability barriers (schema routing, argument validation,
  boundary diagnostics, correction retries)
- HA LLM tool execution and post-action verification where the integration
  already checks outcomes
- Metric scoring and the runnable offline eval path under `evals/`
- Core/safety/follow-up coverage already represented in `evals/cases/`
- The smoke suite and the promotion suite (suite sizes are pinned by
  `evals/tests/test_suite_counts.py`)

Defer if they threaten the voice path:

- Extra model bake-offs
- Expanding corpora past the reviewed and generated cases in `evals/cases/`
- Generalized multi-satellite support beyond standard HA voice pipelines
- Streaming optimizations and polished diagnostics

## Simplicity and reuse

- You are not going to need it: do not add features, abstractions, configuration,
  or dependencies for hypothetical future needs. Implement only what the current
  task requires.
- Prefer reusing existing code over writing a new equivalent. Search before you
  write.

## Code search

- `rg` for text: strings, config keys, errors, comments.
- `ast-grep` (see skill) when structure matters: calls/definitions where rg hits
  comments or strings, and ALL multi-file rewrites. Never sed/regex rewrites on
  code.
- `ast-grep outline` before reading an unfamiliar file in full.

## Workflow

- Always save an md plan before implementing. Write the plan to disk (e.g.
  `docs/PLAN_<feature>.md` or a sibling scratch file in the repo) and review
  it before any code changes — it must list scope, files to touch, and
  verification steps before implementation begins.
- Read `ARCHITECTURE.md` at the repo root before changing runtime wiring or
  assuming topology. It documents boundaries and the integration shape.
- Offline eval cases and the single runner live in `evals/` (`evals/cases/`,
  `evals/suites/`, `evals/runner.py`, `evals/scorer.py`, `evals/cli.py`).
  Evaluator tests live in `evals/tests/`.
- Generated promotion cases (`evals/cases/realistic_generated.jsonl`)
  come from `evals/generate_realistic.py`. Change the generator and regenerate
  instead of editing the file; `python -m evals.generate_realistic --check` must pass
  (enforced by `evals/tests/test_generated_cases_current.py`).
- Python throughout. Extend the existing test suite: `tests/` and `evals/tests/`.
  Do not add another top-level `tests/` tree or a new test framework.

## Delegation

The local agent does the work; the frontier agent orchestrates. All
exploration, implementation, testing, diagnosis, and reporting go through the
Ajax Model Router: call the `model-router` skill, which emits one `EXECUTION`
decision (agent, model, risk, scope, verify, fallback). The selected local
delegate runs the full loop inside that scope: explore, implement, test,
diagnose failures, and report. The frontier agent reviews the actual delta and
report and accepts or rejects it. It does not explore the tree, implement,
test, diagnose, commit, push, or open pull requests itself. A delegate report
is evidence, not approval.

Never spawn native harness subagents (Cursor Task, best-of-n, Claude/Codex/Pi
task children) for any work. A delegate must run in-process. When the delegate
fails, re-route through the router; do not take over. Do not duplicate model
rankings or exact model IDs in this file.

Up to three subagents (delegates) may run concurrently through the Ajax Model
Router. Serialize dependent work, overlapping writes, and GPU jobs; give each
writable path one owner at a time.

Only an explicit user approval to bypass delegation for this request lets the
frontier agent run the loop in-process (explore, implement, test, diagnose,
report, commit, push, open pull requests). That approval is per-request; it
does not change the default, and silence or a delegate failure is not approval.

When the user asks to create a PR, the selected delegate runs the repository's
local verification gate (`scripts/check`, which mirrors the CI steps), commits,
pushes, and opens the PR with
`gh pr create`; the orchestrator reports the PR URL after reviewing the delta.
After an explicit bypass, the frontier agent does that same PR path in-process.
Delegates must not merge, rebase, force-push, or switch branches unless the
user explicitly authorizes that behavior. `.claude/settings.json` denies
Claude Code native subagents (`Agent`) and force-push, rebase, branch switch,
`gh pr merge`, and `sed -i`.

Every delegated task must be bounded by scope, acceptance criteria,
verification, and stop conditions. The active agent must inspect the actual
delta, confirm scope, and independently accept or reject the result.

## No code comments

No comments or docstrings in `.py` or `.sh` files; a shebang on line 1 is the
only allowed `#` line. `tests/test_no_comments.py` enforces this. If a
change seems to need a comment, restructure the code or name it so the
comment is unnecessary.

## Architecture alignment

- Read `ARCHITECTURE.md` at the repo root before changing runtime wiring or assuming topology.
- Treat Home Assistant as authoritative for entities, exposure, context, tools, and action execution.
- Keep llama.cpp inference-only; model-generated tool calls must validate against current Home Assistant schemas before execution.
- Keep the SaySo integration as the only bridge between model output and Home Assistant tools.
- Keep the satellite as an optional thin overlay for local wake detection and edge audio; it must not perform language understanding, model inference, or actions.
- The satellite import ban, the single HA tool-execution call site, and the single llama.cpp HTTP call site above are enforced by `tests/test_architecture_boundaries.py`.
- Do not introduce a central SaySo server, broker, custom action protocol, or direct satellite-to-llama.cpp connection.
- Update `ARCHITECTURE.md` only when ownership, runtime communication, trust boundaries, or an architectural invariant changes.
