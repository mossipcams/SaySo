# Plan: move AGENTS.md rules into tests, static checks, and settings

## Goal

Rules in AGENTS.md that a machine can check become checks. AGENTS.md keeps only
judgment calls and points at the checks.

## Scope

### Slice A: rule tests (delegate, <=4 files)

- `tests/test_no_comments.py`: every git-tracked `.py` has no `#` comment
  tokens (`tokenize`; a `#!` shebang on line 1 is allowed) and no module,
  class, or function docstrings (`ast.get_docstring`). Every git-tracked `.sh`
  has no line after line 1 whose first non-blank character is `#`.
- `evals/tests/test_suite_counts.py`: smoke suite has 24 cases; promotion
  suite has 530 cases = 78 reviewed + 452 generated.
- `evals/tests/test_generated_cases_current.py`: runs
  `python -m evals.generate_realistic --check` (or its in-process equivalent)
  and asserts success.
- If existing tracked files already violate the comment ban, stop and report
  the list. Do not edit product files in this slice.

### Slices A2/A3: clear existing comment-ban violations (delegate)

Slice A found 18 tracked files already breaking the rule. A2 covers the
integration, eval, test, and satellite files; A3 covers `scripts/`. Behavior
must not change; pragmas are removed by restructuring.

### Slice B: architecture boundary tests (delegate, <=2 files)

- `tests/test_architecture_boundaries.py`, using `ast` only (no new
  dependency):
  - nothing under `satellite/` imports `custom_components.sayso`, the llama.cpp
    client module, or Home Assistant service-call/LLM-tool APIs;
  - `async_call_tool` is called from exactly one module (the validated
    executor);
  - HTTP client calls to llama.cpp happen in exactly one module.
- Fail-closed test: an invalid tool call (unknown tool or schema-invalid
  arguments) never reaches `async_call_tool`. Add
  `tests/test_validation_fail_closed.py` only if no existing test already
  asserts this; otherwise report the covering test.

### Slice C: repo settings, gate script, AGENTS.md trim (delegate, 4 files)

- `.gitignore`: add `context.json`.
- `.claude/settings.json`: `permissions.deny` for `Agent`,
  `Bash(git push --force:*)`, `Bash(git push -f:*)`, `Bash(git rebase:*)`,
  `Bash(git switch:*)`, `Bash(gh pr merge:*)`, `Bash(sed -i:*)`. Merge with any
  existing content.
- `scripts/check`: runs the CI steps (`ruff check .`, `ruff format --check .`,
  `pytest tests evals/tests --ignore=tests/test_realistic_v3.py`,
  `pytest -q satellite/sayso`), exits non-zero on the first failure.
- `AGENTS.md`: replace the PR gate command list with `scripts/check`; drop the
  suite case counts, the `context.json` rule, the no-comments rule body (keep
  a one-line pointer to the test), the "no model IDs" line, and the 12-hour
  Central time rule; point the architecture bullets that are now tested at
  `tests/test_architecture_boundaries.py`.

### Out of scope

- `.github/workflows/*`: the gh token lacks workflow scope and the user has
  rejected workflow edits. CI keeps its own steps; `scripts/check` mirrors them.
- A deny rule on editing `tests/**`: it would also block test edits the user
  asks for.
- GitHub branch protection: outward-facing; offered separately.

## Order

A, then B, then C (C's deny rules must not block A/B delegates).

## Verification

- Slice A/B: `pytest tests/test_no_comments.py tests/test_architecture_boundaries.py evals/tests/test_suite_counts.py evals/tests/test_generated_cases_current.py`
  passes; each new test is shown to fail when its rule is broken (temporary
  local mutation, reverted).
- Slice C: `scripts/check` passes end to end; `python -c "import json; json.load(open('.claude/settings.json'))"`;
  `git check-ignore context.json`.
- Parent reviews every delta against this plan.
