# Plan: Property-Based Tests for Evals

## Goal

Add hypothesis-driven property tests for the offline eval machinery
(`evals/cases.py`, `evals/scorer.py`, `evals/outcomes.py`). The existing suite
(1832 tests) is entirely example-based; hypothesis is already declared in
`pyproject.toml` test extras but unused.

## Scope

- New file: `evals/tests/test_property_based.py`
- This plan file.
- No changes to evals source, cases, suites, or pinned suite sizes.

## Properties under test

Scorer (`evals.scorer.classify` / `score`):

1. Determinism + no mutation: classifying the same expectation/turn repeatedly
   returns the same outcome and leaves the turn unmutated.
2. Exact-match identity: for randomly generated homes and action expectations,
   an actual turn whose calls exactly match the expected calls (canonical
   names, or aliases resolving through the home) classifies as
   `VALID_TOOL_CALL` (single) / `VALID_MULTI_TOOL_CALL` (multiple) and scores
   as passed with no flags.
3. Extra-call degradation: appending an unrelated action call to a matching
   turn flips the outcome to `UNEXPECTED_TOOL_CALL` and `score(...).passed`
   becomes False.
4. Missing-call detection: dropping one expected call from a multi-call turn
   yields `MISSING_TOOL_CALL`.
5. Order invariance: permuting actual calls (and expected calls) does not
   change the outcome; counter-based matching is multiset-based.

Case parsing (`evals.cases._parse_case` / `Case.as_dict` /
`fingerprint_cases`):

6. Accept/reject boundary: randomly generated valid payloads parse, preserve
   fields, and round-trip through `as_dict` with a stable fingerprint;
   removing any required key, invalidating `response_type`, emptying
   id/utterance/household, or malformed tags raises `CaseError`.

Utterance normalization (`evals.cases.normalize_utterance`):

7. Idempotence and output alphabet: normalization is idempotent and its output
   contains only `[a-z0-9 ]`.

Text predicates (`evals.scorer.is_clarification` / `is_refusal`):

8. Case invariance and mutual exclusion: both predicates are invariant to
   letter case, and a refusal is never classified as a clarification.

Summary metrics (`evals.scorer.summarize_base`):

9. Invariants over randomly scored result sets: `passed` equals the sum of
   result pass bits, rates stay within `[0, 1]`, and summarization is
   deterministic.

## Constraints

- No comments or docstrings (`tests/test_no_comments.py` applies to all
  tracked `.py` files, including `evals/`).
- Do not touch `evals/cases/*.jsonl`, suites, or gates;
  `evals/tests/test_suite_counts.py` pins suite sizes.
- Property tests must be fast: pure in-memory construction, hypothesis
  defaults.

## Verification

- `.venv/bin/python -m pytest evals/tests -q` (full evals suite green).
- `.venv/bin/python -m pytest tests/test_no_comments.py -q` (comment ban).
- `ruff check evals` if ruff is available in the venv.

## Findings (adversarial pass)

After the initial 11 invariant properties passed with zero failures, a second
adversarial pass targeted the scorer's riskiest logic. Two real defects were
found, fixed in `evals/scorer.py`, and pinned by new property tests:

1. **Forbidden-entity alias bypass** (`_affects`): targeting a forbidden entity
   by alias evaded the `excluded_entity_affected` flag because matching was
   name-only, while the rest of the scorer (`_resolve_entity`, `_label_index`)
   matches all labels. Fixed to match via `_entity_labels`.
2. **Context-entity alias gap** (`score`): `context_entity_targeted` matched
   context entities by name only; alias targeting slipped past the flag. Fixed
   to match names and aliases (still excluding labels known to actionable
   entities).

Investigated and rejected as a defect: empty `clarification_candidates`
accepting any "?" text as `VALID_CLARIFICATION` is intentional legacy behavior
pinned by `test_clarification_without_candidates_keeps_existing_behaviour`.

Observed but not changed: `wrong_target_area` compares areas case-sensitively
while entity matching is case-insensitive; type-checker noise on untouched
lines of `scorer.py` (not run by `scripts/check`).