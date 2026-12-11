# PLAN: v23 eval scope + satellite area in the compact prompt

Goal: next model (v23) targets 510-520 on the promotion suite. One PR, three parts.
No retrain, release, or live HA changes.

## Slice 1 — eval scope removal

Remove from `evals/cases/*.jsonl`, `evals/suites/*.yaml` (promotion, smoke,
regression, context; descriptions + counts) and `evals/generate_realistic.py`:

- cases whose expected calls use a `script__*` tool
- `unavailable` cases with `kind: script_absent` (keep `device_absent`)
- cases whose expected calls use a `todo__*` tool
- cases whose gold expects colour name "warm white"

Regenerate `realistic_generated.jsonl`; `python -m evals.generate_realistic --check`
must pass. Update tests that pin counts/ids (`evals/tests/test_suite_counts.py` etc.).
Leave `evals/homes/*.json` untouched. Record the removed case ids for the PR body.

## Slice 2 — compact+area prompt variant

Reuse `area_context.py` (`build_area_context`, `render_area_context`, marker
"Area context:") in a new compact prompt variant coupled to the model via the
PR #245 model/prompt coupling. Placement must keep the prefix cache split on
"Area context:\n" in inference.py working. v20 compact text and its 546 goldens
stay byte-identical. New variant gets its own goldens including the block. The
shared renderer (runtime/evals/training) exposes it; `evals` can run the
promotion suite with it.

## Slice 3 — absent-device denial

Add a test pinning `I can't find that device. It may not be exposed to me.` as
a refusal under `evals/scorer.is_refusal` (do not edit `evals/scorer.py`).
Check the runtime voice path speaks a text-only reply as is and traces it as a
refusal/denial, not "Done" (cf. issue #223). Fix only if wrong.

## Order

Slice 1 → Slice 2 (variant goldens may span promotion cases). Slice 3 runs
alongside slice 1 (disjoint paths).

## Verification

- `scripts/check` and full test suites (`tests/`, `evals/tests/`) pass
- v20 compact goldens unchanged (546/546)
- grep: no `script__`, `script_absent`, `todo__`, "warm white" in suite case sets
- PR body: new promotion count, variant name, removed case ids
