# Plan: Deterministic post-model entity-name resolution in SaySo

## Goal
After the model emits a tool call, code picks the entity deterministically from the
user's words and the exposed entities. The model keeps choosing the tool, the domain
and the values. Wherever the user's words identify a device, the `name` argument is
replaced by the resolved entity's name, never by the model's guess. The same
resolver runs in `evals/runner.py` so promotion scores match runtime, with the raw
model score kept visible as a separate metric.

Reference: `evals/results/handoff/sayso-name-resolver.md` (brief, 2026-12-03) and
`evals/results/handoff/sayso-name-resolver-ceiling.py` (ceiling ceiling check,
not committed; do not edit).

## Scope
- Add a resolver in `custom_components/sayso/` (new module, e.g.
  `name_resolver.py`, next to `grounding.py`).
- Hook it into `custom_components/sayso/conversation.py` in the voice-turn grounding
  block, after `drop_unspoken_area` and before the existing `is_grounded` /
  `clarify` path.
- Apply the same resolver in `evals/runner.py` post-`read_completion`.
- New unit tests in `tests/test_name_resolver.py` and `tests/test_name_resolver_flow.py`
  (fictional device names). The brief said `custom_components/sayso/test_*.py`, but
  pytest `testpaths` and the CI gate only collect `tests`, `evals/tests`,
  `satellite/sayso`, and AGENTS.md says extend `tests/`.
- No edits to existing test assertions, no gates or case-file changes, no code
  comments/docstrings.

## Files to touch
- `custom_components/sayso/name_resolver.py` (new) — the resolver.
- `custom_components/sayso/conversation.py` — hook in `_async_run_tool_calls`
  grounding block (voice turns only, after `validated` built, before the
  `is_grounded` loop).
- `custom_components/sayso/grounding.py` — reuse only (`_pool`, `_score`,
  `mentioned_area`, `labels`, `tokens`, `call_domain`, `_matches_dom`, `_phrase_in_utterance`,
  `NOUN`, `GENERIC`); no changes needed unless a gap fix requires one (see below).
- `custom_components/sayso/tracing.py` — read/extend only if a new trace metadata
  key is needed; the resolver records its decision in `parse_span.metadata`
  (same pattern as `area_dropped`), so no changes here expected.
- `evals/runner.py` — apply the resolver to `turn.calls` after `read_completion`,
  keep raw score.
- `evals/scorer.py` / `evals/cli.py` — only if the raw-vs-resolved split needs a
  summary field; otherwise unchanged.
- `tests/test_name_resolver.py` (pure resolver) and `tests/test_name_resolver_flow.py`
  (conversation hook: voice vs non-voice, shared alias ask) (new).
- `evals/tests/test_runner_resolver.py` (new): resolved and raw metrics both reported.

## Hook placement (voice turn)
In `conversation.py`, `_async_run_tool_calls`, lines ~633-664 (the voice-turn
grounding block, `_is_voice_turn(turn.user_input) and not suppress_grounding`):

```
validated = drop_unspoken_area(...)          # existing
validated = resolve_names(validated, turn.user_input.text, home)   # NEW, per call
for call, args in validated:                 # existing
    if not is_grounded(...): clarify / _Held # existing
```

Resolution only runs on the voice-turn path exactly where `is_grounded`/`clarify`
already run — a non-voice turn (`_is_voice_turn` false) leaves calls unchanged.

## Behaviour

### Signature
`resolve_names(validated: list[tuple[ToolCall, dict]], utterance: str, home: GroundingHome) -> list[tuple[ToolCall, dict]]`

Returns a new validated list with `name` args replaced where the resolver acts.

1. Domain: from the model's call. `grounding.call_domain(call.name, args)` first;
   where the args carry no domain, map the tool, e.g. `HassSetPosition` → `cover`,
   `media_player__*` → `media_player`, `vacuum__*` → `vacuum` (tool-name prefix map
   in the resolver). Keep the model's tool/domain choice; never widen to other domains.
2. Exact label hit: for that domain (and no room filter for vacuum), find exposed
   entities whose name or alias appears as a phrase in the utterance
   (`_phrase_in_utterance` on `labels(e)` tokens). Longest phrase wins.
   - Exactly one owner, differing from model's `name`: replace `args["name"]`
     with that entity's name; record in `parse_span.metadata["name_resolver"]`
     (old → new, phrase, owner count).
   - Several owners (shared alias): do not pick. Add to the clarify path — return
     the ask (existing `_Held` ask via `clarify()`/manual `Clarification` with the
     owner options, `_Held` held with options), even if the model picked one of them.
3. No exact hit: unchanged — keep the existing `is_grounded` / `clarify` behaviour.
4. Multi-call batches (`len(validated) > 1`): resolve per call only where the
   clause split is unambiguous (utterance splits on `and`/`,` into exactly
   len(calls) clauses, like the ceiling script's `clauses()`); otherwise leave the
   call as-is.

### Gaps to fix in the resolver
- Vacuum area not room-filtered: room/area mentioned ("vacuum the bedroom") names the
  area to clean, not where the vacuum sits. Do not filter vacuum candidates by room.
  Note "vacuum the X" probably maps to `HassVacuumCleanArea` with area X — the
  resolver does not change the tool; it only resolves `name` where a `name` arg
  exists.
- Partial names: "floor lamp" → Living Room Floor Lamp, "the fan" → the only fan.
  `support()` divides by the label's distinctive token count, so partial names score
  low. Add a second, stricter tier that runs only when there is no exact label hit:
  - Partial label hit: the longest utterance phrase of 2+ tokens that is a
    contiguous token run inside a label (name or alias) in the call's domain.
    Exactly one owner → resolve (trace `tier: partial`). Several owners → fall
    through to today's `is_grounded` / `clarify` unchanged (no new ask).
  - Sole device: the utterance contains the domain noun (`NOUN[domain]`, e.g.
    "fan") with no other distinctive token, and the domain has exactly one exposed
    entity → resolve to it (trace `tier: sole`).
  - Otherwise unchanged. Thresholds in `_score` / `clarify` are not touched.
- Lamp vs light: "living room lamp" should prefer an entity named "lamp" over
  "Living Room Ceiling Light". When the exact-hit phrase is unambiguous and a
  lamp/light sibling split exists, prefer the entity whose name contains the
  utttered noun ("lamp") over the generic "light" entity; if both remain, ask.

## Eval runner
In `evals/runner.py`, after `read_completion(...)` and before `score(...)`, apply
the same `resolve_names` to `turn.calls` (via a `Turn`-level transform or an
`applied=True` flag on `CaseResult`). Keep the raw model outcome as a separate
metric in `summary` (e.g. `raw_passed` alongside `passed`), and store both raw and
resolved calls in the run artifacts. Do not change the gates in `evals/scorer.py`,
the `gates` list, or any case files. Promotion score = resolved; raw visible for
regression tracking.

`evals/scorer.py` is otherwise unchanged; `evals/cli.py` unchanged.

## Tests (new files under `tests/` and `evals/tests/`, fictional names)
- Alias override: model picked neighbour, utterance says the alias → name replaced.
- Shared alias → ask (via clarify/_Held), model pick not honored.
- Name already right → unchanged (no trace override).
- No exact hit → unchanged path (is_grounded/clarify still run).
- Vacuum area case: "vacuum the mudroom" (area) does not filter candidate vacuum by room.
- Partial name: "floor lamp" resolves to the only floor lamp.
- Non-voice turn → unchanged.
Eval comparison (checkpoint output, controlled by handoff): run the resolver vs raw
on v19b checkpoint-2400 (`outcomes.jsonl`) and report right/wrong/ask/no-match both
ways. Do not change promotion case files or gates.

## Implementation slices (QWEN size gate: at most 4 files each)
1. `custom_components/sayso/name_resolver.py` + `tests/test_name_resolver.py`:
   pure `resolve_names` returning per call either a (possibly renamed) call or an
   ask with owner options; covers alias override, shared alias ask, already right,
   no hit, vacuum area, partial name, sole device, lamp vs light, multi-call split.
2. `custom_components/sayso/conversation.py` + `tests/test_name_resolver_flow.py`:
   voice-turn hook, rename recorded in `parse_span.metadata["name_resolver"]`,
   shared-alias ask through the existing `clarify`/`_Held` path, non-voice turn
   unchanged.
3. `evals/runner.py` (+ `evals/scorer.py`/`evals/cli.py` only if needed) +
   `evals/tests/test_runner_resolver.py`: resolved score as the promotion number,
   raw score kept as `raw_*` fields; resolver asks scored exactly like a model
   clarification. No gate or case-file changes.
4. Eval comparison against checkpoint-2400 `outcomes.jsonl` (lives on the llm VM;
   needs Matt's OK before any VM run).

## Verification
1. Read `custom_components/sayso/conversation.py`, `grounding.py`, `tracing.py`,
   `evals/runner.py`, `evals/scorer.py`, `evals/cli.py`, the ceiling script.
2. `ruff check .`
3. `ruff format --check .`
4. `pytest tests evals/tests --ignore=tests/test_realistic_v3.py`
5. `pytest -q satellite/sayso`
6. Ceiling comparison: resolver vs raw on checkpoint-2400, report right/wrong/ask/no-match.

## Constraints
- No code comments or docstrings in `.py`/`.sh`.
- Never weaken validation/safety/ambiguity barriers. Resolution only switches
  between exposed entities named by the user, or turns a guess into a question.
- No edits to existing test assertions.
- No real device names in tests (repo is public).
- No Co-Authored-By/AI attribution. Commit/push/PR only when Matt asks.
- PR gate: `ruff check .`, `ruff format --check .`,
  `pytest tests evals/tests --ignore=tests/test_realistic_v3.py`,
  `pytest -q satellite/sayso`.

## Open questions
- The brief names `_pool`, `_score`, `clarify`, `is_grounded`, `_Held` — all exist
  in `grounding.py` / `conversation.py` as verified. The brief's ceiling script
  calls `g.call_domain(tool, args)` — exists as `grounding.call_domain`.
- Tool→domain map entries given by the brief (`HassSetPosition` → cover,
  `media_player__*` → media_player, `vacuum__*` → vacuum) — verified as examples,
  not a complete map; the implementer must extend the map to cover every exposed
  domain, not just the three named.
- No existing public resolver primitive in `grounding.py` besides
  `is_grounded`/`clarify`; the new resolver is additive. No conflicts found.
- `evals/scorer.py` does not currently have a per-call resolved/raw split; the
  plan adds one metric, not a gate change.

## Resolver improvements (round 2)
Scope: `custom_components/sayso/name_resolver.py`, `tests/test_name_resolver.py`.
1. Keep a consistent model pick. In the partial and sole tiers, never override when
   the model's `name` is an exposed entity in the call's domain whose label tokens
   plus its area tokens cover the matched run. "bedroom lamp" with the model on
   "Reading Lamp" (area Bedroom) stays, even if "Bedroom Floor Lamp" exists.
2. Area-aware partial matching. A candidate's area tokens count toward covering
   the run, so "bedroom lamp" ties Reading Lamp (Bedroom) with Bedroom Floor Lamp,
   and the tie falls through unchanged instead of renaming to the one with the
   area word in its name.
3. Tool-to-domain map built from real tool names. Check `_TOOL_DOMAIN` against the
   tool names the integration actually exposes (schema artifact / sayso_contract
   tool_schema); drop entries that do not exist and add missing domain-specific
   tools. Never guess a domain for a tool with no fixed domain.
Exact tier and the shared-alias ask stay unchanged.
Verification: new tests for 1 and 2, the full gate, and the checkpoint-2400 replay
once the outcomes file is available.

## Checkpoint replay (scratch, not committed)
`evals/results/handoff/replay.py <run_dir>` replays a stored eval run
(`outcomes.jsonl` + `raw/<case_id>.json`) through the real `evaluate()` path with
a replay adapter that serves the stored completions, so raw and resolved scores
come from the same scorer. It prints raw vs resolved pass counts overall and per
category, the cases that flip each way, and per-call entity verdicts
(right/wrong/ask/no-match) for name-bearing action calls. If `raw/` is missing it
falls back to the calls stored in `outcomes.jsonl`. It lives under gitignored
`evals/results/` because it is a one-off measurement, not a product tool.
