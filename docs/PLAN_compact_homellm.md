# Plan: `prompt_format: compact` renders the trained home-llm prompt

Replaces the r2 compact rendering from PR #243 (0d93691) with the exact prompt
the best model (v18 retrained, 423/530 promotion) was trained and scored with.
Option name stays `compact`; code, options, and UI never say "home-llm". Only
this plan, the CHANGELOG, and the PR body mention the origin.

## Source of truth

- Reference renderer: `evals/results/homellm_handoff/training_homellm_format.py`
- Goldens: `evals/results/homellm_handoff/homellm_goldens.jsonl` (546 rows)
- Spec: `evals/results/homellm_handoff/sayso-homellm-revert.md`

Verified before this plan was written: the reference `render_system_prompt`
applied to `home["entities"]`, with fixture `state` kept (fixture states such as
`on`, `idle`, `heat_cool` appear in goldens), reproduces 546/546 golden system
messages. Adding `context_entities` breaks the 16 context rows, so context
entities are excluded.

## Scope

Files to touch (nothing else):

- `custom_components/sayso/compact_prompt.py`: port of the reference renderer,
  HA-free.
- `custom_components/sayso/conversation.py`: runtime compact system prompt uses
  every exposed grounding entity, real local date line, no area context.
- `sayso_contract.py`: unchanged re-export (`compact_prompt` already exported).
- `evals/runner.py`: compact branch renders the trained prompt over
  `home["entities"]` with the pinned date line; r2 `_compact_devices` removed.
- `evals/tests/fixtures/compact_goldens.jsonl`: about 25 golden rows, sampled
  across households and categories.
- `evals/tests/test_compact_prompt_eval.py`: fixture equality for messages and
  tools; keep tool, scorer, unknown-name, and sayso-default tests.
- `tests/test_compact_prompt.py`: r2 tests removed; tests for the new renderer,
  date line, plain tool specs, names, and contract export.
- `tests/test_compact_prompt_runtime.py`: expected compact system string
  updated (no area block, persona text, pinned-time date line).
- `CHANGELOG.md`: entry.
- `docs/PLAN_compact_prompt.md`: deleted (describes only r2).
- `docs/PLAN_compact_homellm.md`: this file.

Not touched: `inference.py` (compact already sends tools through the chat
template and skips `tools_before_area_messages`), `const.py`,
`config_flow.py`, `strings.json`, `translations/en.json` (outside allowed scope;
the label "Compact device list" stays), `ARCHITECTURE.md` (no boundary,
ownership, or invariant changes), `evals/cli.py` (already accepts `compact`),
`evals/cases`, suite counts.

## Public API of `compact_prompt`

- `current_date_line(moment: datetime) -> str`: the sentence
  `The current time and date is %I:%M %p on %A %B %d, %Y`. Runtime passes
  `dt_util.now()`; evals pass `datetime(2026, 1, 1, 12, 0)`.
- `render_system_prompt(home: Mapping, date_line: str) -> str`: persona line,
  `Devices:`, no-area entities first (`entity_id 'Name' = state`, `;attr` only
  when attributes exist), then `## Area: X` groups sorted by area, then the date
  line and `User instruction:`. Entities sorted by `(domain, slugify(name))`;
  aliases repeat as their own lines.
- `plain_name(name: str) -> str`: text after the last `__`.
- `plain_tool_specs(tools) -> list[dict]`: reference tool shape
  (`{type, function: {name, description or "", parameters, strict: True}}`),
  sorted by plain name. The reference function name `home_llm_tools` is not
  used, to keep the home-llm name out of code.
- `plain_to_namespaced(tools) -> dict[str, str]`: unchanged, used for mapping
  plain tool names back before validation.
- `strip_tool_namespaces(text, tools) -> str`: unchanged.

## Runtime

- Messages: `[system: render_system_prompt({"entities": ...}, current_date_line(dt_util.now())), user: utterance]`.
- Entities: `_grounding_home(...).entities` (already filtered by exposure; includes
  `script.*`). States are not passed, so they render `unknown`.
- No `Area context:` block in compact mode. Resolver and target_area logic
  stay unchanged; `build_area_context` still runs for the trace and resolver.
- Plain tool names map to namespaced names before validation (existing path).

## Evals

- `render_case(case, prompt_format="compact")` renders from `home["entities"]`
  with the pinned date line `current_date_line(datetime(2026, 1, 1, 12, 0))`.
- Tools: `plain_tool_specs(production_catalog(...))`, as in the goldens.
- `evaluate` unchanged; compact still maps plain calls via `tool_name_map`.

## Verification

1. Local 546/546 comparison: a script in /tmp (not committed) runs
   `render_case(case, prompt_format="compact")` for every golden row and
   compares `messages` and `tools`. Expected output: `546/546 identical`.
2. `evals/tests/test_compact_prompt_eval.py`: fixture rows equal render output.
3. `tests/test_compact_prompt.py`: handwritten expected renders, date line,
   plain names, tool specs, contract export without HA.
4. `tests/test_compact_prompt_runtime.py`: the compact system prompt sent to
   llama.cpp under a frozen noon-local clock.
5. Gate: `scripts/check` (ruff, pytest over `tests` and `evals/tests`, satellite
   tests) using the venv at `~/.cache/sayso-venvs/ha-2026.11` (HA 2026.8.3,
   never repinned).
6. `tests/test_no_comments.py` and `ruff` must pass for the changed files.

## Stop conditions

- A golden row fails byte equality after the port: stop and report the diff.
- Completing the change needs a file outside the scope above: stop and report.
