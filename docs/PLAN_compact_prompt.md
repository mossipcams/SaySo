# Plan: `prompt_format: compact`

Adds a config option `prompt_format` with values `sayso` (default, unchanged
behavior) and `compact` (SaySo's compact device-list prompt). The layout was
informed by a comparison against home-llm's prompt on the 530-case promotion
suite; nothing else in the repo references it.

## Scope

- `custom_components/sayso`: `compact_prompt.py` (renderer and plain-tool
  mapping), `conversation.py`, `inference.py`, `const.py`, `config_flow.py`,
  `strings.json`, `translations/en.json`, `sayso_contract.py` export.
- `evals/`: `cli.py --prompt-format compact`, `runner.py`.
- `tests/` and `evals/tests/`: renamed to `test_compact_prompt*`.
- No live Home Assistant config change, no deploy, no new dependencies.

## Format (compact)

`render_system_prompt(devices, area_context_text)` returns lines joined with
`\n`:

```text
You are SaySo, a voice assistant that controls the devices in this home.
Use a tool for every action and for every question about a device's current state.
Use device and area names exactly as listed. If a request could mean more than one listed device, ask which one.
Devices:
## Kitchen
- Kitchen Counter Lights (light)
- Coffee Maker (switch)
## Living Room
- Living Room Fan (fan), also called: ceiling fan, the fan
## No area
- Hallway Light (light)
Area context:
satellite_area: Kitchen
target_area: Kitchen
target_area_source: satellite
```

Rules:

- Area headings `## {area}` sorted by area name casefold. Devices with no
  area go last under `## No area`; the heading is omitted when there are none.
- Within an area, devices sorted by `(domain, name.casefold())`.
  The handoff example lists Coffee Maker (switch) before Kitchen Counter
  Lights (light); that contradicts this rule, so the rule wins and the example
  above shows the rendered order.
- Device line `- {name} ({domain})`, plus `, also called: {aliases}` when the
  entity has aliases (sorted casefold, joined by `, `). Aliases share the
  device's line.
- No entity_id, no state, no attributes, no time/date line, no `User
  instruction:`, no quotes around names.
- The `Area context:` block is `area_context.render_area_context` output,
  last in the prompt.

Kept from the comparison: one line per device under area headings, the domain
on each line, plain tool names with `strict: true`, and the unchanged
`Area context:` block.

## Tools

Unchanged from the first revision: plain names (strip `namespace__`), sorted
by plain name, `strict: true`, sent through the request `tools` field only.
Namespaced tool names are mapped back before `tool_contract` validation;
unknown plain names still fail `unknown_tool`.

## Slices

1. Renderer: `compact_prompt.py` with `render_system_prompt(devices,
   area_context_text)`, plain-tool helpers, re-export from `sayso_contract`.
   Test `tests/test_compact_prompt.py` pins the rendered prompt byte-for-byte
   for the handoff example with an apostrophe name (`Jamie's Bedside Lamp`).
2. Runtime: `const.py` value `compact`, config flow options with a
   "Compact device list" label, `strings.json` and `translations/en.json`,
   `conversation.py` renders with the shared renderer. Test
   `tests/test_compact_prompt_runtime.py` pins the exposed-home prompt.
   `sayso` output stays byte-identical.
3. Evals: `evals/runner.py` renders compact cases with the shared renderer;
   `evals/cli.py --prompt-format compact`; test in
   `evals/tests/test_compact_prompt_eval.py`.
4. Verification and PR revision: `scripts/check`, a single commit pushed to
   PR #243 (no force push), PR title and body updated.

## Verification

- `scripts/check` (ruff check, ruff format check, pytest for `tests` and
  `evals/tests`, satellite tests).
- `rg -i 'home-?llm' --hidden -g '!.git'` matches only the sentence in this
  plan.
- `tests/test_no_comments.py` and `tests/test_architecture_boundaries.py`
  pass as part of the gate.
- `prompt_format: sayso` output is unchanged; the existing sayso tests
  continue to pass without edits.
