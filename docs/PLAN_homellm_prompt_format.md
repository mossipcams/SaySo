# Plan: `prompt_format: homellm`

Source spec: handoff `sayso-homellm-prompt-format.md` (format spec copied below
in the acceptance list; it is byte-exact and authoritative).

## Scope

Add a config option `prompt_format` (`sayso` default, unchanged behavior;
`homellm` new). One shared renderer is used by the runtime, `evals/`, and
sayso-training (through `sayso_contract`). No live HA config change, no deploy.

## Format (homellm)

System message lines joined with `\n`:

1. `You are 'Al', a helpful AI Assistant that controls the devices in a house. Complete the following task as instructed with the information provided only.`
2. `Devices:`
3. Device lines. `slug(t) = re.sub(r"[^a-z0-9]+", "_", t.casefold()).strip("_")`,
   `entity_id = f"{domain}.{slug(name)}"`, sorted by `(domain, slug(name))`.
   One line per name and per alias (same entity_id). State `unknown` unless
   given. Attributes: values of `rgb_color, brightness, temperature, humidity,
   fan_mode, media_title, volume_level, item, wind_speed` when present.
   - no-area devices first: `{entity_id} '{name}' = {state}` + `";" + attr` per attribute
   - then area devices, stable-sorted by area name, `## Area: {area}` header
     on each area change, lines `{entity_id} '{name}' = {state};{";".join(attrs)}`
4. `The current time and date is {time}` (`%I:%M %p on %A %B %d, %Y`;
   training pins `12:00 PM on Thursday January 01, 2026`).
5. `area_context.render_area_context` output unchanged.
6. `User instruction:`

Tools: plain names (strip `namespace__`), sorted by plain name, each
`{"type":"function","function":{"name","description","parameters","strict":true}}`,
sent via request `tools` only (nothing inlined; `tools_before_area_messages`
inlines nothing in homellm mode). Tool-result content: namespaced names
replaced by plain. Model plain-name calls map to the offered namespaced tool
before `tool_contract` validation; unknown plain names still fail
`unknown_tool`.

## Slices (each builds and tests on its own)

1. Renderer: new `custom_components/sayso/homellm_format.py` (slug, device
   lines, system prompt, plain tool specs, plain↔namespaced mapping),
   re-export from `sayso_contract.py`, test `tests/test_homellm_format.py`
   pinning the system prompt byte-for-byte for a fixture home with an
   unassigned device, two areas, and an aliased entity.
2. Runtime option + prompt: `const.py`, `config_flow.py` (+ `strings.json` /
   translations if the flow needs labels), the module that assembles the
   request messages/tools; home data from exposed entities (name, aliases,
   domain, area name). Test that `sayso` output is unchanged and `homellm`
   uses the renderer.
3. Tool-name mapping in the runtime before `tool_contract` validation and in
   tool-result content. Test: plain call maps and validates; unknown plain
   name fails `unknown_tool`.
4. Evals: `evals/runner.py` renders a case in homellm mode with the shared
   renderer (fixture home + area context, plain tools); `evals/scorer.py`
   maps plain names to offered namespaced ones in that mode; test in
   `evals/tests/`.
5. PR: `scripts/check` passes, commit, push, `gh pr create`.

## Verification

- Existing tests pass untouched (`sayso` unchanged).
- New pinned tests above.
- `tests/test_no_comments.py`, `tests/test_architecture_boundaries.py`.
- `scripts/check` (full local gate) before the PR.
