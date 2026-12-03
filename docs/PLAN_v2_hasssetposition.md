# Plan: add HassSetPosition to the pinned v2 training tool schema

## Scope
- Add HA 2026.11's `HassSetPosition` tool to `schemas/sayso-tool-schema-v2.json`:
  in the flat `tools` list (sorted position consistent with the file) and in a new
  `cover` group under `tool_catalog_by_device_type`.
- Recompute `schema_fingerprint` with `scripts/generate_sayso_tool_schema.py`
  `schema_fingerprint()`.
- Leave `schemas/sayso-tool-schema-v1.json` unchanged.
- Update other copies/tests of the v2 artifact only so they include HassSetPosition
  (for example `training/fixtures/sayso_tool_schema_v2.json`, catalog tests,
  locked-artifact checks). Never loosen assertions.

## Files to touch
- `schemas/sayso-tool-schema-v2.json`
- any in-repo copy of the v2 artifact and the tests pinning its contents/fingerprint
- this plan

## Reference
- Patch: `~/.claude/handoffs/sayso-v2-setposition.patch` (from f854c8c; fingerprint there is not trusted)
- Tool definition source: `schemas/ha-2026.11.1-tools.json` `intent__HassSetPosition`

## Verification
- v2 fingerprint equals `schema_fingerprint()` over its tools
- `git diff --quiet schemas/sayso-tool-schema-v1.json`
- `ruff check .`, `ruff format --check .`
- `pytest tests evals/tests --ignore=tests/test_realistic_v3.py`
- `pytest -q satellite/sayso`
- Commit, push `ajax/v2-schema-hasssetposition`, `gh pr create`
