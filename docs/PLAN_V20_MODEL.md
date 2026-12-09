# Plan: ship SaySo LFM v20 with the compact prompt as default

## Scope

- Default embedded model becomes `SaySo-LFM-v20-350M-Q4_K_M.gguf` (release `model-v5`,
  229313632 bytes, sha256 `72afbfaf1ac11403d6ebb11e02bcc6425de7286096700763cdc036b5520ee841`).
- `DEFAULT_PROMPT_FORMAT` becomes `compact`.
- Model/prompt coupling: v20 is always prompted with `compact`; models trained on the
  `sayso` prompt (v11, v7, ...) keep `sayso`. An upgraded install on the default model with a
  stored `prompt_format: sayso` must not run v20 with `sayso`; an explicitly chosen older model
  must not get `compact`.
- Mechanism: smallest correct one after reading how options flow through `config_flow.py` and
  `conversation.py` (preferred: per-model prompt format on the catalog entry, applied when the
  model is a catalog model; options migration only if that cannot cover the upgrade case).
- Docs: README/docs that name the default model or prompt format. No CHANGELOG edits
  (release-please). The option is called `compact`, not "home-llm prompt".

## Files to touch

- `custom_components/sayso/const.py` (defaults, catalog entry with prompt format)
- `custom_components/sayso/conversation.py` and/or `config_flow.py` (coupling)
- `custom_components/sayso/__init__.py` only if a migration is chosen
- `tests/` (existing test modules for const/config flow/conversation)
- `README.md`, `docs/` mentions of default model / prompt format

## Verification

- Tests: new defaults; fresh install gets v20 + `compact`; upgraded install with stored
  `sayso` + default model gets `compact`; explicit older model keeps `sayso`.
- `scripts/check` passes.
- PR `feat(model): ship SaySo LFM v20 with the compact prompt as default`, body with eval
  numbers, asset URL + sha, mechanism rationale, and the `wrong_target_area` weakness. No merge.
