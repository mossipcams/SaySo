# Plan: Koda phonics conservative rescue

## Goal

When the Moonshine-based Koda check rejects a wake (`score < threshold`), optionally
rescore a fixed 1.4 s causal clip with Alkove phonics and accept the wake only under
conservative rules. Moonshine scoring and thresholds stay unchanged; rescue is a
second chance, not a replacement verifier.

## Scope (four paths only)

| Path | Action |
|------|--------|
| `satellite/sayso/wake/koda_rescue_load.py` | New: bundle load, clip build, `KodaRescue` scoring and `conservative()` |
| `satellite/sayso/wake/koda_check.py` | Wire rescue into reject path (`_ReadTrack`, `_try_rescue`, `load_koda_check`) |
| `satellite/sayso/wake/test_koda_rescue.py` | New unit tests (mocks only, no onnx/alkove wheel in tree) |
| `docs/PLAN_KODA_RESCUE.md` | This plan and offline runbook |

No changes under `tests/`, satellite models, CI gates, or packaged binary assets in the PR.

## Runtime behavior

1. `load_koda_check` loads Moonshine as today, then `load_koda_rescue` from
   `koda_rescue_v061` in the resolved wake package directory (not shipped
   in this PR; no config toggle — presence of the bundle enables rescue).
2. On reject, `_try_rescue` builds a 22400-sample clip via `build_causal_clip`, runs
   `score_clip`, and accepts if `conservative(labial_veto_pass, alk)` is true.
3. `conservative`: if labial veto would have passed Moonshine, accept when Koda beats
   `bo` and `po` at the best frame; else require `k_max >= -1.2` and Koda beats all
   rivals at that frame.
4. A missing `vendor/` returns `None` silently and leaves the original decision
   unchanged; a load exception logs `rescue unavailable` and also leaves it
   unchanged. Rescue scoring failures likewise keep the original reject
   (fail closed on rescue, fail open on Moonshine errors as before).

## Offline bundle runbook (optional, Pi ARM64)

Build on an ARM64 host matching the satellite (e.g. a Pi-class aarch64
Linux host) with network access; a wheel vendored on x86_64 has the wrong
ABI for the satellite. Copy the directory to the satellite out of band.
Do not commit wheels or model blobs to git.

1. **Layout** (under the wake package, name fixed in code as `koda_rescue_v061`):

   ```text
   koda_rescue_v061/
     vendor/          # pip --target tree containing alkove==0.6.1 (Pi ABI)
     cache/           # primed Hugging Face / Alkove assets (four files, see below)
   ```

2. **Vendor alkove** on the matching ARM64 build host:

   ```bash
   python3 -m pip install 'alkove==0.6.1' --target koda_rescue_v061/vendor --no-deps
   ```

   Install any required deps the wheel does not vendor into the same `--target` if import
   fails at runtime.

3. **Prime cache** (online once; `download=False` at runtime):

   ```bash
   PYTHONPATH=koda_rescue_v061/vendor python3 -c "
   import alkove
   alkove.Models.load(['spot','lex'], langs=['en'], cache='koda_rescue_v061/cache', download=True)
   "
   ```

   Confirm all four expected asset files exist under `cache/` before going offline.

4. **Deploy**: sync the whole `koda_rescue_v061` tree with the satellite package.
   Exclude `vendor` and `cache` from untrusted sync overwrite (read-only mount or
   checksum verify after copy). Restart `sayso-satellite` after update.

5. **Rollback**: remove or rename `koda_rescue_v061`; Moonshine-only behavior
   returns on next process start (there is no config toggle). Keep the
   previous bundle directory until a release is verified.

6. **Verify on device** (no extra audio upload): check logs for
   `Koda phonics conservative rescue enabled` at startup. A missing bundle
   is silent and the check still runs without rescue; only a load exception
   logs `rescue unavailable`.

## Verification

| Step | Command |
|------|---------|
| Focused rescue tests | `pytest -q -p no:homeassistant satellite/sayso/wake/test_koda_rescue.py` |
| Satellite suite | `pytest -q -p no:homeassistant satellite/sayso` |
| Repo gate | `scripts/check` (Python 3.14, homeassistant test extras) |

AST of formatted `koda_check.py` / `koda_rescue_load.py` must match deployed release
modules (conservative verifier parity).

## Risks

- Wrong ABI wheel on Pi → rescue load returns `None`; wake path unchanged.
- Incomplete cache with `download=False` → load fails at startup for rescue only.
- Symlink `koda_rescue_v061` must exist on deployed hosts; PR documents layout only.