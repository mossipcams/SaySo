# Plan: Koda phonics conservative rescue

## Goal

When the Moonshine-based Koda check rejects a wake (`score < threshold`), optionally
rescore a fixed 1.4 s causal clip with Alkove phonics and accept the wake only under
conservative rules. Moonshine scoring and thresholds stay unchanged. Rescue is a
second chance after reject, not a replacement verifier.

## Changed files

| Path | Role |
|------|------|
| `satellite/sayso/wake/koda_rescue_load.py` | Bundle load, clip build, `KodaRescue` scoring and `conservative()` |
| `satellite/sayso/wake/koda_check.py` | Rescue on the reject path (`_ReadTrack`, `_try_rescue`, `load_koda_check`) |
| `satellite/sayso/wake/test_koda_rescue.py` | Unit tests with mocks only (no onnx or alkove wheel in tree) |
| `docs/PLAN_KODA_RESCUE.md` | This plan and offline runbook |

No changes under `tests/`, satellite models, CI gates, or packaged binary assets in the PR.

## Runtime behavior

1. `load_koda_check` loads Moonshine as today, then calls `load_koda_rescue` on
   `koda_rescue_v061` beside `koda_check.py`. That entry may be a normal directory
   or a symlink to a compatible bundle tree. The bundle is optional and is not
   shipped in this PR. There is no config toggle. Presence of a loadable `vendor/`
   tree enables rescue.
2. On reject, `_try_rescue` builds a 22400-sample clip via `build_causal_clip`, runs
   `score_clip`, and accepts if `conservative(labial_veto_pass, alk)` is true.
3. `conservative` accepts when labial veto would have passed Moonshine and Koda beats
   `bo` and `po` at the best frame. Otherwise it requires `k_max >= -1.2` and Koda
   beats all rivals at that frame.
4. Missing `vendor/` returns `None` silently and leaves the original decision
   unchanged. A load exception logs `rescue unavailable` and also leaves it
   unchanged. Rescue scoring failures keep the original reject (fail closed on rescue,
   fail open on Moonshine errors as before).

## Offline bundle runbook (optional, Pi ARM64)

Build on an ARM64 host that matches the satellite (for example a Pi-class aarch64
Linux machine) with network access. Wheels built for x86_64 use the wrong ABI on the
satellite. Copy the finished directory to the satellite out of band. Do not commit
wheels or model blobs to git.

Use a Python environment on that ARM64 host with NumPy already installed. The same
interpreter supports `pip install --no-deps` into `vendor/` and online cache priming.

1. **Layout** (name fixed in code as `koda_rescue_v061`, resolved next to `koda_check.py`):

   ```text
   koda_rescue_v061/
     vendor/          pip --target tree with alkove==0.6.1 (Pi ABI)
     cache/           primed Hugging Face / Alkove assets
   ```

2. **Vendor alkove** on the matching ARM64 build host:

   ```bash
   python3 -m pip install 'alkove==0.6.1' --target koda_rescue_v061/vendor --no-deps
   ```

   If import fails at runtime, add any required deps into the same `--target` tree.

3. **Prime cache** (online once, `download=False` at runtime on the satellite):

   ```bash
   PYTHONPATH=koda_rescue_v061/vendor python3 -c "
   import alkove
   alkove.Models.load(['spot','lex'], langs=['en'], cache='koda_rescue_v061/cache', download=True)
   "
   ```

   Under content-hash subdirectories of `cache/`, confirm these four files exist
   before going offline.

   - `alkove-spot-1.alk`
   - `alkove-spot-1-en.alk`
   - `alkove-lex-1-en.alk`
   - `alkove-cue-1.alk`

   On the same build host, run `alkove.Models.load` with `download=False` against that
   `cache/` path. Fix a missing file or hash mismatch before syncing to the satellite.

4. **Deploy** sync the whole `koda_rescue_v061` tree with the satellite package.
   Exclude `vendor` and `cache` from untrusted sync overwrite (read-only mount or
   checksum verify after copy). Restart `sayso-satellite` after update.

5. **Rollback** remove or rename `koda_rescue_v061`. Moonshine-only behavior returns
   on next process start. There is no config toggle. Keep the previous bundle
   directory until a release is verified.

6. **Verify on device** (no extra audio upload) check logs for
   `Koda phonics conservative rescue enabled` at startup when rescue loads. A missing
   bundle is silent and the check still runs without rescue. Only a load exception logs
   `rescue unavailable`.

## Verification

| Step | Command |
|------|---------|
| Focused rescue tests | `pytest -q -p no:homeassistant satellite/sayso/wake/test_koda_rescue.py` |
| Satellite suite | `pytest -q -p no:homeassistant satellite/sayso` |
| Repo gate | `scripts/check` (Python 3.14, homeassistant test extras) |

AST of formatted `koda_check.py` / `koda_rescue_load.py` must match deployed release
modules (conservative verifier parity).

## Risks

- Wrong ABI wheel on Pi leaves rescue unloadable (`None`) and the wake path unchanged.
- Incomplete cache with `download=False` fails rescue load at startup only.
- Conservative rescue may increase false accepts on real audio. Deployment observed
  roughly 150 ms extra work per Moonshine rejection on Pi-class hardware. Mock and
  offline tests do not bound on-device false-accept rate.