# Plan: move the satellite to LVA v2.2.1

Status: slices A-G done; slice F (removal of overlay code that v2.2.1 covers, sections 6.1 and 9) is this change.

## Evidence conventions

- LVA v2.2.1 is cloned read-only at `/tmp/lva-v221` (`git clone --depth 1 --branch v2.2.1`, HEAD `a9363adc83906b06fe9829e9a89f37b4922293fb`). Cited as `LVA <path>:<line>`, paths relative to the `linux_voice_assistant/` package unless shown otherwise.
- LVA v1.1.18 is cloned read-only at `/tmp/lva-v1118` (HEAD `b55d36af522c263eeed4e023d6ebf30da47e4710`, the SHA in `satellite/uv.lock:377`). Cited as `v1.1.18 <path>:<line>`.
- Overlay citations are `satellite/...:<line>` from this worktree.
- LVA was not run or imported. Only file reads, `git apply --check`, and GNU `patch --dry-run` on a scratch copy were used.
- Not run in this planning pass: `pytest -q -p no:homeassistant satellite/sayso` (the sandbox denied it), `uv lock --check` (would build LVA metadata, which is outside the read-only rule), and `scripts/check`. The implementer must record a baseline for all three before slice 1.

## 1. Scope

In scope:

- Bump the `linux-voice-assistant` pin from `v1.1.18` to `v2.2.1` (`satellite/pyproject.toml:28`, lock entry `satellite/uv.lock:375-377`).
- Re-port the overlay to LVA v2.2.1 structure. The v2.2.1 wake and pipeline code moved out of `VoiceSatelliteProtocol` into `pipeline/`.
- Rewrite both patches against v2.2.1 anchors.
- Keep every existing safety, ambiguity, and capability barrier. This plan is about the audio and wake path only. The SaySo HA integration, eval suites, and llama.cpp path are untouched.

Out of scope:

- Deploying to the Pi. The steps are documented, not run.
- Changing the wake model, Koda, or STT.
- Changing `ARCHITECTURE.md`. The invariant (processed-PCM external hook, LVA owns capture and HA transport) still holds in v2.2.1; see open question 12.

Rules that bind this work:

- `AGENTS.md`: no code comments or docstrings in `.py` or `.sh`. Extend existing tests. Use `rg` and `ast-grep` for code search.
- Global test rule: never delete or weaken assertions. Fix the implementation, not the tests. This conflicts with some v1-shaped fixtures; see open question 1.
- Precedent `docs/PLAN_lva_1_1_18.md:43-64`: patches must apply to a depth-1 checkout exactly as CI does, and only the LVA entry changes in the lock. The second half is contradicted by v2.2.1 (section 8).

## 2. Files to touch

| File | Slice | Change |
|---|---|---|
| `satellite/pyproject.toml` | 3 | Tag `v2.2.1`. Override handling (section 8). |
| `satellite/uv.lock` | 3 | Regenerated for the new tag. Not hand-edited. |
| `satellite/patches/0001-sayso-stable-device-name.patch` | 2 | Rewrite against v2.2.1 anchors. |
| `satellite/patches/0002-lva-external-wake-provider.patch` | 2 | Rewrite against v2.2.1 anchors. |
| `satellite/sayso/launcher.py` | 2 | Argv: keep `--device-name`, `--disable-built-in-wake-word`. Add `--enable-sendspin-bridge 0` only if approved (open question 2). |
| `satellite/sayso/test_launcher.py` | 2 | Update the patch-0002 hunk-text fixtures. Assertions kept. |
| `satellite/sayso/test_lva_compat.py` | 1, 4 | New real-import tests (slice 1). Pipeline-shaped fixtures (slice 4). Existing tests not removed. |
| `satellite/sayso/events.py` | 4, 8 | Install hooks on `StandardPipeline` and `WakeWordVerificationPipeline`, not on the protocol. Slice 8 removes redundant hooks, if approved. |
| `satellite/sayso/test_events.py` | 4 | Fixtures only. |
| `satellite/sayso/test_wake_gating.py` | 4 | Fixtures only. |
| `satellite/sayso/process_audio.py` | 5 | 4-arg wrapper; `microphone.ReconnectingRecorder` target. |
| `satellite/sayso/wake/hook.py` | 5 | `satellite.pipeline.handle_audio`, `satellite.pipeline.wakeup`, `satellite.pipeline.active`. |
| `satellite/sayso/test_process_audio.py` | 5 | Fixtures and the 4-arg signature. |
| `satellite/sayso/test_koda_reject.py` | 5 | Fixtures only. |
| `satellite/sayso/test_audio_settings.py` | 8 | Only if the audio-settings hook is removed and the user approves retiring its tests. |
| `satellite/README.md` | 9 | Patch 0002 description (line 63) and the "CI applies patches" note. |
| `.github/workflows/ci.yml` | 10 | Only if approved (open question 7). |

Not expected to change: `satellite/sayso/playback.py`, `satellite/sayso/cli.py`, `satellite/sayso/wake/buffer.py`, `satellite/sayso/wake/stt_capture.py`, `satellite/sayso/wake/koda_check.py`, `satellite/sayso/wake/koda_stream.py`, `satellite/sayso/wake_led.py`, `satellite/systemd/sayso-satellite.service`, `satellite/bin/sayso-satellite`. Each is confirmed to have no direct LVA import or a shape that still matches v2.2.1 (sections 4 and 10).

## 3. Ordered implementation slices

Each slice touches at most four files and has its own verification. Slices run in order. Slice 1 is test-only and is the first thing to land.

**Slice 0 (gate, no files):** record the baseline. Run `scripts/check`, `pytest -q -p no:homeassistant satellite/sayso`, and `uv lock --check` (in `satellite/`) on the current branch. Record counts. Confirm open questions 1-4 before editing.

**Slice 1: real-import compatibility tests (1 file).** `satellite/sayso/test_lva_compat.py` (new tests only).
- Install LVA v2.2.1 into a throwaway venv outside the repo. Run the new tests. They pass for LVA-side symbols and signatures.
- Run the same tests against an installed v1.1.18. The moved names (`process_audio` arity, `ReconnectingRecorder`, pipeline methods) must fail. This proves the tests can detect the change.
- Verification: `CI=1 pytest -q satellite/sayso/test_lva_compat.py -rs` in that venv, with no skips.

**Slice 2: patches and launcher (4 files).** `patches/0001`, `patches/0002`, `launcher.py`, `test_launcher.py`.
- Rewrite both patches (section 5). Keep the `events.py` shim and the `external_wake.py` new file: both already apply to v2.2.1.
- Update the patch-0002 fixtures in `test_launcher.py` (the stop-word tests exec the hunk body from the patch file; see section 10). Assertions kept.
- Verification: fresh depth-1 clone of v2.2.1, `git apply --verbose` of 0001 then 0002 (exit 0 each). `python -m py_compile` on the patched `__main__.py`, `models.py`, `microphone.py` in the scratch tree (compile-level only, no import). `pytest -q -p no:homeassistant satellite/sayso/test_launcher.py`.

**Slice 3: pin and lock (2 files).** `satellite/pyproject.toml`, `satellite/uv.lock`.
- Set `tag = "v2.2.1"`. Resolve the override (open question 5).
- `cd satellite && uv lock --upgrade-package linux-voice-assistant`. The `uv` binary is at `/Users/matt/.local/bin/uv` (not on `PATH` in the agent shell).
- Verification: `uv lock --check` in `satellite/`. The CI SHA parse from `.github/workflows/ci.yml` (the `lva_pin` step) still returns a 40-hex SHA. `git diff --stat satellite/uv.lock` should show only LVA plus the transitive pins it requires (section 8), nothing unrelated.

**Slice 4: pipeline-level hooks (4 files).** `events.py`, `test_events.py`, `test_wake_gating.py`, `test_lva_compat.py`.
- Install `handle_voice_event`, `_tts_finished`, `handle_audio`, `wakeup`, and the stop replacement on `StandardPipeline` and `WakeWordVerificationPipeline` (section 4 rows 11-16). Remove the protocol-level assignments that read attributes v2.2.1 no longer has.
- Keep `protocol.send_messages`, `protocol.handle_message`, and the `_sayso_*` helpers on the protocol. They are overlay-owned, and the pipeline reaches the protocol through `self._connection` (`LVA satellite.py:423`).
- Verification: `pytest -q -p no:homeassistant satellite/sayso/test_events.py satellite/sayso/test_wake_gating.py`. The compat tests from slice 1 must pass against v2.2.1.

**Slice 5: wake feed and process_audio wrapper (4 files).** `process_audio.py`, `wake/hook.py`, `test_process_audio.py`, `test_koda_reject.py`.
- `install_native_rate_capture` wrapper accepts `(state, mic, blocksize, microphone_activity)` and forwards all four (`process_audio.py:189-198`).
- The refresh patch targets `linux_voice_assistant.microphone.ReconnectingRecorder` (`process_audio.py:202-212` today reads `lva_main._ReconnectingRecorder`, which silently returns `None` on v2.2.1).
- `hook.py:146-147, 181, 185, 212, 235` move to `satellite.pipeline.*`. Each `hasattr`/`getattr` guard gets a test that fails when the attribute is missing, because these guards silently drop audio.
- Verification: the new tests above, plus `pytest -q -p no:homeassistant satellite/sayso/test_process_audio.py satellite/sayso/test_koda_reject.py`.

**Slice 6: verification-only modules (0 files expected).** `test_voice_cycle.py`, `test_stt_tap.py`, `test_wake_word_audio.py`, `test_tracing.py`, `test_cli.py`, `test_playback.py`. These stub `linux_voice_assistant.events`, `.player.libmpv`, `.mpv_player`, or the `LVAEvent` names. All of those still resolve in v2.2.1 (section 4). Run them; edit only if they fail.

**Slice 7: full gate.** `scripts/check` and `pytest -q -p no:homeassistant satellite/sayso` green. `ruff format --check .` on the new test code.

**Slice 8 (conditional, needs approval): redundant overlay code (2 files).** `events.py` and `test_audio_settings.py`.
- Remove `_with_unity_audio_settings` and the `WAKE_WORD_AUDIO_FEATURE` `__init__` patch, and retire the three tests that assert them. Only after the user approves retiring those assertions (section 6).

**Slice 9: docs (1 file).** `satellite/README.md`. Patch 0002 description, the pin, and the "CI applies patches" note. `ARCHITECTURE.md` changes only if an invariant changes; none is planned.

**Slice 10 (conditional, needs approval): CI (1 file).** `.github/workflows/ci.yml` to install LVA and `libmpv` for the real-import test (section 9, open question 7).

**Slice 11 (manual, not in this plan's scope to run): Pi deploy.** Section 11.

## 4. Import map

Every `linux_voice_assistant` symbol the overlay imports, references as a string, or attribute-accesses. Test stubs are in the last group. "Status" is the required action.

| # | Symbol as used | Overlay use | v1.1.18 | v2.2.1 | Status |
|---|---|---|---|---|---|
| 1 | `linux_voice_assistant.events.LVAEvent` | `satellite/sayso/events.py:158` | `events.py` absent; `LVAEvent` at `v1.1.18 peripheral_api.py:141` (shim created by patch 0002) | No `events.py`. Re-exported from `LVA peripheral_api/__init__.py:4` (`from .v1 import LVACommand, LVAEvent`) | Keep the shim (patch 0002). It still resolves. |
| 2 | `LVAEvent.WAKE_WORD_DETECTED` | `events.py:257`; `hook.py` via events | `v1.1.18 peripheral_api.py:144` | `LVA peripheral_api/v1/api.py:177` (`"wake_word_detected"`) | Same value. OK. |
| 3 | `LVAEvent.IDLE` | `events.py:466` | `v1.1.18 peripheral_api.py:153` | `LVA peripheral_api/v1/api.py:188` (`"idle"`) | Same value. OK. |
| 4 | `linux_voice_assistant.__main__` (module) | `satellite/sayso/launcher.py:158` | `v1.1.18 __main__.py` | `LVA __main__.py`; `run()` guarded by `if __name__ == "__main__"` at `:1079` | Importable. Import is side-effect free apart from module-level imports. |
| 5 | `lva_main.run` | `process_audio.py:227-239`; `launcher.py:238` | `v1.1.18 __main__.py:997` `def run():` | `LVA __main__.py:1075` `def run():` (no args) | Same. OK. |
| 6 | `lva_main.process_audio` | `process_audio.py:167, 196, 200` | `v1.1.18 __main__.py:694` `(state, mic, block_size)` | `LVA __main__.py:884` `(state, mic, block_size, microphone_activity)`; thread call `:755-760` passes four args | **Changed arity.** The wrapper at `process_audio.py:189-196` calls with three args and will raise `TypeError` in the thread. |
| 7 | `lva_main._ReconnectingRecorder` | `process_audio.py:202` (`getattr`, default `None`) | `v1.1.18 __main__.py:918` class | Moved: `LVA microphone.py:162` `class ReconnectingRecorder`; `__main__.py:23` imports it | **Removed from `__main__`.** The `getattr` returns `None` and the refresh patch is skipped without error. Target `linux_voice_assistant.microphone.ReconnectingRecorder`. |
| 8 | `_ReconnectingRecorder._refresh_mic` | `process_audio.py:204, 206-212` | `v1.1.18 __main__.py:990` | `LVA microphone.py:243`; re-creates the device with `sc.get_microphone(mic_id, include_loopback=True)` at `:247` | Moved. |
| 9 | `ReconnectingRecorder(mic, n_channels, block_size)` (mocked) | `test_lva_compat.py` fake `_UpstreamReconnectingRecorder` | 3 args | `LVA microphone.py:165` `(mic, n_channels, block_size, activity)` | Fixture arity must change. |
| 10 | `ReconnectingRecorder._block_size`, `_mic`, `_open` `mic.recorder(samplerate=16000, channels=…, blocksize=…)` | `process_audio.py:173-177, 207-210` | v1 names | `LVA microphone.py:174` (`_block_size`), `:204` (`_open`, kwargs match) | Names and kwargs still match. `samplerate` is overridden by the wrapper (`process_audio.py:173-177`). |
| 11 | `linux_voice_assistant.satellite.VoiceSatelliteProtocol` | `launcher.py:159`; `events.py` via arg | `v1.1.18 satellite.py:80` | `LVA satellite.py:83` | Moved line; still exists. |
| 12 | `protocol.handle_voice_event` (read at install) | `events.py:173`, `:527` | `v1.1.18 satellite.py:579` | Not on the protocol. Dispatched at `LVA satellite.py:763` to `self.pipeline.handle_voice_event`; defined at `pipeline/standard.py:142` and `pipeline/wake_word_verification.py:115` | **Install-time `AttributeError`** if left on the protocol (no definition in `satellite.py`; the `APIServer` base was not inspected). Move to pipelines. |
| 13 | `protocol._tts_finished` (read at install) | `events.py:174`, `:528` | `v1.1.18 satellite.py:1029` | `pipeline/standard.py:463` and `pipeline/wake_word_verification.py:469`, both `(self, pipeline_ended: bool = False)` | **Install-time `AttributeError`** (no definition in `satellite.py`; `APIServer` base not inspected). Move to pipelines. Signature matches the overlay's `*args, **kwargs` forwarder. |
| 14 | `protocol.stop` (read at install) | `events.py:175`, `:529` | `v1.1.18 satellite.py:997` (`stop`; discards the stop word from `active_wake_words` at `:998`) | None. Closest: `StandardPipeline.mute` `standard.py:403` (streaming off, TTS stop) and `reset` `standard.py:408` | No definition in `satellite.py`, so install raises `AttributeError` unless the unread `APIServer` base defines it. Semantics differ (see open question 11). |
| 15 | `protocol.handle_audio` / `satellite.handle_audio` | `events.py:176-178, 530, 499`; `hook.py:146-147, 185` | `v1.1.18 satellite.py:900` | Not on the protocol. Process loop calls `satellite.pipeline.handle_audio` (`LVA __main__.py:1007`). Defined at `pipeline/standard.py:265`, `pipeline/wake_word_verification.py:255` | `hook.py:146` `hasattr` check is now always false: **silent pre-roll drop**. Move. |
| 16 | `protocol.wakeup` / `satellite.wakeup` | `events.py:231, 526`; `hook.py:235` | `v1.1.18 satellite.py:912` `(wake_word)` | Not on the protocol. Process loop calls `satellite.pipeline.wakeup(wake_word, detection)` (`LVA __main__.py:1023`). Defined at `pipeline/standard.py:284`, `pipeline/wake_word_verification.py:279` | Overlay's `wakeup` never runs. Move. Note `hook.py:235` passes one arg; `detection` defaults to `None`. |
| 17 | `protocol.duck` / `unduck` (called as `self.duck()`) | `events.py:259`, `:286-289`, `:463-465` (via `getattr`) | `v1.1.18 satellite.py:1079, 1083` | Not on protocol. `pipeline/standard.py:379` `duck(owner="conversation")` and `:389` `unduck` | `events.py:259` would raise `AttributeError` if `wakeup` ran on the protocol. Use the pipeline. |
| 18 | `protocol._emit` | `events.py:257, 466` | `v1.1.18 satellite.py:373` | `LVA satellite.py:446` (protocol) and `pipeline/standard.py:437` (pipeline) | Exists on both. OK. |
| 19 | `_is_streaming_audio` | `events.py:455`; `hook.py:181` (`getattr` default `False`) | `v1.1.18 satellite.py:349` | Pipeline attribute. `pipeline/standard.py:104, 185, 213`; `wake_word_verification.py:73, 589` | **Silent**: `hook.py:181` always sees `False`, so live audio is never forwarded. Re-target to `satellite.pipeline`. |
| 20 | `_pipeline_active` | `events.py:234, 256, 285, 297, 318, 336, 440, 456`; `hook.py:212` (`getattr` default `False`) | `v1.1.18 satellite.py:365` | Pipeline attribute `standard.py:118`; read-only property `active` at `standard.py:129-131` | **Silent**: `hook.py:212` always `False`, so wake gating is bypassed. Use `satellite.pipeline.active`. |
| 21 | `_tts_played` | `events.py:237, 413` | `v1.1.18 satellite.py:351` | `pipeline/standard.py:106, 159, 215, 225` | Re-target to the pipeline. |
| 22 | `_start_audio_streaming` | `events.py:316, 327` | `v1.1.18 satellite.py:942` | `pipeline/standard.py:449` `(wake_word_phrase)` | Re-target. Signature matches. |
| 23 | `_timer_finished`, `_timer_ring_start` (written) | `events.py:254-255` | `v1.1.18 satellite.py` attributes | Not present in v2.2.1 | Dead writes. Remove in slice 4. |
| 24 | `_wake_word_phrase` (written) | `events.py:247` | `v1.1.18 satellite.py` | `pipeline/standard.py:117`; `wake_word_verification.py:560` | Keep on the pipeline (adopted v1.1.18 behavior, `docs/PLAN_lva_1_1_18.md:45-46`). |
| 25 | `supported_features` (patched in `__init__`) | `events.py:504-510` | `v1.1.18 satellite.py` | `LVA satellite.py:93-104`; `WAKE_WORD_AUDIO` is already added at `:104` for non-output-only | **Redundant** if the bit value matches (section 6). |
| 26 | `protocol.__init__` (wrapped) | `events.py:504, 523` | `v1.1.18 satellite.py:82` | `LVA satellite.py:85` | Still wrappable. Only the feature bit depends on it. |
| 27 | `protocol.handle_message` (wrapped) | `events.py:512-525` | `v1.1.18 satellite.py:706` | `LVA satellite.py:753`; `SubscribeVoiceAssistantRequest` handled at `:773-774` (`self._voice_subscription_flags`, `:419`) | Still wrappable. Overlay can read the same state; keep unless approved. |
| 28 | `protocol.send_messages` (wrapped) | `events.py:533-540` | BaseProtocol | `interface.py:29` (`MessageSender`). Pipelines call `self._connection.send_messages` (`_connection` is the protocol, `satellite.py:423`) | Still effective. Redundant for audio settings (section 6). |
| 29 | `state.muted`, `state.tts_player`, `state.preferences`, `state.satellite` | many | `v1.1.18 models.py` | `LVA models.py:266` (`muted`), `:190` (`tts_player`), `:202` (`preferences`), `:213` (`satellite`) | Present. |
| 30 | `state.mic_volume`, `state.mic_auto_gain`, `state.mic_noise_suppression` (pinned) | `process_audio.py:135-153` | `v1.1.18` | `LVA models.py:281-283`; process loop reads `state.mic_volume` at `__main__.py:914` | Present. Pin still needed (section 6). |
| 31 | `state.preferences.mic_auto_gain`, `.mic_noise_suppression` | `process_audio.py:144-150` (pinned via `hasattr`) | `v1.1.18` | `LVA models.py:131-132` (`Preferences`); read by the loop at `__main__.py:928-929` | Present. The pin must keep preferences in sync (it does, `process_audio.py:144-150`). |
| 32 | `state.persist_mic_volume`, `persist_mic_gain`, `persist_mic_noise` (replaced with no-ops) | `process_audio.py:151-153` | `v1.1.18` | `LVA models.py:396`, `:379`, `:389` | Present. HA entity writes go through them (`LVA satellite.py:276, 285, 296, 328, 337`). |
| 33 | `mpv_player.MpvMediaPlayer(device=...)`, `.play(path, done_callback=...)`, `._done_callback` | `playback.py:74, 89`; `events.py:40-49, 67-77, 369` | `v1.1.18 mpv_player.py:9, 17` | `LVA mpv_player.py:13` class, `:21` `__init__(device=None, name="mpv", duck_mode="duck")`, `:32` `_done_callback`, `:41` `play` | Present. Keyword `device=` works. |
| 34 | `linux_voice_assistant.player.libmpv` (`libmpv.mpv.MPV`) | `playback.py:34-43` | `v1.1.18 player/libmpv.py:5, 37` | `LVA player/libmpv.py:6` (`import mpv`), `:51` (`mpv.MPV(`) | Present. The `MPV` patch (`PulseMPV`) still takes effect because the call looks up `mpv.MPV` at runtime. |
| 35 | `LibMpvPlayer._on_end_file(self, event)` | `playback.py:49, 66, 79-87` | `v1.1.18 player/libmpv.py:173` | `LVA player/libmpv.py:196` `(self, event)` | Present. Signature matches. |
| 36 | `linux_voice_assistant.external_wake.set_provider` | `wake/hook.py:241-242` | Not in v1.1.18; created by patch 0002 | Not in v2.2.1 (no such module; a grep finds only `wake_word` names) | Created by the rewritten patch 0002. |
| 37 | `linux_voice_assistant.external_wake.feed` | Used inside patch 0002's `__main__.py` hunk | n/a | n/a | Patch-owned. |
| 38 | `python -m linux_voice_assistant --list-input-devices` / `--list-output-devices` | `cli.py:68-70`; `test_cli.py:145-146` | `v1.1.18 __main__.py:60, 79` | `LVA __main__.py:82, 138` | Flags present. |
| 39 | `SAYSO_LVA_SRC` path strings `linux_voice_assistant/__main__.py`, `linux_voice_assistant/events.py` | `test_launcher.py:188-198`; `test_lva_compat.py:288-302` | n/a | `LVA __main__.py` exists; no `events.py` (shim) | Tests read the source tree. The `events.py` assertion stays valid because patch 0002 creates it. |
| 40 | `linux_voice_assistant.models`, `.webrtc`, `.satellite` (stubs) | `test_launcher.py:340-352, 392-402, 522-532`; `test_lva_compat.py:114-123` | n/a | `LVA models.py:176` `ServerState`; `webrtc.py:6` `WebRTCProcessor` | Test-only stubs. They must match v2.2.1 names if the fakes are reused (section 10). |
| 41 | `linux_voice_assistant.webrtc` / `WebRTCProcessor` used by the loop | not used by the overlay | `v1.1.18` | `LVA __main__.py:933` (only when `agc > 0 or ns > 0`) | Not called while the pins are 0. |

Import sites that do not reference LVA: `aioesphomeapi.api_pb2`, `aioesphomeapi.model` (`events.py:120, 137, 458, 515`; `test_*`). These come from the `aioesphomeapi` pin. Open question 5.

Modules confirmed to have no direct LVA reference (`rg 'linux_voice_assistant|linux-voice-assistant'`): `satellite/sayso/wake/koda_check.py`, `wake/koda_stream.py`, `wake_led.py`, `wake/buffer.py`, `wake/stt_capture.py`. They reach LVA only through `events.py` (`events.py:10` imports `wake_led`) and `hook.py`.

## 5. Patches

### 5.1 `git apply --check` on v2.2.1 (authoritative)

Both patches fail. Output verbatim:

```
$ git -C /tmp/lva-v221 apply --check -v /…/satellite/patches/0001-sayso-stable-device-name.patch
Checking patch linux_voice_assistant/__main__.py...
error: while searching for:
        "--name",
        help="Real name for the device",
    )
    parser.add_argument(
        "--audio-input-device",
        help="Name for the audio input device (see --list-input-devices)",

error: patch failed: linux_voice_assistant/__main__.py:52
error: linux_voice_assistant/__main__.py: patch does not apply
exit=1

$ git -C /tmp/lva-v221 apply --check -v /…/satellite/patches/0002-lva-external-wake-provider.patch
Checking patch linux_voice_assistant/__main__.py...
error: while searching for:
from .wake_word import find_available_wake_words, load_stop_model, load_wake_models
from .webrtc import WebRTCProcessor
from .zeroconf import HomeAssistantZeroconf

_LOGGER = logging.getLogger(__name__)


error: patch failed: linux_voice_assistant/__main__.py:31
error: linux_voice_assistant/__main__.py: patch does not apply
Checking patch linux_voice_assistant/events.py...
Checking patch linux_voice_assistant/external_wake.py...
Checking patch linux_voice_assistant/models.py...
error: while searching for:
    mic_volume_entity: "Optional[MicSettingEntity]" = None
    wake_words_changed: bool = False
    refractory_seconds: float = 2.0
    thinking_sound_enabled: bool = False
    button_controls_locked: bool = False
    output_only: bool = False

error: patch failed: linux_voice_assistant/models.py:179
error: linux_voice_assistant/models.py: patch does not apply
exit=1
```

Baseline, same commands on v1.1.18 (exit 0 for both; 0002 hunks apply with offsets):

```
$ git -C /tmp/lva-v1118 apply --check -v …0001…   → Checking patch linux_voice_assistant/__main__.py...   exit=0
$ git -C /tmp/lva-v1118 apply --check -v …0002…   → Hunk #2 succeeded at 231 (offset -4 lines). Hunk #3 succeeded at 506 (offset -6 lines).
                                                    Hunk #4 succeeded at 744 (offset -6 lines). Hunk #5 succeeded at 835 (offset -6 lines).
                                                    (events.py, external_wake.py, models.py checked)   exit=0
```

GNU `patch --dry-run` on a scratch copy, for hunk-level targets only. Its fuzz results are informational. `git apply` refuses fuzzed hunks, so they are not evidence that a hunk applies.

```
0001: __main__.py Hunk #1 succeeded at 73 with fuzz 1 (offset 21 lines).
      __main__.py Hunk #2 succeeded at 458 with fuzz 2 (offset 120 lines).
0002: __main__.py Hunk #1 FAILED at 31.
      __main__.py Hunk #2 succeeded at 232 with fuzz 2 (offset -2 lines)   <- wrong anchor, see 5.2
      __main__.py Hunk #3 succeeded at 590 with fuzz 2 (offset 79 lines)  <- wrong anchor, see 5.2
      __main__.py Hunk #4 FAILED at 749.
      __main__.py Hunk #5 FAILED at 838.
      models.py   Hunk #1 FAILED at 179.
      events.py, external_wake.py: new files, apply.
```

### 5.2 Failing hunks: target and decision

Decision for both patches: **rewrite**, do not drop. Both features are still needed. The external PCM feed and the builtin-wake disable have no v2.2.1 equivalent. `rg 'external|disable_builtin|builtin'` in v2.2.1 finds only `wake_word` names. `--device-name` is also absent (`LVA __main__.py:73-80` lists `--name` and `--audio-input-device`; no `--device-name`).

| Patch / hunk | v2.2.1 target | Why it fails | Decision |
|---|---|---|---|
| 0001 H1: `--device-name` argparse after `--name` | `LVA __main__.py:73-80` (`--name`, `--audio-input-device`) | Context line `help="Name for the audio input device (see --list-input-devices)"` changed to `help="Name (or a part of it) of the audio input device, see --list-input-devices. …"` at `:78`. | **Rewrite.** Anchor only on `--name` (`:73-75`), insert the `--device-name` `add_argument` after `:75`. |
| 0001 H2: device name override | `LVA __main__.py:456` (`device_name = f"lva-{mac_address_clean}"`), used at `:485` (log) and `:613` (`name=device_name`) | v1 context is followed by a log line that is now at `:485`, so fuzz offset +120. | **Rewrite.** Anchor on the single line at `:456`. Insert `if args.device_name: device_name = args.device_name` immediately after. `:613` reads it, so the override takes effect. |
| 0002 H1: import of `feed` | `LVA __main__.py:20-40` (import block) | v2.2.1 import block differs; no `from .zeroconf import HomeAssistantZeroconf` context at `:31`. | **Rewrite.** Add `from .external_wake import feed as external_wake_feed` in the `from .` block. The new `external_wake.py` is already applied by this patch. |
| 0002 H2: `--disable-built-in-wake-word` argparse | `LVA __main__.py:340-344` (after `--disable-peripheral-api`, before `--enable-zeroconf` at `:345`) | GNU placed it at `:232`, which is the `--pipeline-ended-sound` block (`:230-234`). That is the wrong anchor. | **Rewrite** with the correct anchor after `:344`. |
| 0002 H3: `state.disable_builtin_wake_word = args.disable_builtin_wake_word` | after the `ServerState(...)` call that starts at `LVA __main__.py:612` (`state = ServerState(`) | GNU placed it at `:590`, before the call. | **Rewrite.** Insert after the call's closing `)`. Confirm the exact line in the scratch tree before writing. |
| 0002 H4: `external_wake_feed(state, audio_chunk)` and the `handle_audio` guard | `LVA __main__.py:937-938` (`if not audio_chunk: continue` in the AGC/NS block) for the feed; `:1006-1007` for the guard | v1 context includes `if state.satellite is None or not hasattr(state.satellite, "_is_streaming_audio")`, which no longer exists. v2.2.1 has `satellite = state.satellite if hasattr(state.satellite, "pipeline") else None` at `:941`. | **Rewrite.** Place the feed after `:938`, before the satellite check at `:941`. This matches v1 (the feed ran before the satellite check). Guard `satellite.pipeline.handle_audio` at `:1007` (see note below). |
| 0002 H5: wake loop re-indent | `LVA __main__.py:1013-1023` (`gate_wake_words`, `process_wake_words`, `satellite.pipeline.wakeup`) | v1 loop shape (`micro_features` loop, `state.satellite.wakeup`) is gone. | **Rewrite** as a guard around `:1013-1023` only. `process_stop_word` at `:1025-1029` stays unguarded: the stop word is independent of the wake words, and `test_launcher.py` checks that stop still works when builtin wake is disabled. |
| 0002 M1: `ServerState.disable_builtin_wake_word: bool = False` | `LVA models.py:176` `class ServerState`; `refractory_seconds` is at `:259` with default `0.0` (v1 anchor `2.0`) | Field names and defaults changed. | **Rewrite.** Add the field near `output_only` (`:265`). Fields have defaults, so ordering is safe. |
| 0002 new files: `linux_voice_assistant/events.py`, `linux_voice_assistant/external_wake.py` | `events.py`: `LVA peripheral_api/__init__.py:4` exports `LVAEvent`. `external_wake.py`: new. | Both apply cleanly to v2.2.1. | **Keep.** |

Important note on H4 and H5: when `disable_builtin_wake_word` is set, the loop must not stream upstream audio through `satellite.pipeline.handle_audio`, because the overlay hook already streams the same audio (`hook.py:146-147, 185`). Without the guard the audio is sent twice to Home Assistant. The v1 patch guarded `state.satellite.handle_audio` for this reason. The rewrite must guard `satellite.pipeline.handle_audio` at `:1007`. A test should assert the guard.

Note on the feature flag: LVA still runs MicroWakeWord feature extraction (`LVA __main__.py:1011`) because the stop word needs `micro_inputs`. The flag saves the wake scoring and detection work, not feature extraction. Open question 6.

## 6. Upstream overlap

Each feature: quoted v2.2.1 code, then verdict. Recommendation is removal only where the code shows the overlay is redundant. Otherwise keep.

### 6.1 Audio settings on pipeline start (#656)

v2.2.1 quotes:

- `LVA pipeline/standard.py:626-637`: `_pipeline_start_request` builds `VoiceAssistantAudioSettings(noise_suppression_level=0, auto_gain=0, volume_multiplier=1.0)` and sets `audio_settings=` on every `start=True` request.
- `LVA wake_word_audio.py:127-134`: `pipeline_audio_settings()` returns the same three values, with the docstring "Home Assistant applies these settings to the microphone audio. Without them protobuf sends a volume multiplier of 0.0 and Home Assistant mutes the audio."
- `LVA pipeline/wake_word_verification.py:717` and `wake_word_audio.py:137-153` (`start_request`): the other start builders, both setting `audio_settings`. `rg 'VoiceAssistantRequest\(start=True'` matches only `standard.py:637` and `wake_word_verification.py:717`; `start_request` sets `start=True,` on its own line.

Overlay: `events.py:119-130` (`_with_unity_audio_settings`) sets `volume_multiplier = 1.0` only when `not msg.HasField("audio_settings")`. In v2.2.1 that condition is never true for a start request.

Verdict: **redundant.** Recommend removing `_with_unity_audio_settings` and its call in `send_messages` (`events.py:536-538`). The three tests that assert it (`test_audio_settings.py:70-100`) must then be retired. That needs approval (open question 1). Until then, keep it. It is harmless.

### 6.2 Pre-wake audio sent to Home Assistant (#549)

v2.2.1 quotes:

- `LVA pipeline/wake_word_verification.py:255-273`: `handle_audio` buffers before a wake word and streams to HA only while `_verification_wanted()`.
- `LVA satellite.py:483-485`: `wake_word_audio_active` is true only when the Second-verification pipeline is running.
- `LVA wake_word_audio.py:72-93, 96-124, 137-153, 156-166`: `buffer_wake_word_audio`, `take_wake_word_audio`, `start_request`, `audio_messages`.
- `LVA pipeline/standard.py`: the standard pipeline has no pre-wake buffer and no `wake_word_audio_bytes` in its start request.
- CHANGELOG `:11` (#549) describes it as a feature of the 2nd-wake-word verification.

Overlay: `events.py:133-145` (`_with_wake_word_audio_bytes` sets `wake_word_audio_bytes` and `wake_word_id` on the start message), `events.py:304-326` (`take_wake_audio` and streaming), `events.py:514-523` (`handle_message` reads the subscription flag), `wake/hook.py` (`take_wake_audio`, `flush_preroll`), `wake/buffer.py` (detection window and ring buffer).

Verdict: **overlap but not redundant.** Upstream does the feature only for the Second-verification pipeline. The overlay's path is the only one for the standard pipeline, which the satellite uses. **Conflict:** if Home Assistant selects Second-verification, both paths set `wake_word_audio_bytes` on the same start message, and `events.py:139-145` overwrites upstream's. Recommend keep, and pin or guard the voice pipeline (open question 4). `wake/buffer.py` and `wake/stt_capture.py` have no upstream counterpart: keep.

### 6.3 Timers sync (#417)

v2.2.1 quotes: `LVA timers.py` (910 lines) and `LVA satellite.py:741` (`handle_timer_event`), `:992` (`TimerSync.get_timers_request`). CHANGELOG `:185` describes the own timer list.

Overlay: no timer sync code. Only dead writes at `events.py:254-255` (`_timer_finished`, `_timer_ring_start`), which v2.2.1 never reads.

Verdict: **no overlap.** Remove the two dead writes in slice 4. Note: `standard.py:556` (`_begin_conversation`) does call `stop_ringing` for upstream wake flows, but the overlay's `wakeup` replaces that path. Ringing timers are stopped on transcript match instead; see `docs/PLAN_alarm_stop.md`.

### 6.4 START_LISTENING_SOUND (#729 reverted by #752)

v2.2.1 quotes: `breaking_change.md:7-9` (#752 restores `--start-listening-sound`) and `:13-15` (#729 had removed it). `LVA __main__.py:206-209` (default `start_listening_button.flac`), `:201-204` (`--wakeup-sound` default `wake_word_triggered.flac`). `LVA pipeline/wake_word_verification.py:563` (`sound = self.state.wakeup_sound if wake_word_phrase else self.state.start_listening_sound`) and `standard.py:549` (same logic in `_begin_conversation`).

Overlay: passes neither flag. The SaySo wake always has a non-empty phrase, so the upstream `_begin_conversation` plays `wakeup_sound` (LVA's default flac) before listening.

Verdict: **conflict if the overlay's `wakeup` is not kept.** Recommend keeping the overlay's own `wakeup` in the port (it already plays `sounds.wake` at STT end, `events.py:423`, and runs its own gate). The upstream `_begin_conversation` must not run for SaySo wakes. The start-listening sound is for peripheral buttons only; the overlay disables the peripheral API (section 6.5). No flag change needed. Open question 3 asks for confirmation.

### 6.5 Peripheral API bind 127.0.0.1 (#717)

v2.2.1 quotes: `LVA __main__.py:316-319` (`--peripheral-host` default `127.0.0.1`), `LVA peripheral_api/server.py:28` (`_LOOPBACK_HOSTS`), `:47` (default host), `:80-89` (warning on non-loopback), `LVA __main__.py:682` (`if not args.disable_peripheral_api:`). `breaking_change.md:19-21`.

Overlay: passes `--disable-peripheral-api` (`launcher.py:96`). The server is never started.

Verdict: **not overlap.** The bind change has no effect while the API is disabled. Keep `--disable-peripheral-api`. `LVAEvent` is still imported for `_emit`.

### 6.6 Sendspin socket move (#690)

v2.2.1 quotes: `LVA __main__.py:117-120` (`--enable-sendspin-bridge`, `type=int`, `default=1`, `choices=(0, 1)`), `:610` (`create_sendspin_player(args.enable_sendspin_bridge == 1, args.sendspin_control_dir, …)`), `:125-128` (`--sendspin-control-dir` default `/run/sendspin-cli/socket`), `LVA sendspin/player.py:25` (`CONTROL_SOCKET_NAME = "control.sock"`), `breaking_change.md:23-25`. `v1.1.18 __main__.py` has no Sendspin flags at all.

Overlay: passes neither flag.

Verdict: **new behavior, not overlap.** v2.2.1 turns the Sendspin bridge on by default. v1.1.18 had none. Recommend passing `--enable-sendspin-bridge 0` to keep the satellite's current behavior (open question 2). #690 itself only matters when the bridge is on.

### 6.7 Summary of verdicts

| Feature | Verdict | Action |
|---|---|---|
| #656 audio settings | Redundant | Remove after approval (slice 8). |
| #549 pre-wake audio | Overlap, still needed for standard pipeline; conflicts with Second-verification | Keep. Pin or guard the pipeline. |
| #417 timers | No overlap; dead writes | Remove dead writes (slice 4). |
| #729/#752 start-listening sound | Conflict if upstream `wakeup` runs | Keep overlay `wakeup`. No flag change. |
| #717 peripheral bind | Not overlap while disabled | Keep `--disable-peripheral-api`. |
| #690 Sendspin socket | New default-on behavior | Pass `--enable-sendspin-bridge 0` if approved. |
| Feature bit `WAKE_WORD_AUDIO` (`events.py:507-510`) | Redundant with `LVA satellite.py:104` | Remove after compat test confirms the bit values match (section 9). |

AGC, noise suppression and AEC (user rule, no exceptions): v2.2.1 reads AGC and NS from `state.preferences` in the loop (`LVA __main__.py:928-929`) and only builds `WebRTCProcessor` when either is non-zero (`:931-936`). The CLI only applies `--mic-auto-gain` and `--mic-noise-suppression` when they are non-zero (`:568-572`). A value saved to `preferences.json` survives a `0` on the command line. The overlay's `_pin_audio_settings` (`process_audio.py:138-153`) pins both to `0` in preferences and state on each `process_audio` call, and no-ops the HA setters. That pin must be kept, and it must be installed around the 4-arg wrapper. `aec_gate_ms` stays `0` (`config.py:36`). `data2` (`LVA satellite.py:101-102`) is the unprocessed microphone, not an AEC reference, and the overlay does not enable AEC.

## 7. CLI and env

LVA reads no environment variables for its own flags. `rg 'os\.environ|getenv'` in v2.2.1 finds only two debug log lines (`LVA sendspin/pulse_stream_ducker.py:159`, `player/system_volume.py:209`). `breaking_change.md` describes env names, but they are mapped by the Docker entrypoint, not by the native CLI. The satellite does not use Docker.

Flags the overlay passes (`launcher.py:74-100`) and the v2.2.1 argparse entry for each:

| Flag (as passed) | Overlay | v2.2.1 argparse | Exists? |
|---|---|---|---|
| `--name` | `launcher.py:76-77` | `"--name", help="Real name for the device"` (`__main__.py:73-75`) | Yes |
| `--device-name` | `launcher.py:78-79` | **absent**; only patch 0001 adds it | **No** (patch) |
| `--port` | `:80-81` | `"--port", type=int, default=6053` (`:276-279`) | Yes |
| `--audio-input-device` | `:82-83` | `"--audio-input-device"` (`:77-80`; help text changed) | Yes |
| `--audio-output-device` | `:84-85` (`pulse/<sink>`) | `"--audio-output-device", default="pulse"` (`:92-95`) | Yes |
| `--audio-input-channels` | `:86-87` | `"--audio-input-channels", type=int, default=1, choices=(1, 2)` (`:152-157`) | Yes |
| `--mic-noise-suppression` | `:88-89` (config value, pinned `0`) | `"--mic-noise-suppression", type=int, default=0, choices=(0..4)` (`:150`) | Yes |
| `--mic-auto-gain` | `:90-91` (config value, pinned `0`) | `"--mic-auto-gain", type=int, default=0, choices=range(32)` (`:149`) | Yes |
| `--refractory-seconds` | `:92-93` | `"--refractory-seconds", default=0.0, type=float` (`:189-192`) | Yes |
| `--continue-conversation-delay` | `:94-95` | `"--continue-conversation-delay", type=float, default=0.5` (`:195-198`) | Yes |
| `--disable-peripheral-api` | `:96` | `"--disable-peripheral-api", action="store_true"` (`:341-344`) | Yes |
| `--disable-built-in-wake-word` | `:97` | **absent**; only patch 0002 adds it | **No** (patch) |
| `--pipeline-ended-sound ""` | `:98-99` | `"--pipeline-ended-sound", default=…flac` (`:231-234`). Empty value is accepted: `standard.py:513, 608` | Yes |
| `--debug` | `:101-102` (via `SAYSO_DEBUG=1`) | `"--debug", action="store_true"` (`:371-374`) | Yes |
| `--preferences-file` | `:103-104` (via `PREFERENCES_FILE`) | `"--preferences-file", default=_REPO_DIR / "preferences.json"` (`:256-259`) | Yes |
| `--list-input-devices` | `cli.py:68`; `test_cli.py:145` | `"--list-input-devices", action="store_true"` (`:82-85`) | Yes |
| `--list-output-devices` | `cli.py:70`; `test_cli.py:146` | `"--list-output-devices", action="store_true"` (`:138-141`) | Yes |

Changed defaults the overlay does not pass (behavior changes to review):

- `--enable-sendspin-bridge`: default `1` (`:117-120`). Open question 2.
- `--voice-pipeline`: default `None` (`:303-307`). A chosen value is stored in preferences, so passing it each start would overwrite the saved choice. Open question 4.
- `--mic-volume`: default `None` (`:143-148`). v1.1.18 defaulted to `100` with choices `1..100`. The overlay pins `100` in state (`process_audio.py:140-141`), so no behavior change.
- `--peripheral-startup-wait`: removed and ignored (`:352-356`). The overlay does not pass it.
- `--start-listening-sound`, `--wakeup-sound`: discussed in 6.4.

Systemd (`satellite/systemd/sayso-satellite.service`): no LVA flags. Environment: `PYTHONPATH=/opt/sayso-satellite`, `PREFERENCES_FILE=%S/sayso-satellite/preferences.json` (read by `launcher.py:103`), `PULSE_SERVER=unix:/run/pulse/native` (read by libpulse; LVA logs it at `sendspin/pulse_stream_ducker.py:159`). `ExecStart=… -m sayso.launcher`.

`satellite/bin/sayso-satellite`: no LVA flags; runs `-m sayso.cli`.

## 8. Packaging (setuptools-scm, #725)

Facts from the sources:

- LVA v2.2.1 `pyproject.toml:2`: `requires = ["setuptools>=62.3", "setuptools-scm>=8"]`. `v1.1.18 pyproject.toml:2` has the same build requirement. No new build requirement.
- `pyproject.toml:39`: `dynamic = ["version"]`, same as v1.1.18 (`:38`).
- `pyproject.toml:70-71`: `[tool.setuptools_scm]` with `fallback_version = "0+unknown"`. This table is new in v2.2.1 and is the only effect of #725 on the build (`CHANGELOG.md:13`, "Derive the version from the Git tags with setuptools-scm").
- `Dockerfile:28-30`: the Docker build context has no `.git`, so the version is passed as `SETUPTOOLS_SCM_PRETEND_VERSION_FOR_LINUX_VOICE_ASSISTANT`. Without it the version is `0+unknown`.
- `pyproject.toml:23`: `requires-python = ">=3.11.0"`. The satellite requires `>=3.12` (`satellite/pyproject.toml:10`). Compatible.
- `satellite/uv.lock:375-377`: the LVA entry is `version = "0.0.0"` and `source = { git = "…?tag=v1.1.18#b55d36af…" }`. The tag is resolved to a commit SHA; uv does not record the tag's version.

Answers:

- Does uv resolve a version from a git tag source? Not from the repo's evidence. uv resolves the tag to a commit (`uv.lock:377`) and records `0.0.0` (`uv.lock:376`), even though v1.1.18 also derives its version through setuptools-scm. Whether a regenerated lock records `0.0.0` again, or a different value, is not established here. It must be checked by `uv lock` (open question 8).
- Does #725 add build requirements? No. `setuptools-scm>=8` already exists in v1.1.18. The new `fallback_version` only matters for the built package's version string.
- Does the lock depend on the version? The CI SHA parse uses only `pkg['source']['git'].rsplit('#', 1)[1]` (`.github/workflows/ci.yml`, job `satellite`, step `lva_pin`). That works with the new tag. The version string is not read.

Transitive pins. The overlay lock currently pins LVA's v1.1.18 dependencies. v2.2.1 requires different versions:

| Package | Locked now | v1.1.18 requires | v2.2.1 requires | Change |
|---|---|---|---|---|
| `aioesphomeapi` | `46.31.0` (`uv.lock:17-18`) | `==45.3.1` (`v1.1.18 pyproject.toml:25`) | `==46.33.0` (`LVA pyproject.toml:25`) | Overlay `override-dependencies = ["aioesphomeapi==46.31.0"]` (`satellite/pyproject.toml:24`) conflicts with LVA's `46.33.0` |
| `pymicro-wakeword` | `2.4.1` (`uv.lock:590-591`) | `>=2,<3` | `==2.5.0` (`LVA pyproject.toml:30`) | Bump |
| `websockets` | `12.0` (`uv.lock:757-758`) | `==12` (`v1.1.18 pyproject.toml:35`) | `==17.4` (`LVA pyproject.toml:36`) | Bump |
| `pulsectl-asyncio` | not in lock | not in v1.1.18 | `==1.3.2` (`LVA pyproject.toml:27`) | New |
| `netifaces2`, `getmac`, `zeroconf`, `pyopen-wakeword` | `0.0.22`, `0.9.5`, `0.154.0`, `1.1.0` | `==0.0.22`, `<1`, `<1`, `>=1,<2` | `==0.0.22`, `<1`, `<1`, `>=1,<2` | Unchanged |

Consequence: the precedent rule "only the LVA entry may change in the lock" (`docs/PLAN_lva_1_1_18.md:39-40`) cannot hold. LVA v2.2.1 requires a larger transitive diff. Open question 8.

Override decision. The `aioesphomeapi==46.31.0` override was set for v1.1.18 and bumped upstream in LVA `#711` (CHANGELOG v2.2.0 section, "Bump aioesphomeapi from 46.31.0 to 46.33.0"). Keeping `46.31.0` runs LVA v2.2.1 against a `aioesphomeapi` version LVA does not pin. Recommend changing the override to `46.33.0`, or removing it (open question 5).

Regeneration command (run in `satellite/`, after editing the tag):

```
uv lock --upgrade-package linux-voice-assistant
uv lock --check
```

`--upgrade-package` limits the re-resolve to LVA and its new requirements. Do not run plain `uv sync` on the Pi: `docs/PLAN_satellite_deploy_docs.md:19-20` says it replaces the patched LVA install with the unpatched tag.

Arm constraint: `Dockerfile:17, 20` pin `setuptools<83` on `linux/arm/v7` for `webrtc-noise-gain`, and `pyopen-wakeword` needs a special build on armv7. Whether the Pi is armv7 or aarch64 is not in the repo. Open question 10.

## 9. Compatibility test

Extend `satellite/sayso/test_lva_compat.py` with new test functions. Do not change the existing ones (section 10 covers the fixtures).

Design:

1. Real import, not a stub. `importlib.import_module` on each module in the import map (`linux_voice_assistant.__main__`, `.satellite`, `.microphone`, `.peripheral_api`, `.mpv_player`, `.player.libmpv`, `.webrtc`, `.models`, `.pipeline`, `.pipeline.standard`, `.pipeline.wake_word_verification`). Assert each symbol with `getattr`.
2. Signatures via `inspect.signature`:
   - `__main__.process_audio` parameters == `(state, mic, block_size, microphone_activity)`.
   - `__main__.run` takes no parameters.
   - `microphone.ReconnectingRecorder.__init__` parameters == `(self, mic, n_channels, block_size, activity)`.
   - `StandardPipeline._tts_finished` has `pipeline_ended` with default `False`. Same for `WakeWordVerificationPipeline`.
   - `StandardPipeline.handle_audio(self, audio_chunk, audio_chunk_2=None)`.
   - `StandardPipeline.wakeup(self, wake_word, detection=None)`.
   - `mpv_player.MpvMediaPlayer.__init__` accepts a `device` keyword.
   - `player.libmpv.LibMpvPlayer._on_end_file(self, event)`.
3. Attribute presence (silent-drop guards): `ReconnectingRecorder._refresh_mic`, `StandardPipeline._is_streaming_audio`, `_pipeline_active`, `_tts_played`, `active` property, `VoiceSatelliteProtocol.handle_message`, `VoiceSatelliteProtocol._emit`, and `LVAEvent.WAKE_WORD_DETECTED`, `IDLE`. Absence of the moved protocol names is asserted in a separate test, so a regression to the old shape fails.
4. Feature bits: `aioesphomeapi.model.VoiceAssistantFeature.WAKE_WORD_AUDIO` and `aioesphomeapi.model.VoiceAssistantSubscriptionFlag.WAKE_WORD_AUDIO`, asserted against the overlay constants `1 << 7` and `1 << 3` (`events.py:57-58`). If these fail, the `__init__` patch is not redundant and must stay.
5. CLI flags. `inspect.getsource(lva_main.main)` (the argparse setup is inside `main`, `__main__.py:70-385`). Each flag in `launcher.py` argv is found as `"--flag"` in that source, with `--device-name` and `--disable-built-in-wake-word` expected to be present only when the patched tree is installed.

CI installation. Current state:

- The `satellite` job (`.github/workflows/ci.yml`) installs only `pytest numpy PyYAML`. It checks out LVA at the lock SHA into `.lva`, applies the patches with `git -C .lva apply`, and runs `pytest -q satellite/sayso` with `SAYSO_LVA_SRC`. **It never imports LVA.** `.lva` is not on `sys.path`.
- Existing tests therefore use stubs. `test_launcher.py:198-200` falls back to `pytest.skip("linux_voice_assistant is not installed")` when the import fails, and `test_lva_compat.py:290-291` skips when `SAYSO_LVA_SRC` is unset. In CI today, the source-text checks run and nothing imports the real module.

Proposal:

- In CI, install the patched LVA into the satellite job's Python: `python -m pip install ./.lva` after the patches apply, plus the system `libmpv` that `python-mpv` needs. Feasibility on `ubuntu-latest` (for example `soundcard` import without a sound server) is unverified. Needs a trial run.
- The new real-import tests must **fail** when `CI` is set and the import fails: `if os.environ.get("CI"): pytest.fail(...)`, else `pytest.skip(...)` with a reason. This keeps local runs from breaking when LVA is not in the venv, and prevents the silent skip in CI. Note: `scripts/check` runs `pytest -q -p no:homeassistant satellite/sayso` in the root venv, where LVA is usually absent, so those tests will skip locally. That is visible with `-rs`.
- Requires editing `.github/workflows/ci.yml`. See open question 7.

## 10. Mocked call signatures to re-check

Every fixture or fake that stands in for LVA. "v2.2.1" is the real signature. "Match" means the fake's shape already fits v2.2.1.

| Fake (file) | Fake signature | v2.2.1 | Match? |
|---|---|---|---|
| `_UpstreamProtocol._tts_finished` (`test_lva_compat.py:25-57`) | `(self, pipeline_ended: bool = False)` | `pipeline/standard.py:463` same | Yes |
| `_UpstreamProtocol.handle_voice_event` (same) | `(self, event_type, data)` | `standard.py:142` same | Yes |
| `_UpstreamProtocol.handle_audio` (same) | `(self, audio_chunk, audio_chunk_2=None)` | `standard.py:265` same | Yes |
| `_UpstreamProtocol._start_audio_streaming` (same) | `(self, phrase)` | `standard.py:449` `(self, wake_word_phrase)` | Yes (positional) |
| `_UpstreamProtocol.duck` / `unduck` (same) | `(self)` | `standard.py:379`, `389`: `(self, owner="conversation")` | Yes for the overlay's calls, but the fake omits `owner` |
| `_UpstreamProtocol.stop` (same) | `(self)` | none. `mute()` `standard.py:403`, `reset()` `:408` | **No** (name gone) |
| `_UpstreamProtocol._emit` (same) | `(self, *args)` | `standard.py:437` `(self, event, data=None)` | Yes |
| `_UpstreamProtocol._pipeline_active` (same) | attribute `False` | `standard.py:118` attribute | Yes, but on the pipeline, not the protocol |
| `process_audio(state, mic, blocksize)` (`test_lva_compat.py`, `test_process_audio.py:240-241, 268-269, 306-307`) | 3 args | `__main__.py:884` 4 args | **No** |
| `_UpstreamReconnectingRecorder(mic, n_channels, block_size)` (`test_lva_compat.py`, `_install_reconnecting_lva`) | 3 args; `_open` uses `mic.recorder(samplerate=16000, channels=, blocksize=)` | `microphone.py:165` 4 args; `_open` `:204` kwargs match | **No** (arity), kwargs yes |
| `_refresh_mic(self)` (same) | no args | `microphone.py:243` | Yes |
| `lva_main._ReconnectingRecorder` (`test_lva_compat.py:224`) | class on `__main__` | `microphone.py:162` only | **No** (location) |
| `lva_main.run()` (`test_launcher.py`, `test_process_audio.py:41, 88`) | no args | `__main__.py:1075` | Yes |
| `satellite.VoiceSatelliteProtocol = object` (`test_launcher.py`, `test_lva_compat.py:119`) | `object` | `satellite.py:83` class | Stub only; reflect real class in compat test |
| `LVAEvent` stubs (`test_*` files listed below) | `WAKE_WORD_DETECTED` only in `_LVAEvent` (`test_lva_compat.py:21-23`); others add `IDLE`, `LISTENING` | `peripheral_api/v1/api.py:177, 179, 188` | Values match. `IDLE` is missing from `test_lva_compat.py`'s stub, but `_sayso_reject_wake` (`events.py:466`) needs it when that path runs. |
| `MicroWakeWord`, `OpenWakeWord` stubs (`test_launcher.py:86-125`) | `process_streaming`, `debug_probabilities`, `probability_cutoff` | `wake_word/detection.py:252, 259` (`isinstance`) | Not used by the overlay in v2.2.1 (wake goes through `process_wake_words`). Retire only with approval. |
| `_LVA_STOP_WORD_TAIL` text (`test_launcher.py:86`) calls `state.satellite.stop()` | `state.satellite.stop()` | `stop_word.py:72` `process_stop_word`; `__main__.py:1027-1029` `state.stop_word_requests.handle_detection()` | **No.** The stop word no longer calls `satellite.stop()`. Rewrite the expectation. |
| `libmpv.mpv.MPV`, `LibMpvPlayer._on_end_file(self, event)` (`test_playback.py`, `test_cli.py`) | fakes | `player/libmpv.py:51`, `:196` | Yes |
| `mpv_player.MpvMediaPlayer(device=)` (`test_playback.py:139-144, 165-170`, `test_cli.py:120-125`) | fake | `mpv_player.py:21` | Yes |
| `linux_voice_assistant.webrtc`, `.models` stubs (`test_launcher.py:340-352`) | modules | `webrtc.py:6`, `models.py:176` | Names exist |
| `linux_voice_assistant.external_wake.set_provider` (`test_process_audio.py:27-32`) | stub | Not in v2.2.1 | Stays a stub. Real module created by patch 0002. |

Lesson from the precedent (`docs/PLAN_lva_1_1_18.md:15-18`): `_tts_finished` gained a `pipeline_ended=` keyword upstream, and a fake with no kwargs in `test_tracing.py` would have broken on an explicit forward. The fakes passed because they were written to the old shape. The repo's precedent plan does not mention v1.1.17. The brief's reference to a "v1.1.17 lesson" could not be found in the repo.

Retired-test risk: `test_launcher.py` stop-word tests exec the patch-0002 hunk text (`test_launcher.py:86-230`) and call `satellite.stop()`. They must be re-pointed to the rewritten hunk. Their assertions (stop still works with builtin wake disabled, handle audio not called when disabled) keep their intent.

## 11. Deploy notes (Pi, not executed)

Procedure from `docs/PLAN_satellite_deploy_docs.md:9-20` (same in `satellite/README.md:202-209`):

1. Rebuild `/opt/sayso-satellite/linux-voice-assistant` at the tag in `pyproject.toml`, beside the live tree, then `git apply` `patches/0001-*` and `patches/0002-*` in order.
2. `uv sync --frozen --inexact --no-install-package linux-voice-assistant` from `/opt/sayso-satellite`.
3. `sudo systemctl restart sayso-satellite`.

Gaps in the procedure:

- Step 1 says "build it beside the live tree and swap it in", but no document in the repo says how the patched tree gets into the venv. Step 2 leaves LVA alone, so the install step is missing. Open question 9.
- The tag must be `v2.2.1`, and the lock must match it. The `aioesphomeapi` override (section 8) must be decided first.

Pi-only files that might import moved LVA modules:

- `wake/koda_stream.py`, `wake/koda_check.py`, `wake_led.py`: no direct `linux_voice_assistant` reference in the repo (`rg`, section 4). They reach LVA only through `events.py` (`events.py:10`: `from . import wake_led`; `events.py:13` `SaySoExternalWakeHook`) and `hook.py:240-242` (lazy `from linux_voice_assistant.external_wake import set_provider`). After the port they need no LVA module paths beyond those in section 4. `koda_stream` is selected only when `wake_word.provider == "koda_stream"` (`launcher.py:44-49`).
- v1 module paths those files would have needed, from repo evidence: only `linux_voice_assistant.external_wake` (`hook.py:241`) and `linux_voice_assistant.events` (`events.py:158`). Both are covered by patch 0002 and the shim.

Hardware verification after deploy: one live wake, one command, one TTS reply, plus a journal check. The user has declined scripted or staged voice tests (memory: `no-scripted-voice-tests`), so use existing captures and replays where possible.

## 12. Verification

Gate (every slice that changes code):

1. `scripts/check` (`scripts/check` runs `ruff check .`, `ruff format --check .`, the repo tests, and `pytest -q -p no:homeassistant satellite/sayso`).
2. `pytest -q -p no:homeassistant satellite/sayso`.
3. `uv lock --check`, from `satellite/`.

Patch and build checks (slice 2 and any patch change):

4. Fresh depth-1 clone: `git clone --depth 1 --branch v2.2.1 https://github.com/OHF-Voice/linux-voice-assistant <new-empty-dir>`.
5. `git -C <dir> apply --verbose <abs>/satellite/patches/0001-sayso-stable-device-name.patch` and then `0002`. Both must exit 0. This is the exact CI sequence (`ci.yml`, job `satellite`).
6. `python -m py_compile` on the patched `linux_voice_assistant/__main__.py`, `models.py`, `microphone.py`, `external_wake.py`, `events.py` in the scratch tree. Compile only, no import.
7. `SAYSO_LVA_SRC=<that dir> pytest -q -p no:homeassistant satellite/sayso` (matches CI's satellite job).

Real-import checks (slices 1, 3, 4, and 5):

8. In a throwaway venv outside the repo, `uv sync --frozen` in `satellite/` (or install the patched LVA), then `CI=1 pytest -q -p no:homeassistant satellite/sayso/test_lva_compat.py -rs`. Requires no skips.
9. The same test against v1.1.18 must fail for the moved names (proves it detects the change).

No-comments check: `AGENTS.md` says `tests/test_no_comments.py` enforces the rule for `.py` and `.sh`. Re-run `scripts/check` after every slice.

Ruff: `ruff format --check .` on new test code.

Not verified here: items 2, 3, 4-9. The implementer runs them after the baseline (slice 0).

## 13. Open questions

These need a user decision. Each one has a recommendation; none is decided here.

1. **Test rule vs. the port.** The global rule says never delete or weaken assertions. Several fixtures describe v1 shapes that no longer exist (section 10): `_UpstreamProtocol.stop`, the 3-arg `process_audio` and `ReconnectingRecorder` fakes, the patch-0002 hunk-text tests, and `satellite.stop()` in the stop-word tail. Recommendation: re-target fixtures to v2.2.1 names and keep every assertion's intent. Retiring the three audio-settings tests (`test_audio_settings.py:70-100`) needs explicit approval, and only if slice 8 runs.
2. **Sendspin.** Pass `--enable-sendspin-bridge 0` in `launcher.py`? v2.2.1 defaults it to `1` (`LVA __main__.py:117-120`), and v1.1.18 has no Sendspin. Recommendation: pass `0` to keep current behavior. Does the Pi run a Sendspin player (Music Assistant Local Audio)? The repo does not say.
3. **Wakeup chime.** Keep the overlay's own `wakeup` so LVA's `wakeup_sound` never plays on a SaySo wake (section 6.4)? Recommendation: yes.
4. **Voice pipeline.** The Second-verification pipeline runs the pre-wake audio path and conflicts with the overlay's `wake_word_audio_bytes` (section 6.2). Options: (a) patch both pipeline classes and accept whichever is chosen, (b) pass `--voice-pipeline standard` each start (overwrites the saved preference, `LVA __main__.py:303-307`), (c) reject Second-verification in the overlay. Recommendation: (a), plus a test for the overwrite path.
5. **`aioesphomeapi` override.** Bump `override-dependencies` to `46.33.0` (matching LVA), or remove it? Recommendation: bump.
6. **Builtin wake cost.** The flag skips wake scoring but not feature extraction (`LVA __main__.py:1011`, needed for the stop word). Accept that, or add a second flag? Recommendation: accept for now.
7. **CI.** The real-import test needs LVA and `libmpv` installed in the `satellite` CI job, which means editing `.github/workflows/ci.yml`. The memory `no-hassfest-hacs-workflows` says the user has rejected workflow changes before, and the `gh` token lacks the workflow scope. Ask before editing. Without it the real-import test can only run locally.
8. **Lock diff size.** The "only the LVA entry changes" rule cannot hold: v2.2.1 requires `websockets==17.4`, `pymicro-wakeword==2.5.0`, `pulsectl-asyncio==1.3.2` (section 8). Confirm the broader diff is acceptable. Also confirm the `version = "0.0.0"` behavior after `uv lock`.
9. **Pi install step.** Which command puts the patched v2.2.1 tree into the venv? The repo's deploy doc (`docs/PLAN_satellite_deploy_docs.md:9-20`) does not say. The implementer must confirm it on the device, not guess.
10. **Pi architecture.** `Dockerfile:17-20` has an armv7 constraint (`setuptools<83`, the `pyopen-wakeword` build). The repo does not say whether the Pi is armv7 or aarch64.
11. **Stop-word semantics.** v1.1.18 `stop()` discards the stop-word id from `active_wake_words` (`v1.1.18 satellite.py:998`). v2.2.1 handles the stop word through `state.stop_word_requests` (`LVA __main__.py:1027-1029`). Map `stop` to `mute`/`reset` as the overlay's current behavior needs, or port v1's discard? Needs a decision; the behavior is user-visible (a stop word that stays active).
12. **Architecture note.** Patch 0002's hunk moves the feed location to after WebRTC, as in v1. `ARCHITECTURE.md:171-174` says the overlay "does not wrap or replace LVA's `record()` path". The native-rate wrapper at `process_audio.py:189-200` wraps `mic.recorder`, which is already true in v1. No doc change planned; confirm.

## 14. Result of this planning pass

- Patches fail on v2.2.1 (section 5.1). Both rewrite; neither drops.
- `process_audio` arity changed, and the protocol-level wake and pipeline hooks moved to `satellite.pipeline`. Three protocol attributes the overlay reads at install time (`handle_voice_event`, `_tts_finished`, `stop`) are not defined in `satellite.py`; unless the `APIServer` base class defines them, launcher start fails with `AttributeError`. Several more fail silently.
- Sendspin turns on by default (a new behavior to decide).
- Redundant overlay code exists (audio settings, the `WAKE_WORD_AUDIO` feature bit). Removal needs approval.
- Real-import CI coverage is currently zero. Closing it needs a workflow change.

## 15. Decisions (orchestrator, 2026-12-12)

Status at this point:

- Slice A (sendspin flag and launcher work) is done. Patches 0001 and 0002 apply cleanly to a fresh depth-1 clone of `v2.2.1` (`git apply` exit 0 each; the `__main__.py` hunks land with offsets only).
- Slice B (pin and lock, section 3 slice 3) is done. `satellite/pyproject.toml` pins `tag = "v2.2.1"` and `aioesphomeapi==46.33.0`. `satellite/uv.lock` was regenerated by uv only. The LVA source is `?tag=v2.2.1#a9363adc83906b06fe9829e9a89f37b4922293fb`. `tag` resolves without `^{}`, so it is a lightweight tag and the commit SHA is the tag SHA. `uv lock --check` passes and the CI SHA parse prints the 40-hex SHA.
- Extra pyproject change (reported): `requires-python` changed from `>=3.12` to `>=3.12,<3.15`. Reason: `uv lock` fails without it. Re-locking the unchanged v1.1.18 pin with uv 0.13.14 fails the same way, so this is a uv-resolution fact, not an LVA-only one. The failing split is `python_full_version >= '3.15'`, and `onnxruntime==1.32.0` (a direct overlay dependency, also pulled by `livekit-wakeword`) has no 3.15 wheels. The old lock passes `uv lock --check` only because `--check` reads the stored resolution and does not re-resolve. Any future `uv lock --upgrade-*` on this tree needs this cap, or an onnxruntime that ships 3.15 wheels.
- Lock changes (`uv lock` output): `aioesphomeapi` 46.31.0 to 46.33.0; `linux-voice-assistant` to v2.2.1; `pymicro-wakeword` 2.4.1 to 2.5.0; `websockets` 12.0 to 17.4; new `pulsectl-asyncio` 1.3.2 and its dependency `pulsectl` 24.12.0. The resolution-markers block collapses from the three 3.15 split markers to one marker, because of the cap. Matches the section 8 table.

Decisions on section 13 open questions:

1. Test rule vs. the port: re-target fixtures to the v2.2.1 names and keep each assertion's intent. Do not weaken or delete any assertion. Replace the audio-settings overlay tests (`test_audio_settings.py:70-100`) with a real-import assertion that LVA's pipeline start request carries `volume_multiplier` 1.0, `auto_gain` 0, and `noise_suppression_level` 0. Only after that passes may `_with_unity_audio_settings` be removed (slice 8).
2. Sendspin: pass `--enable-sendspin-bridge 0` from `launcher.py`. Done in slice A.
3. Wakeup chime: keep the overlay's own `wakeup`, so LVA's `wakeup_sound` never plays on a SaySo wake.
4. Voice pipeline: option (a). Install hooks on both `StandardPipeline` and `WakeWordVerificationPipeline`. The overlay must not overwrite a `wake_word_audio_bytes` value that upstream already set. Add a test for the overwrite path.
5. `aioesphomeapi` override: bumped to `46.33.0` (done in this slice).
6. Builtin wake cost: accepted. The flag skips wake scoring but still runs feature extraction, which the stop word needs.
7. CI: edit `.github/workflows/ci.yml` so the `satellite` job installs the patched LVA and `libmpv`, and so the real-import test fails (does not skip) under CI. Not done in slice B: it is outside this slice's file scope and is slice 10. The workflow change still needs the user's go-ahead, per `no-hassfest-hacs-workflows`.
8. Lock diff size: accepted (the wider diff listed above).
9. Pi install step: resolved on the Pi at deploy time, together with the user.
10. Pi architecture: resolved on the Pi at deploy time, together with the user.
11. Stop word: v2.2.1 handles the stop word through `state.stop_word_requests`. Drop the overlay's `protocol.stop` wrapper if nothing in v2.2.1 calls `stop`. Otherwise port it. Either way, add a test that proves stop still stops TTS and timers with the builtin wake disabled.
12. Architecture: no `ARCHITECTURE.md` change.

Verification gate for slice B (recorded for the record):

- `cd satellite && uv lock --check`: pass.
- `git diff --stat satellite/uv.lock`: see the lock diff above.
- CI SHA parse (`lva_pin` logic) prints `a9363adc83906b06fe9829e9a89f37b4922293fb`.
