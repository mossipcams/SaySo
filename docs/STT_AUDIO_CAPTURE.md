# STT audio capture

Status: operational.

## Why

Before tuning gain, moving the microphone, or blaming the model, there must be
an artifact that can be listened to. This records the exact post-processing PCM
handed to Home Assistant, at the single point where it leaves the satellite, so a
captured WAV is byte-identical to what Faster Whisper received. It is not a
re-recording and not a re-derivation.

Each command capture begins with 1.2 seconds of silent PCM. This advances
Home Assistant's external VAD through its observed startup delay while the
satellite holds microphone audio in the wake ring; the saved WAV continues
immediately with the buffered microphone audio, which is flushed in the same
open path as the primer. The primer alone is the VAD warm-up — an earlier
1.2-second wall-clock hold on top of it was removed as latency work
(`docs/PLAN_SATELLITE_LATENCY_BARGE_IN.md`, Phase 1). If the live A/B shows
the command onset clipped, HA is dropping pre-VAD-ready audio and the hold
must be restored.

## Where the tap is

`satellite` -> LVA capture -> **native-rate capture, no resample** (see
`satellite/sayso/process_audio.py`): the PipeWire graph runs the mic at its
native 16 kHz with no resample — see the "PipeWire graph rate" subsection in
`satellite/README.md` -> AGC/NS stage pinned off (auto_gain 0, noise_suppression 0) -> wake hook
-> `satellite.handle_audio` -> Home Assistant.

The silence pre-roll uses the same `handle_audio` tap before the wake ring is
flushed.

The tap wraps `handle_audio` in `satellite/sayso/events.py`. Recording happens
immediately before the send, so nothing between the tap and Home Assistant can
change the bytes.

## What is written

Under `stt_capture_dir` (default `/var/lib/sayso-satellite/stt_capture`):

```text
commands/<run-id>.wav      one per command, 16 kHz mono int16
commands/<run-id>.json     sidecar
failures/<run-id>_<reason>.wav   one per failed command
failures/<run-id>_<reason>.json  sidecar
```

Failure reasons: `empty_transcript`, `pipeline_error`.

The sidecar records the processing chain so a listening session can be tied
back to the exact settings that produced it: `capture_rate`, `sample_rate`,
`mic_gain_db`, `noise_suppression`, `auto_gain`, sample count, duration, peak,
RMS (linear and dBFS), post-resample `clip_count`, native-rate `native_clip_count`
(clips since `begin_command`, counted before resample), transcript, and the
preroll `underflow` flag.

## Configuration

```yaml
audio:
  sample_rate: 16000        # transport rate to Home Assistant (fixed)
  capture_rate: 16000       # eMeet native rate; equals sample_rate, so no resample
  mic_gain_db: 0.0          # raw mic signal; no gain applied
  noise_suppression: 0      # stay off until a test proves it helps
  auto_gain: 0              # no AGC
  aec_gate_ms: 0            # no extra delay; mic opens as soon as playback ends
  stt_capture_enabled: true
  stt_capture_dir: /var/lib/sayso-satellite/stt_capture
```

The deployed voice path applies no gain, no AGC, no noise suppression, and no
AEC processing. The only remaining processing is inside the eMeet microphone,
and it cannot be disabled. Home Assistant receives `auto_gain: 0`,
`noise_suppression: 0`, and volume 1.0, so its speex-based audio enhancer
stays off.

`mic_gain_db`, `noise_suppression`, and `auto_gain` are pinned from this file at
startup and cannot be changed at runtime. Home Assistant still shows its mic
volume, auto gain, and noise suppression entities, but writing them is a no-op:
upstream re-reads all three inside the capture loop, so leaving them live would
let a slider drag re-scale the audio Whisper sees and re-instantiate the WebRTC
processor mid-stream. Change these in config and restart the service.

Capture is **on by default** so the milestone artifact exists. Writes happen on a
dedicated thread with a bounded queue; a slow disk drops the oldest pending
capture rather than stalling the audio thread. Retention is bounded by count
(500 commands) and age (14 days), pruned at write time.

## Milestone 0 acceptance: listen to the WAV

1. Check the input path and level:

   ```bash
   sayso-satellite test-mic        # records at capture_rate, reports RMS/peak/clip
   ```

2. Start the satellite and speak a command from
   `satellite/benchmarks/commands.json`:

   ```bash
   sayso-satellite start
   ```

3. Find the newest command capture and play it:

   ```bash
   ls -t /var/lib/sayso-satellite/stt_capture/commands/*.wav | head -1
   ```

4. **Listen.** The WAV must clearly sound like the words spoken.

If it does, the audio path is not the articulation problem and the next lever is
the benchmark's gain recommendation. If it does not, the sidecar's `peak`,
`rms_dbfs`, and `clip_count` say whether the cause is level, and the
`underflow` flag says whether the preroll trim was wrong.

`underflow` is set only when the capture ring held the requested preroll and
overwrote it before the handoff ran — a real defect worth chasing. It is *not*
set when the trim simply reaches back before the last rearm, which happens
whenever a wake lands within `wake_skip_ms` of a response finishing; that case
is logged at debug level as a cold start.

## Confirming the file equals what Home Assistant got

The tap is covered by byte-equality tests
(`satellite/sayso/test_stt_tap.py`): the WAV contents are compared directly
against the bytes passed to `handle_audio`. There is no second code path that
could produce a different file.

## Escalation

If the captured WAV sounds correct but transcription still fails on difficult
entity names, the remaining cause is reverberation or distance, not the audio
path. Steps, in order:

1. Reposition and reorient the microphone (off-axis, away from walls and the
   speaker).
2. Re-run the 20-command benchmark closer vs at normal speaking distance.
3. If distance remains the limit, move to a far-field microphone array. That
   changes capture ownership and requires an `ARCHITECTURE.md` update at that
   time.
