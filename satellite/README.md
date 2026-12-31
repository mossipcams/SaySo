# SaySo reference satellite

Optional SaySo reference satellite for OHF-Voice/linux-voice-assistant. It uses
Home Assistant’s standard voice pipeline. The SaySo Home Assistant integration
does not manage or require this bundled satellite; any compatible Home Assistant
voice satellite works.

## Audio path

Linux Voice Assistant (LVA) owns microphone capture, volume normalization,
WebRTC audio processing, Home Assistant transport, and speaker playback. After
each processed audio block, LVA forwards the same PCM to registered external
wake providers. The SaySo overlay registers an external wake hook for LiveKit
wake-word detection on that feed. It does not wrap LVA's `record()` path or
create a second capture path.

The overlay owns one deliberate resample and the capture timeline:

- Upstream LVA hardcodes `samplerate=16000`, which makes the audio server
  resample the device implicitly. The overlay wraps `process_audio`, opens the
  recorder at `audio.capture_rate` (44.1 kHz for a Snowball-class mic), and
  resamples **once** to 16 kHz through a continuous polyphase resampler
  (`satellite/sayso/wake/capture.py`). No per-block interpolation.
- One `WakeCaptureRing` is the single source of truth for sample order. Wake
  inference reads a window from it, the detection carries the window's end
  sample index, and the wake→STT handoff drains
  `[detection_index - wake_skip_ms, end)` atomically. Each sample reaches Home
  Assistant exactly once, in order, regardless of when the detection thread
  runs. See `satellite/sayso/wake/hook.py`. With `--disable-built-in-wake-word`,
  live STT is produced only by the overlay ring (`flush_preroll` and
  `_forward_live`); LVA does not send a second copy via `handle_audio`.
- `wake_word.wake_skip_ms` is a **lookback**, not a skip: it starts the handoff
  that far *before* the detection boundary so a command spoken straight through
  the wake word ("SaySo turn on the TV") keeps its onset. It is bounded on both
  sides: below by the detection lag (v9b at an 80 ms hop: a 0-60 ms lower
  bound from a front-pad tail cut and an 80-220 ms upper bound from an end-pad
  tail cut; at the old 160 ms hop these were 40-140 / 160-280 ms), above by Home
  Assistant's VAD, which opens on any prepended wake-word audio and then times
  out during the speaker's pause, closing STT before the command arrives.
  The 120 ms default sits below the detection lag's upper bound because a
  220 ms lookback leaked the Koda tail into STT. The worst-case prepended
  wake audio (120 ms if the
  lag were 0) stays under the 280 ms burst that closed HA's STT window.
  Running inference every 80 ms costs about 45% of one Pi core versus 33% at
  160 ms.
  Trimming to the real phrase end is the actual fix — see issue #49.
- The microphone does not open until any in-flight playback has genuinely
  finished, plus an optional `audio.aec_gate_ms` delay. That delay only
  postpones when the mic opens; it does not remove samples from the STT
  payload (`flush_preroll` still emits `[trim, now]`). Default is 0. There is
  no AEC on this path (`webrtc-noise-gain` exposes AGC/NS only).
- Gain is a single fixed `audio.mic_gain_db` multiply applied once, not a
  runtime lookup. AGC and NS are pinned from config; the default is NS off. The
  deployed satellite runs `mic_gain_db: 0.0` and `aec_gate_ms: 0`, so no
  processing is applied to mic audio.
- The exact PCM sent to Home Assistant is retained. See
  `docs/STT_AUDIO_CAPTURE.md` for the milestone-0 listening check.

Upstream LVA lives in `linux-voice-assistant/` and must stay mergeable. Custom
code is only under `sayso/` plus patches:

- `patches/0001-sayso-stable-device-name.patch` (`--device-name` for stable HA device id)
- `patches/0002-lva-external-wake-provider.patch` (processed PCM external wake hook, `--disable-built-in-wake-word`, and `linux_voice_assistant/events.py` re-exporting `LVAEvent`). With `--disable-built-in-wake-word` it also skips `satellite.pipeline.handle_audio` and the built-in wake-word detection block; the stop word stays live. The launcher passes `--enable-sendspin-bridge 0`.

LVA is pinned to v2.2.1 in `pyproject.toml`. CI applies the patches to that tree, installs it, and runs the real-import tests in `satellite/sayso/test_lva_compat.py`. Locally those tests skip unless LVA is installed. A running satellite still needs its `/opt/sayso-satellite` venv rebuilt from the patched tree.

`satellite.name` in `config.yaml` is the friendly display name passed to LVA `--name`.
`satellite.device_name` is the stable Home Assistant device id passed to LVA `--device-name`
(for example `sayso-living-room`).

## Wake model

Copy `models/sayso.onnx` and `models/sayso-verifier.npz` to
`/opt/sayso-satellite/models/` before start. Production is living2 LiveKit
plus the mel verifier. See `models/README.md` and `models/sayso_eval.json`
(threshold 0.5 and verifier 0.445).

### Koda stream provider and Koda check (opt-in)

`wake_word.provider: koda_stream` runs the streaming Koda ONNX
(`wake/koda_stream.py`, needs onnxruntime) instead of LiveKit. The default
`livekit` provider is unchanged. The provider accepts the same wake keys
(`phrase`, `threshold`, `refractory_seconds`, ...) and loads
`wake_word.model` as the streaming ONNX.

`wake_word.koda_check` (a Moonshine streaming model directory) enables the
Koda check (`wake/koda_check.py`). After a wake fires, it rescores the audio
around the detection while the run streams to Home Assistant and aborts the run
if the wake is rejected. Its keys are:

- `koda_check_threshold`, `koda_check_margin`, `koda_check_reject_margin`,
  `koda_check_early` (list of `[post_ms, threshold]` checkpoints)
- `koda_check_pre_ms` / `koda_check_post_ms`: audio around the detection
- `koda_check_peak_hops`, `koda_check_stop_at_drop`, `koda_check_labial`,
  `koda_check_quiet_db`: peak search and quiet-room rejects
- `koda_check_align` with `anchor_model`: align the peak on the LiveKit model
  (nf4); the file must exist when alignment is on

With the Koda check off, `koda_stream` detections run without a veto.

### Wake word arbitration (opt-in, Kiosk-compatible)

Wake word arbitration is **off by default** (`wake_word.arbitration: false`).
Enable it when several voice satellites on one LAN might hear the same wake
word. Each device compares claims using loudness over its own background noise.
When claim packets are received, the strongest claim in the initial window
starts the Home Assistant voice pipeline on that device. Quieter peers stay
idle with no chime and no pipeline activity on the loser.

The SaySo overlay reimplements the Kiosk Satellite wake arbitration wire
protocol independently for interoperability. See the [Kiosk Satellite
repository](https://github.com/jxlarrea/kiosk-satellite), its
[`voice-satellite.md` documentation](https://github.com/jxlarrea/kiosk-satellite/blob/main/docs/voice-satellite.md),
and its [LICENSE](https://github.com/jxlarrea/kiosk-satellite/blob/main/LICENSE).

| Key | Default | Range | Purpose |
| --- | --- | --- | --- |
| `wake_word.arbitration` | `false` | boolean | Participate in LAN wake arbitration. |
| `wake_word.arbitration_window_ms` | `400` | 100–500 | Duration of each decision window. Total watch is twice the configured window. |
| `wake_word.arbitration_offset_db` | `0.0` | −30–30 | Added to the measured level on this device. Calibrate per device. |

Peers exchange JSON claims on UDP port **2330**, with broadcast to
`255.255.255.255` and unicast to addresses learned from periodic hello packets.
Scores are relative loudness in dB over the local noise floor on processed 16 kHz
PCM. A louder rival in the initial window suppresses the wake on this device
before Home Assistant sees a pipeline start. After a local win, a rival that
arrives in the **late** window (between one and two arbitration windows after
this detection) can still stand down an in-flight voice turn while STT is active.
Late stand-down stops once STT has completed on this device. In the late window,
the same energy is a tie and the peer with the lexicographically smaller claim
`id` wins, matching Kiosk. If bind or send fails, the overlay **fails open** for
that wake and keeps trying the socket on a five-second retry interval. A local
Koda check rejection after a win sends no retract on the wire. The other peer may
already have yielded.

Use the same Koda phrase on every participating device. Each device needs a
compatible Koda model installed. Devices do not need an identical model file.
Use the same arbitration window on every device when that simplifies setup.
Calibrate `arbitration_offset_db` separately on each device from its own
hardware and placement.

On the SaySo reference satellite, add the three arbitration keys under the
existing `wake_word` section in `/etc/sayso-satellite/config.yaml`:

```yaml
wake_word:
  arbitration: true
  arbitration_window_ms: 400
  arbitration_offset_db: 0.0
```

On a Kiosk Satellite tablet, open **Wake Word → Wake Word Arbitration**, enable
arbitration, and set the same wake phrase. All participants need a LAN segment
that forwards UDP broadcast between clients. Access-point client isolation
blocks peer discovery. [Kiosk Satellite](https://github.com/jxlarrea/kiosk-satellite).

### ReSpeaker XVF3800

Set `audio.input_device` to the board's PipeWire source. The board's default
stereo output is one processed channel plus one speech-recognition channel; to
use only the four-mic speech-recognition beam run Seeed's `xvf_host.py`
`AUDIO_MGR_OP_L --values 7 3` and `AUDIO_MGR_OP_R --values 7 3`. This is lost
on power loss unless `SAVE_CONFIGURATION` is run.

The wake LED (`wake_led.py`) drives the ReSpeaker XVF3800 12-LED ring when the
ReSpeaker (`2886:001a`) is connected: `flash()` shows the direction effect (dim
blue base, bright cyan toward the voice), `start_thinking()` flashes green
(0.25 s on and off), and `stop_thinking()` turns the ring off. Listening and
thinking each turn off after 30 s if no newer call arrives. When the ReSpeaker
is not connected, the eMeet behaviour is unchanged: the mute LED flashes twice
on wake and the thinking blink uses the eMeet ring signal via its hidraw node,
falling back to the mute LED when no hidraw node exists. It is best effort: it
logs at debug and does nothing when neither a hidraw node nor a
`/sys/class/leds/input*::mute` device exists. When the ReSpeaker is connected
but not writable, it logs one warning naming the udev rule below and never
falls back to the eMeet lights.

Install the udev rule so the service can open `/dev/bus/usb/*/*` for the
ReSpeaker, then reload udev and trigger the rule for that device:

```bash
sudo install -m 0644 satellite/udev/60-sayso-respeaker.rules /etc/udev/rules.d/60-sayso-respeaker.rules
sudo udevadm control --reload
sudo udevadm trigger --subsystem-match=usb --action=add \
  --attr-match=idVendor=2886 --attr-match=idProduct=001a
```

### Wake mining (opt-in)

Set `wake_word.mine_dir` to retain bounded scored 2 s windows for offline
labelling. Mining is off by default and must not affect wake detection or the
Home Assistant voice path. Each published record is an atomically renamed
directory under `records/<capture_id>/` containing `window.wav`, optional
`pre.wav` / `post.wav` ring context, and `record.json` with hashes, absolute
sample range, session id, provider, model SHA-256, score/thresholds, processing
settings, sampling reason, and quality flags. Labels stay null at capture;
`fired` records threshold crossing only, not accepted wake or user intent.

Wake acceptance/suppression and later HA/STT outcomes are separate files under
`outcomes/`, linked by `capture_id` (distinct from Home Assistant's pipeline
trace id and from STT `run_id`). Transfer is offline: run
`python scripts/wake_mine_report.py <mine_dir> --ingest` on the host to verify
hashes and write `acks/`; the satellite deletes acknowledged records via
`drain_acks()` and resumes collection after drain without restart. When a
per-class cap or the spool record/byte limit is reached, the satellite evicts the
oldest record (by `published_utc`, unacknowledged ones included) to save the new
one; evictions are counted as `evicted` in the losses stats.

## Service

The satellite runs as a **system** service under a dedicated `sayso` account,
not as a `systemd --user` unit. A user unit needs a per-user service manager
kept alive, which on DietPi means enabling lingering and pulling in
systemd-logind and the D-Bus session machinery. A system service with `User=`
avoids all of that.

```bash
sudo useradd --system --no-create-home --shell /usr/sbin/nologin \
    --groups audio sayso
sudo install -m 0644 satellite/systemd/sayso-satellite.service \
    /etc/systemd/system/sayso-satellite.service
sudo systemctl daemon-reload
sudo systemctl enable --now sayso-satellite
```

`/etc/sayso-satellite/config.yaml` and `secrets.yaml` must be readable by
`sayso`; keep `secrets.yaml` at `0640` owned by `root:sayso`.

State lives in `/var/lib/sayso-satellite`, created by systemd through
`StateDirectory=` and owned by the service user. The unit does not use `%h`:
in a system unit that specifier resolves to root's home regardless of `User=`.

### Audio without a user session

A system service has no `/run/user/<uid>`, so the audio server must be reachable
system-wide. The unit defaults to the conventional PulseAudio system-mode
socket:

```ini
Environment=PULSE_SERVER=unix:/run/pulse/native
```

Override it without editing the unit:

```bash
echo 'PULSE_SERVER=unix:/run/pipewire-0' | sudo tee /etc/default/sayso-satellite
```

If PulseAudio runs in system mode with access control, add the service user to
its group as well: `sudo usermod -aG pulse-access sayso`.

`ExecStartPre` runs `sayso-satellite wait-audio`, which polls `pactl` until the
configured source and sink appear, so startup fails fast and loudly when the
audio server is not reachable.

### PipeWire graph rate

The eMeet microphone is natively 16 kHz. A PipeWire graph that only allows
48 kHz resamples it twice (16 -> 48 -> 16 kHz), and that double resample cuts
everything above about 6.8 kHz. `satellite/pipewire/10-sayso-rates.conf` adds
16000 to the graph's allowed rates so the mic source runs at its native rate
with no resample.

Install it for the audio user (the user running the PipeWire session):

```bash
mkdir -p ~/.config/pipewire/pipewire.conf.d
cp satellite/pipewire/10-sayso-rates.conf ~/.config/pipewire/pipewire.conf.d/
systemctl --user restart pipewire pipewire-pulse wireplumber
sudo systemctl restart sayso-satellite
```

Verify with `pw-top`: the eMeet input and the `linux-voice-assistant` stream
must both show 16000. The eMeet speaker only supports 48 kHz, so it stays at
48000 while the mic runs at 16 kHz; TTS and the chimes are unaffected.

## Deploying

`/opt/sayso-satellite` is not a git checkout. Deploy from a clone on the
satellite, such as `~/SaySo`:

1. Run `git pull --ff-only origin main` in the clone.
2. Copy `satellite/sayso/`, `satellite/patches/`, `pyproject.toml` and `uv.lock`
   into `/opt/sayso-satellite/`. Leave `models/` alone.
3. Rebuild `/opt/sayso-satellite/linux-voice-assistant` at the v2.2.1 tag in
   `pyproject.toml`, then apply `patches/0001-*` and `patches/0002-*` in order with
   `git apply`. Build it beside the live tree and swap it in, so a failed build
   leaves the running code untouched.
4. Update dependencies from `/opt/sayso-satellite`:

   ```bash
   uv sync --frozen --inexact --no-install-package linux-voice-assistant
   ```

   Do not run plain `uv sync` here. It replaces the patched LVA install with the
   unpatched tag from `uv.lock`, and the satellite no longer starts.
5. Restart with `sudo systemctl restart sayso-satellite`.

Importing LVA opens the audio server, so checks run outside the service need the
same `XDG_RUNTIME_DIR` and `PULSE_SERVER` values as the service.

## Commands

Operational commands (also `/usr/local/bin/sayso-satellite`):

```text
sayso-satellite start|stop|restart|status
sayso-satellite logs
sayso-satellite validate
sayso-satellite devices
sayso-satellite test-mic
sayso-satellite test-speaker
sayso-satellite test-wake-word   # recorded-audio eval (see satellite/eval/README.md)
python3 satellite/eval/run.py --model /path/to/sayso.onnx
python3 satellite/benchmarks/run.py --model large-v3  # 20-command STT benchmark
```
