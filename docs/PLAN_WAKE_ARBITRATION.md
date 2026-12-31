# SaySo satellite wake arbitration

## Scope and sequence

1. Implement the Kiosk Satellite wake protocol and PCM energy scoring independently in `satellite/sayso/wake/arbitration.py`. Verify packet handling, ranking, timing, late contenders, peer discovery, and fail-open retry with tests in the satellite suite.
2. Add the opt-in wake settings to the satellite config and wire the arbiter into satellite startup and shutdown. Read `ARCHITECTURE.md` and inspect the wake hook, detection callback, microphone ring, and pipeline event callers before editing. Gate wakeup before turn side effects, preserve buffered speech, carry Koda rejections through the wait, and share the existing abort steps for late stand-down while STT is still active.
3. Extend the satellite tests for the wake lifecycle and protocol. The suppression audit found that corpus import drops wake-outcome sidecars and the automatic teacher can label imported records as negatives. Protect arbitration-loss records across the affected import and training paths and add regression coverage in the existing suites.
4. Document configuration and LAN setup in `satellite/README.md` and the peer channel in `ARCHITECTURE.md`.

The implementation scope is the satellite wake hook, ring and pipeline lifecycle, event handling, configuration, existing satellite tests, and the documentation above. The Kiosk Satellite app and `custom_components/sayso` are outside scope. Use its wire behavior as the interoperability reference, including the lower-ID tie-break in the late window. The Kiosk repository publishes under CC BY-NC-ND 4.0, so implement the behavior independently.

The runtime slice touches `satellite/sayso/config.py`, `satellite/sayso/launcher.py`, `satellite/sayso/wake/hook.py`, and `satellite/sayso/events.py`. The suppression slice covers the existing mining/outcome and corpus import paths under `satellite/sayso/wake/`, the automatic labelling path in `scripts/wake_train.py` as needed, and their existing tests.

## Verification

- Run the smallest relevant satellite tests after the protocol, config, and wake lifecycle changes. Cover digital silence and short buffers, known PCM, malformed and duplicate claims, ties and phrase matching, no peers, late wins and losses, socket failure and retry, and two arbiters on one fake network.
- Exercise rejection, mute, audio continuity, no side effects on loss, and late stand-down before and after STT completion. Verify suppressed losses cannot feed wake-word negatives.
- Run `scripts/check` and review the delta for scope and comment restrictions. Report the status of tablet/Pi LAN interoperability and real audio behavior without deploying.

## GitHub satellite test compatibility

PR #279 showed that the satellite CI job runs plain pytest without its asyncio plugin. Adapt the coroutine test entry points in `satellite/sayso/wake/test_wake_arbitration.py` to run through standard-library asyncio and preserve their assertions. Run that module with the satellite job's dependency set, rerun `scripts/check`, and verify the check on the updated PR.
