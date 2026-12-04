import time

import numpy as np

from .capture import WakeCaptureRing
from .koda_check import KodaCheck


class _Scorer:
    def __init__(self, score):
        self.score, self.fed = score, 0

    def initial_state(self):
        return {}

    def frontend(self, audio, state):
        self.fed += audio.size
        return np.zeros((1, audio.size // 320, 1), np.float32), state

    def score_features(self, features):
        return self.score


def _ring_with(samples):
    ring = WakeCaptureRing(16000 * 4)
    ring.append((np.ones(samples, np.int16) * 1000).tobytes())
    return ring


def _run(score, *, extra, reset=False):
    ring = _ring_with(16000)
    scorer, rejected = _Scorer(score), []
    t = KodaCheck(
        scorer, -13.0, 400, poll_s=0.2 if reset else 0.005, timeout_s=0.5
    ).start(ring, 16000, rejected.append)
    if reset:
        time.sleep(0.05)
        ring.append(np.ones(1000, np.int16).tobytes())
        ring.reset()
    ring.append((np.ones(extra, np.int16)).tobytes())
    t.join(2)
    return rejected, scorer.fed


def test_rejects_low_score_after_post_window():
    rejected, fed = _run(-20.0, extra=8000)
    assert rejected == [-20.0] and fed == 16000 + 6400


def test_keeps_high_score():
    assert _run(-5.0, extra=8000)[0] == []


def test_fails_open_when_audio_never_arrives():
    assert _run(-20.0, extra=100)[0] == []


def test_stops_when_ring_reset_drops_unread_audio():
    assert _run(-20.0, extra=8000, reset=True)[0] == []


class _Peak:
    def __init__(self, best):
        self.best, self.lengths = best, []

    def embed(self, audio, reuse=None):
        self.early = audio.size
        return []

    def scores(self, audio, hops, reuse=None):
        self.lengths.append(audio.size)
        return [1.0 if j == self.best else 0.0 for j in range(hops)]


def test_anchors_on_the_wake_peak_and_pads_a_fresh_ring():
    ring = _ring_with(16000)
    scorer, rejected, peak = _Scorer(-20.0), [], _Peak(best=5)
    t = KodaCheck(
        scorer, -13.0, 400, 1000, peak=peak, poll_s=0.005, timeout_s=0.5
    ).start(ring, 16000, rejected.append)
    ring.append(np.ones(16000, np.int16).tobytes())
    t.join(2)
    assert rejected == [-20.0]
    assert peak.early == 32000 + 3 * 1280 and peak.lengths == [32000 + 7 * 1280]
    assert scorer.fed == 16000 + 6400


def _staged(score, reject_margin=None):
    ring = _ring_with(16000)
    scorer, rejected = _Scorer(score), []
    t = KodaCheck(
        scorer,
        -13.0,
        400,
        early=((200, -14.0),),
        margin=3.0,
        reject_margin=reject_margin,
        poll_s=0.005,
        timeout_s=0.5,
    ).start(ring, 16000, rejected.append)
    ring.append(np.ones(8000, np.int16).tobytes())
    t.join(2)
    return rejected, scorer.fed


def test_clear_reject_is_decided_at_the_early_stage():
    rejected, fed = _staged(-20.0)
    assert rejected and fed == 16000 + 3200


def test_borderline_score_waits_for_the_full_window():
    rejected, fed = _staged(-12.5)
    assert rejected == [] and fed == 16000 + 6400


def test_reject_margin_decides_a_near_threshold_reject_early():
    rejected, fed = _staged(-15.5, reject_margin=1.0)
    assert rejected and fed == 16000 + 3200
    rejected, fed = _staged(-12.5, reject_margin=1.0)
    assert rejected == [] and fed == 16000 + 6400


class _DropPeak:
    profile = [0.1, 0.2, 0.3, 0.7, 0.9, 0.5, 0.95, 0.95]

    def __init__(self):
        self.spans = []

    def embed(self, audio, reuse=None):
        self.spans.append(audio.size)
        return [None] * audio.size

    def classify(self, embs, hops):
        return self.profile[:hops]


def test_peak_search_stops_at_the_first_drop_after_the_detection():
    ring = _ring_with(16000)
    scorer, rejected, peak = _Scorer(-20.0), [], _DropPeak()
    t = KodaCheck(
        scorer,
        -13.0,
        400,
        1000,
        peak=peak,
        stop_at_drop=True,
        poll_s=0.005,
        timeout_s=0.5,
    ).start(ring, 16000, rejected.append)
    ring.append(np.ones(16000, np.int16).tobytes())
    t.join(2)
    assert max(peak.spans) == 32000 + 3 * 1280 + 2 * 1280
    assert rejected and scorer.fed == 16000 + 6400


def _labial(bg_level, onset):
    ring = WakeCaptureRing(16000 * 6)
    ring.append(
        (np.ones(48000, np.int16) * bg_level).tobytes()
        + (np.ones(16000, np.int16) * 1000).tobytes()
    )
    scorer, rejected = _Scorer(-2.0), []
    scorer.onset = onset
    t = KodaCheck(
        scorer, -13.0, 400, labial=4.0, quiet_db=-60.0, poll_s=0.005, timeout_s=0.5
    ).start(ring, 64000, rejected.append)
    ring.append(np.ones(8000, np.int16).tobytes())
    t.join(2)
    return rejected


def test_labial_onset_is_rejected_in_a_quiet_room():
    assert _labial(1, 5.0)


def test_labial_onset_is_kept_with_tv_on():
    assert _labial(1000, 5.0) == []


def test_velar_onset_is_kept_in_a_quiet_room():
    assert _labial(1, 2.0) == []
