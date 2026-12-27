from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .capture import WakeCaptureRing
from .koda_check import KodaCheck, _pcm
from .koda_rescue_load import (
    CLIP_LEN,
    KodaRescue,
    STOCK_TH,
    build_causal_clip,
    load_koda_rescue,
)


def _i16_bytes(samples: np.ndarray) -> bytes:
    return samples.astype("<i2").tobytes()


class _Hit:
    def __init__(self, scores: list[tuple[str, float]]) -> None:
        self.scores = scores


def _alkove_mod(rows: list[list[tuple[str, float]]]) -> Any:
    pending = list(rows)

    class Listener:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def push(self, chunk: np.ndarray) -> list[_Hit]:
            if not pending:
                return []
            return [_Hit(pending.pop(0))]

    return type("Alk", (), {"Listener": Listener})()


def _scores_row(k: float, rivals: dict[str, float]) -> list[tuple[str, float]]:
    return [("Koda", k)] + [(n, rivals[n]) for n in ("go", "bo", "po", "do", "to")]


def _clip_rows(k: float, rivals: dict[str, float], n: int = 46) -> list[list[tuple[str, float]]]:
    row = _scores_row(k, rivals)
    return [row] * n


def _words_stub() -> dict[str, object]:
    names = ["Koda", "go", "bo", "po", "do", "to"]
    return dict.fromkeys(names, object())


def test_conservative_labial_beats_bo_po_only():
    r = KodaRescue(None, {}, [])
    alk = {"beats_bo_po": True, "beats_all": False, "k_max": -2.0}
    assert r.conservative(True, alk)
    assert not r.conservative(False, alk)


def test_conservative_stock_threshold_and_beats_all():
    r = KodaRescue(None, {}, [])
    alk = {"beats_bo_po": False, "beats_all": True, "k_max": STOCK_TH}
    assert r.conservative(False, alk)
    assert not r.conservative(False, {**alk, "k_max": STOCK_TH - 0.01})
    assert not r.conservative(False, {**alk, "beats_all": False})


def test_conservative_rejects_malformed_alk():
    r = KodaRescue(None, {}, [])
    assert not r.conservative(False, None)
    assert not r.conservative(False, {"k_max": 0.0})


def test_score_clip_rejects_wrong_shape():
    rows = _clip_rows(0.0, dict.fromkeys(("go", "bo", "po", "do", "to"), -1.0))
    r = KodaRescue(
        object(), _words_stub(), ["Koda", "go", "bo", "po", "do", "to"], _alkove_mod(rows)
    )
    assert r.score_clip(np.zeros(100, np.float32)) is None
    assert r.score_clip(np.zeros((2, CLIP_LEN), np.float32)) is None


def test_score_clip_requires_forty_six_frames():
    rows = _clip_rows(-0.5, dict.fromkeys(("go", "bo", "po", "do", "to"), -2.0), n=10)
    r = KodaRescue(
        object(),
        _words_stub(),
        ["Koda", "go", "bo", "po", "do", "to"],
        _alkove_mod(rows),
    )
    assert r.score_clip(np.zeros(CLIP_LEN, np.float32)) is None


def test_score_clip_picks_argmax_and_rivals():
    rivals = {"go": -1.0, "bo": -2.0, "po": -2.0, "do": -1.5, "to": -1.5}
    rows = _clip_rows(-0.3, rivals)
    rows[5] = _scores_row(-3.0, rivals)
    rows[10] = _scores_row(0.5, rivals)
    r = KodaRescue(
        object(),
        _words_stub(),
        ["Koda", "go", "bo", "po", "do", "to"],
        _alkove_mod(list(rows)),
    )
    out = r.score_clip(np.zeros(CLIP_LEN, np.float32))
    assert out is not None
    assert out["best_frame"] == 10
    assert out["k"] == 0.5
    assert out["k_max"] == 0.5
    assert out["beats_bo_po"] and out["beats_all"]


def test_build_causal_clip_zeros_tail_after_read_hi():
    det = 20000
    lo = det - 16000
    end = det + 2000
    samples = np.arange(end, dtype=np.int16)
    buf = _i16_bytes(samples)

    class _Ring:
        def read(self, a: int, b: int) -> bytes:
            return buf[2 * a : 2 * b]

    clip = build_causal_clip(_Ring(), det, end, _pcm)
    assert clip is not None and clip.shape == (CLIP_LEN,)
    assert clip[0] == float(samples[lo]) / 32768.0
    assert clip[end - lo] == 0.0
    assert clip[-1] == 0.0


def test_build_causal_clip_rejects_bad_chunk_length():
    det = 5000

    class _Ring:
        def read(self, a: int, b: int) -> bytes:
            return b"\x00\x01"

    assert build_causal_clip(_Ring(), det, det + 100, _pcm) is None


def test_build_causal_clip_rejects_empty_span():
    assert build_causal_clip(type("_R", (), {"read": lambda s, a, b: b""})(), 1000, 1000, _pcm) is None


def test_load_koda_rescue_missing_vendor(tmp_path: Path):
    assert load_koda_rescue(tmp_path) is None
    (tmp_path / "vendor").mkdir()
    assert load_koda_rescue(tmp_path) is None


class _Scorer:
    score = -20.0
    onset = 0.0

    def initial_state(self):
        return {}

    def frontend(self, audio, state):
        return np.zeros((1, 1, 1), np.float32), state

    def score_features(self, features):
        return self.score


class _RescueOk:
    def score_clip(self, clip):
        return {
            "k": 0.1,
            "k_max": 0.1,
            "beats_bo_po": True,
            "beats_all": True,
            "best_frame": 0,
            "rivals_at_best": {},
        }

    def conservative(self, labial_veto_pass, alk):
        return True


class _RescueNo:
    def score_clip(self, clip):
        return {
            "k": -2.0,
            "k_max": -2.0,
            "beats_bo_po": False,
            "beats_all": False,
            "best_frame": 0,
            "rivals_at_best": {},
        }

    def conservative(self, labial_veto_pass, alk):
        return False


def _ring_through(det: int, extra: int) -> WakeCaptureRing:
    ring = WakeCaptureRing(det + extra + 16000)
    ring.append(_i16_bytes(np.ones(det + extra, np.int16)))
    return ring


def test_try_rescue_accepts_when_conservative_passes():
    det = 16000
    ring = _ring_through(det, 8000)
    check = KodaCheck(_Scorer(), -13.0, 400, rescue=_RescueOk())
    track = type("T", (), {"read_hi": ring.end_index, "labial_veto_pass": False})()
    assert check._try_rescue(ring, det, track)


def test_try_rescue_stays_reject_when_conservative_fails():
    det = 16000
    ring = _ring_through(det, 8000)
    check = KodaCheck(_Scorer(), -13.0, 400, rescue=_RescueNo())
    track = type("T", (), {"read_hi": ring.end_index, "labial_veto_pass": False})()
    assert not check._try_rescue(ring, det, track)


def test_try_rescue_without_loader_returns_false():
    check = KodaCheck(_Scorer(), -13.0, 400, rescue=None)
    assert not check._try_rescue(_ring_through(16000, 100), 16000, None)


def test_run_rejects_when_rescue_does_not_save():
    ring = _ring_through(16000, 8000)
    rejected: list[float] = []
    check = KodaCheck(
        _Scorer(),
        -13.0,
        400,
        poll_s=0.005,
        timeout_s=0.5,
        rescue=_RescueNo(),
    )
    check._run(ring, 16000, rejected.append)
    assert rejected == [-20.0]


def test_run_keeps_wake_when_rescue_accepts():
    ring = _ring_through(16000, 8000)
    rejected: list[float] = []
    check = KodaCheck(
        _Scorer(),
        -13.0,
        400,
        poll_s=0.005,
        timeout_s=0.5,
        rescue=_RescueOk(),
    )
    check._run(ring, 16000, rejected.append)
    assert rejected == []