from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .koda_rescue_load import build_causal_clip, load_koda_rescue

_LOGGER = logging.getLogger(__name__)

SAMPLE_RATE = 16000
WINDOW_SAMPLES = SAMPLE_RATE * 2
HOP_SAMPLES = 1280
_TOKENS = ([1, 476, 8887], [1, 315, 8887])
_INT_STATES = ("sample_len", "frame_count")


class KodaScorer:
    def __init__(self, model_dir: Path, threads: int = 3) -> None:
        import onnxruntime as ort

        d = Path(model_dir)
        cfg = json.loads((d / "streaming_config.json").read_text())
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.add_session_config_entry("session.intra_op.allow_spinning", "0")

        def load(name: str) -> Any:
            return ort.InferenceSession(
                str(d / f"{name}.ort"), so, providers=["CPUExecutionProvider"]
            )

        self._frontend = load("frontend")
        self._encoder = load("encoder")
        self._adapter = load("adapter")
        self._cross_kv = load("cross_kv")
        self._decoder = load("decoder_kv")
        tokens = d / "onset_tokens.json"
        onset = json.loads(tokens.read_text()) if tokens.is_file() else None
        self._labial, self._velar = (
            (np.array(onset["labial"]), np.array(onset["velar"]))
            if onset
            else (None, None)
        )
        self.onset = 0.0
        self._frontend_outputs = [o.name for o in self._frontend.get_outputs()]
        self._state_shapes = cfg["frontend_state_shapes"]
        self._empty = np.zeros(
            (cfg["depth"], 1, cfg["nheads"], 0, cfg["head_dim"]), np.float32
        )

    def initial_state(self) -> dict[str, np.ndarray]:
        return {
            k: np.zeros(v, np.int64 if k in _INT_STATES else np.float32)
            for k, v in self._state_shapes.items()
        }

    def frontend(
        self, audio: np.ndarray, state: dict[str, np.ndarray]
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        out = dict(
            zip(
                self._frontend_outputs,
                self._frontend.run(
                    None, {"audio_chunk": audio[None].astype(np.float32), **state}
                ),
            )
        )
        return out["features"], {k: out[k + "_out"] for k in state}

    def score_features(self, features: np.ndarray) -> float:
        enc = self._encoder.run(None, {"features": features})[0]
        mem = self._adapter.run(
            None, {"encoded": enc, "pos_offset": np.zeros(1, np.int64)}
        )[0]
        k_cross, v_cross = self._cross_kv.run(None, {"memory": mem})
        out: list[float] = []

        def one(ids: list[int]) -> None:
            logits = self._decoder.run(
                ["logits"],
                {
                    "token": np.array([ids], np.int64),
                    "k_self": self._empty,
                    "v_self": self._empty,
                    "out_k_cross": k_cross,
                    "out_v_cross": v_cross,
                },
            )[0][0]
            logits = logits - logits.max(-1, keepdims=True)
            logp = logits - np.log(np.exp(logits).sum(-1, keepdims=True))
            out.append(float(logp[0, ids[1]] + logp[1, ids[2]]))
            if ids is _TOKENS[0] and self._labial is not None:
                lse = lambda v: float(v.max() + np.log(np.exp(v - v.max()).sum()))
                self.onset = lse(logp[0, self._labial]) - lse(logp[0, self._velar])

        side = [threading.Thread(target=one, args=(ids,)) for ids in _TOKENS[1:]]
        for t in side:
            t.start()
        one(_TOKENS[0])
        for t in side:
            t.join()
        return max(out)

    def score(self, pre: np.ndarray, post: np.ndarray) -> float:
        gain = 0.5 / (float(np.abs(pre).max()) + 1e-6)
        state = self.initial_state()
        feats = []
        for part in (pre, post):
            f, state = self.frontend(part * gain, state)
            feats.append(f)
        return self.score_features(np.concatenate(feats, 1))


class WakePeak:
    def __init__(self, model: Any, key: str) -> None:
        from .streaming import EMBEDDING_STRIDE, EMBEDDING_WINDOW, MIN_EMBEDDINGS

        self._model = model
        self._session, self._input = model._classifiers[key]
        self._win, self._stride, self._n = (
            EMBEDDING_WINDOW,
            EMBEDDING_STRIDE,
            MIN_EMBEDDINGS,
        )
        frames = self._mel(np.zeros(WINDOW_SAMPLES, np.float32)).shape[0]
        self._per_window = (frames - self._win) // self._stride + 1

    def _mel(self, audio: np.ndarray) -> np.ndarray:
        mel = self._model._mel_frontend(audio)
        return mel[0] if mel.ndim == 3 else mel

    def embed(
        self, audio: np.ndarray, reuse: list[np.ndarray] | None = None
    ) -> list[np.ndarray]:
        mel = self._mel(audio)
        embs = list(reuse[:-1]) if reuse else []
        for s in range(
            len(embs) * self._stride, mel.shape[0] - self._win + 1, self._stride
        ):
            embs.append(self._model._speech_embedding(mel[s : s + self._win][None])[0])
        return embs

    def scores(
        self, audio: np.ndarray, hops: int, reuse: list[np.ndarray] | None = None
    ) -> list[float]:
        return self.classify(self.embed(audio, reuse), hops)

    def classify(self, embs: list[np.ndarray], hops: int) -> list[float]:
        out = []
        for j in range(hops):
            seq = embs[j + self._per_window - self._n : j + self._per_window]
            if len(seq) < self._n:
                break
            out.append(
                float(
                    self._session.run(
                        None, {self._input: np.stack(seq)[None].astype(np.float32)}
                    )[0][0, 0]
                )
            )
        return out


def _pcm(pcm_s16le: bytes) -> np.ndarray:
    return np.frombuffer(pcm_s16le, dtype="<i2").astype(np.float32) / 32768.0


class _ReadTrack:
    def __init__(self, ring: Any, base: int) -> None:
        self._ring = ring
        self.read_hi = base
        self.labial_veto_pass = False

    def __getattr__(self, name: str) -> Any:
        return getattr(self._ring, name)

    def read(self, lo: int, hi: int) -> bytes:
        self.read_hi = max(self.read_hi, hi)
        return self._ring.read(lo, hi)


class KodaCheck:
    def __init__(
        self,
        scorer: Any,
        threshold: float,
        post_ms: int,
        pre_ms: int = 1000,
        *,
        peak: WakePeak | None = None,
        hops: tuple[int, int] = (-3, 4),
        early: tuple[tuple[int, float], ...] = (),
        margin: float = 3.0,
        reject_margin: float | None = None,
        stop_at_drop: bool = False,
        labial: float | None = None,
        quiet_db: float = -60.0,
        poll_s: float = 0.005,
        timeout_s: float = 3.0,
        rescue: Any = None,
    ) -> None:
        self._scorer = scorer
        self._rescue = rescue
        self._stop_at_drop = stop_at_drop
        self._early = tuple(
            (int(ms) * SAMPLE_RATE // 1000, float(th)) for ms, th in early
        )
        self._margin = float(margin)
        self._reject_margin = (
            self._margin if reject_margin is None else float(reject_margin)
        )
        self._labial = labial
        self._quiet_db = float(quiet_db)
        self._peak = peak
        self._hops = hops
        self.threshold = float(threshold)
        self._pre_samples = int(pre_ms) * SAMPLE_RATE // 1000
        self._post_samples = int(post_ms) * SAMPLE_RATE // 1000
        self._poll_s = poll_s
        self._timeout_s = timeout_s

    def start(
        self, ring: Any, detection_index: int, on_reject: Callable[[float], None]
    ) -> threading.Thread:
        t = threading.Thread(
            target=self._run,
            args=(ring, int(detection_index), on_reject),
            name="sayso-koda-check",
            daemon=True,
        )
        t.start()
        return t

    def _run(self, ring: Any, det: int, on_reject: Callable[[float], None]) -> None:
        track = _ReadTrack(ring, int(det))
        try:
            score = self._score_live(ring, int(det), track)
        except Exception:
            _LOGGER.exception("Koda check failed; keeping the wake")
            return
        if score is None:
            return
        if score < self.threshold and not self._try_rescue(ring, int(det), track):
            on_reject(score)

    def _try_rescue(self, ring: Any, det: int, track: Any = None) -> bool:
        if self._rescue is None:
            return False
        read_hi = int(getattr(track, "read_hi", det))
        labial_veto_pass = bool(getattr(track, "labial_veto_pass", False))
        try:
            clip = build_causal_clip(ring, det, read_hi, _pcm)
            if not isinstance(clip, np.ndarray) or clip.ndim != 1 or clip.size != 22400:
                return False
            alk = self._rescue.score_clip(clip)
            if (
                alk is None
                or not isinstance(alk, dict)
                or not self._rescue.conservative(labial_veto_pass, alk)
            ):
                return False
            _LOGGER.info(
                "Koda check phonics rescue accept k=%.3f k_max=%.3f frame=%d",
                float(alk["k"]),
                float(alk["k_max"]),
                int(alk["best_frame"]),
            )
            return True
        except Exception:
            _LOGGER.warning("Koda phonics rescue failed; keeping original rejection", exc_info=True)
            return False

    def _wait_for(self, ring: Any, index: int, deadline: float) -> bool:
        while ring.end_index < index:
            if time.monotonic() > deadline:
                return False
            time.sleep(self._poll_s)
        return True

    def _anchor(self, ring: Any, det: int, deadline: float) -> int | None:
        if self._peak is None:
            return det
        lo, hi = self._hops
        start, end = det + lo * HOP_SAMPLES - WINDOW_SAMPLES, det + hi * HOP_SAMPLES

        def span(stop: int) -> np.ndarray:
            audio = _pcm(ring.read(start, stop))
            return np.concatenate(
                [np.zeros(stop - start - audio.size, np.float32), audio]
            )

        embs = self._peak.embed(span(min(det, ring.end_index)))
        if self._stop_at_drop:
            s = self._peak.classify(embs, 1 - lo)
            for j in range(1, hi + 1):
                if j >= 2 and s[-1] < s[-2] and int(np.argmax(s)) == len(s) - 2:
                    break
                if not self._wait_for(ring, det + j * HOP_SAMPLES, deadline):
                    _LOGGER.warning(
                        "Koda check timed out waiting for audio; keeping the wake"
                    )
                    return None
                embs = self._peak.embed(span(det + j * HOP_SAMPLES), reuse=embs)
                s = self._peak.classify(embs, j - lo + 1)
        else:
            if not self._wait_for(ring, end, deadline):
                _LOGGER.warning(
                    "Koda check timed out waiting for audio; keeping the wake"
                )
                return None
            s = self._peak.scores(span(end), hi - lo + 1, reuse=embs)
        j = int(np.argmax(s))
        _LOGGER.info(
            "Koda check anchored on wake hop %+d (score %.2f, detection hop %.2f)",
            lo + j,
            s[j],
            s[-lo] if len(s) > -lo else -1.0,
        )
        return det + (lo + j) * HOP_SAMPLES

    def _score_live(self, ring: Any, det: int, track: Any = None) -> float | None:
        if track is None:
            track = _ReadTrack(ring, det)
        t_start = time.monotonic()
        lag = max(0, track.end_index - det) / SAMPLE_RATE
        deadline = t_start + self._timeout_s
        bg = _pcm(track.read(det - 3 * SAMPLE_RATE, det - 19200))
        quiet = (
            bg.size > 0
            and 20
            * np.log10(float(np.sqrt(np.mean(bg.astype(np.float64) ** 2))) + 1e-9)
            < self._quiet_db
            and bool(np.any(bg))
        )
        anchor = self._anchor(track, det, deadline)
        if anchor is None:
            return None
        det = anchor
        pre = _pcm(track.read(det - self._pre_samples, det))
        if pre.size == 0:
            _LOGGER.warning(
                "Koda check has no audio before the detection; keeping the wake"
            )
            return None
        gain = 0.5 / (float(np.abs(pre).max()) + 1e-6)
        f, state = self._scorer.frontend(pre * gain, self._scorer.initial_state())
        feats = [f]
        fed = det
        stages = [(n, th, True) for n, th in self._early if n < self._post_samples] + [
            (self._post_samples, self.threshold, False)
        ]
        for n, th, early in stages:
            end = det + n
            while fed < end:
                avail = min(track.end_index, end)
                if avail > fed:
                    chunk = track.read(fed, avail)
                    if len(chunk) != 2 * (avail - fed):
                        _LOGGER.info(
                            "Koda check stopped: audio after the detection is gone"
                        )
                        return None
                    f, state = self._scorer.frontend(_pcm(chunk) * gain, state)
                    feats.append(f)
                    fed = avail
                elif time.monotonic() > deadline:
                    _LOGGER.warning(
                        "Koda check timed out waiting for audio; keeping the wake"
                    )
                    return None
                else:
                    time.sleep(self._poll_s)
            t0 = time.monotonic()
            score = self._scorer.score_features(np.concatenate(feats, 1))
            if (
                quiet
                and self._labial is not None
                and self._scorer.onset >= self._labial
            ):
                now = time.monotonic()
                track.labial_veto_pass = score >= th
                _LOGGER.info(
                    "Koda check REJECT: labial onset %.2f >= %.2f in a quiet room at %d ms after the peak (score=%.2f, %.0f ms after the detection)",
                    self._scorer.onset,
                    self._labial,
                    n * 1000 // SAMPLE_RATE,
                    score,
                    (now - t_start + lag) * 1000,
                )
                return min(score, th - 1e-3) - th + self.threshold
            if early and -self._reject_margin < score - th < self._margin:
                _LOGGER.info(
                    "Koda check undecided at %d ms (score=%.2f threshold=%.2f); waiting for more audio",
                    n * 1000 // SAMPLE_RATE,
                    score,
                    th,
                )
                continue
            now = time.monotonic()
            track.labial_veto_pass = False
            _LOGGER.info(
                "Koda check score=%.2f threshold=%.2f %s at %d ms after the peak (%.0f ms compute, %.0f ms after the detection)",
                score,
                th,
                "pass" if score >= th else "REJECT",
                n * 1000 // SAMPLE_RATE,
                (now - t0) * 1000,
                (now - t_start + lag) * 1000,
            )
            return score - th + self.threshold
        return None


def load_koda_check(
    model_dir: Path,
    threshold: float,
    post_ms: int,
    pre_ms: int,
    wake_model: Any = None,
    wake_key: str | None = None,
    early: tuple[tuple[int, float], ...] = (),
    margin: float = 3.0,
    stop_at_drop: bool = False,
    peak_hops: int = 4,
    reject_margin: float | None = None,
    labial: float | None = None,
    quiet_db: float = -60.0,
) -> KodaCheck | None:
    rescue = None
    bundle = Path(__file__).resolve().parent / "koda_rescue_v061"
    try:
        peak = WakePeak(wake_model, wake_key) if wake_model is not None else None
        scorer = KodaScorer(model_dir)
        noise = (
            np.random.default_rng(0).standard_normal(SAMPLE_RATE * 3) * 0.01
        ).astype(np.float32)
        scorer.score(noise[: int(pre_ms) * 16], noise[: int(post_ms) * 16])
        if peak is not None:
            peak.scores(noise[: WINDOW_SAMPLES + 7 * HOP_SAMPLES], 8)
        rescue = load_koda_rescue(bundle)
        check = KodaCheck(
            scorer,
            threshold,
            post_ms,
            pre_ms,
            peak=peak,
            hops=(-3, int(peak_hops)),
            early=early,
            margin=margin,
            reject_margin=reject_margin,
            stop_at_drop=stop_at_drop,
            labial=labial,
            quiet_db=quiet_db,
            rescue=rescue,
        )
    except Exception:
        _LOGGER.exception(
            "Could not load the Koda check from %s; running without it", model_dir
        )
        return None
    _LOGGER.info(
        "Loaded Koda check %s (threshold=%.2f, pre=%d ms, post=%d ms, anchor=%s, early=%s margin=%.1f reject_margin=%s labial=%s quiet<%.0f dBFS)",
        model_dir,
        threshold,
        pre_ms,
        post_ms,
        (
            f"wake peak -3..+{peak_hops} hops"
            + (", stop at drop" if stop_at_drop else "")
        )
        if peak is not None
        else "detection",
        list(early),
        margin,
        reject_margin,
        labial,
        quiet_db,
    )
    if rescue is not None:
        _LOGGER.info("Koda phonics conservative rescue enabled (%s)", bundle)
    return check
