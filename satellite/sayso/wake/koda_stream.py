from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .detection import Detection

_LOGGER = logging.getLogger(__name__)
SAMPLE_RATE = 16000
WINDOW_SAMPLES = SAMPLE_RATE * 2
HOP_SAMPLES = 1280


class StreamRunner:
    def __init__(self, path: Path, threads: int = 1) -> None:
        import onnxruntime as ort

        o = ort.SessionOptions()
        o.intra_op_num_threads = threads
        o.inter_op_num_threads = 1
        self._s = ort.InferenceSession(str(path), o, providers=["CPUExecutionProvider"])
        self._ins = [i for i in self._s.get_inputs() if i.name != "chunk"]
        self._outs = [o.name for o in self._s.get_outputs()]
        self.state = {
            i.name: np.zeros(
                [int(d) for d in i.shape], np.int64 if "int64" in i.type else np.float32
            )
            for i in self._ins
        }
        for _ in range(25):
            self.push(np.zeros(HOP_SAMPLES, np.float32))
        self._warm = dict(self.state)

    def zero(self) -> None:
        self.state = dict(self._warm)

    def push(self, chunk: np.ndarray) -> float:
        r = dict(
            zip(
                self._outs,
                self._s.run(
                    None,
                    {
                        "chunk": chunk.reshape(1, HOP_SAMPLES).astype(np.float32),
                        **self.state,
                    },
                ),
            )
        )
        self.state = {k: r[k + "_out"] for k in self.state}
        return float(r["score"][0])


class KodaStreamProvider:
    def __init__(
        self,
        model_path: Path,
        phrase: str,
        threshold: float,
        refractory_seconds: float = 2.0,
        miner: Any = None,
        anchor_model_path: Optional[Path] = None,
    ) -> None:
        self._phrase, self._threshold, self._refractory, self._miner = (
            phrase,
            float(threshold),
            float(refractory_seconds),
            miner,
        )
        self._enabled = self._suspended = False
        self._prev: Optional[np.ndarray] = None
        self._last_fire_sample: int | None = None
        self._last_fire_time: float | None = None
        self._model = None
        self._score_key: Optional[str] = None
        try:
            self._runner: Optional[StreamRunner] = StreamRunner(Path(model_path))
        except Exception:
            _LOGGER.exception(
                "Failed to load Koda stream model %s (fail closed)", model_path
            )
            self._runner = None
        if anchor_model_path is not None:
            from livekit.wakeword import WakeWordModel

            self._model = WakeWordModel(models=[str(anchor_model_path)])
            self._score_key = Path(anchor_model_path).stem

    @property
    def available(self) -> bool:
        return self._runner is not None

    def start(self) -> None:
        self._enabled, self._suspended, self._prev = True, False, None

    def stop(self) -> None:
        self._enabled = False

    def suspend(self) -> None:
        self._suspended = True

    def resume(self) -> None:
        self._suspended, self._prev = False, None

    def reset(self) -> None:
        self._last_fire_sample = self._last_fire_time = self._prev = None

    def shutdown(self) -> None:
        self.stop()
        self._runner = None

    def _score(self, w: np.ndarray) -> float:
        if self._prev is None or not np.array_equal(
            self._prev[HOP_SAMPLES:], w[:-HOP_SAMPLES]
        ):
            self._runner.zero()
            for j in range(0, WINDOW_SAMPLES - HOP_SAMPLES, HOP_SAMPLES):
                self._runner.push(w[j : j + HOP_SAMPLES])
        self._prev = w
        return self._runner.push(w[-HOP_SAMPLES:])

    def predict_window(self, window: np.ndarray, sample_index: int | None = None):
        if (
            self._runner is None
            or not self._enabled
            or self._suspended
            or window.size < WINDOW_SAMPLES
        ):
            return None
        w = window[-WINDOW_SAMPLES:]
        w = (
            w.astype(np.float32) / 32768.0
            if w.dtype == np.int16
            else w.astype(np.float32)
        )
        score = self._score(w)
        if self._miner is not None:
            self._miner.offer(score, window, sample_index=sample_index)
        if score < self._threshold:
            return None
        now = time.monotonic()
        if sample_index is not None:
            if (
                self._last_fire_sample is not None
                and sample_index - self._last_fire_sample
                < int(self._refractory * SAMPLE_RATE)
            ):
                return None
            self._last_fire_sample = sample_index
        else:
            if (
                self._last_fire_time is not None
                and now - self._last_fire_time < self._refractory
            ):
                return None
            self._last_fire_time = now
        _LOGGER.info(
            "Wake phrase detected phrase=%r confidence=%.5f", self._phrase, score
        )
        return Detection(
            phrase=self._phrase,
            confidence=score,
            timestamp=now,
            sample_index=sample_index,
        )
