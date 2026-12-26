from __future__ import annotations

import importlib.machinery
import importlib.util
import logging
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np

_LOGGER = logging.getLogger(__name__)

STOCK_TH = -1.2
RIVALS = ("go", "bo", "po", "do", "to")
RIVAL_IPA = {
    "go": "/goʊdə/",
    "bo": "/boʊdə/",
    "po": "/poʊdə/",
    "do": "/doʊdə/",
    "to": "/toʊdə/",
}
CLIP_LEN = 22400
CHUNK = 480


_ALKOVE_CACHE: dict[str, Any] = {}


def _load_alkove_once(vendor: Path) -> Any:
    key = str(vendor.resolve())
    if key in _ALKOVE_CACHE:
        return _ALKOVE_CACHE[key]
    existing = sys.modules.get("alkove")
    if (
        existing is not None
        and getattr(existing, "__file__", None)
        and Path(existing.__file__).resolve().is_relative_to(vendor.resolve())
    ):
        _ALKOVE_CACHE[key] = existing
        return existing
    spec = importlib.machinery.PathFinder.find_spec("alkove", [key])
    if spec is None or spec.loader is None or spec.submodule_search_locations is None:
        raise ImportError("alkove not found under vendor")
    module = importlib.util.module_from_spec(spec)
    sys.modules["alkove"] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        if sys.modules.get("alkove") is module:
            del sys.modules["alkove"]
        raise
    _ALKOVE_CACHE[key] = module
    return module


class KodaRescue:
    def __init__(
        self, models: Any, words: dict[str, Any], word_names: list[str], alkove: Any = None
    ) -> None:
        self._models = models
        self._words = words
        self._word_names = word_names
        self._alkove = alkove

    def score_clip(self, clip: np.ndarray) -> dict[str, Any] | None:
        if not isinstance(clip, np.ndarray) or clip.ndim != 1 or clip.size != CLIP_LEN:
            return None
        alkove = self._alkove if self._alkove is not None else importlib.import_module("alkove")
        lis = alkove.Listener(
            self._models,
            [self._words[n] for n in self._word_names],
            context="anywhere",
        )
        frames: list[list[float]] = []
        for s in range(0, len(clip), CHUNK):
            for h in lis.push(clip[s : s + CHUNK]):
                frames.append([sc[1] for sc in h.scores])
        if len(frames) != 46:
            return None
        koda = [f[0] for f in frames]
        j = int(np.argmax(koda))
        rivals = {k: frames[j][self._word_names.index(k)] for k in RIVALS}
        kj = koda[j]
        return {
            "best_frame": j,
            "k": kj,
            "k_max": max(koda),
            "rivals_at_best": rivals,
            "beats_bo_po": kj > rivals["bo"] and kj > rivals["po"],
            "beats_all": all(kj > rivals[k] for k in RIVALS),
        }

    def conservative(self, labial_veto_pass: bool, alk: dict[str, Any] | None) -> bool:
        if (
            not isinstance(alk, dict)
            or "beats_bo_po" not in alk
            or "k_max" not in alk
            or "beats_all" not in alk
        ):
            return False
        if labial_veto_pass and alk["beats_bo_po"]:
            return True
        return float(alk["k_max"]) >= STOCK_TH and bool(alk["beats_all"])


def load_koda_rescue(bundle_dir: Path) -> KodaRescue | None:
    try:
        vendor = bundle_dir / "vendor"
        if not vendor.is_dir():
            return None
        alkove = _load_alkove_once(vendor)
        cache = bundle_dir / "cache"
        models = alkove.Models.load(
            ["spot", "lex"], langs=["en"], cache=str(cache.resolve()), download=False
        )
        lex = alkove.Lex(models)
        word_names = ["Koda"] + list(RIVALS)
        words: dict[str, Any] = {"Koda": lex.compile("Koda", "en")}
        for nm in RIVALS:
            words[nm] = lex.compile(RIVAL_IPA[nm], "en")
        _LOGGER.info("Koda phonics rescue ready from %s", bundle_dir)
        return KodaRescue(models, words, word_names, alkove)
    except Exception:
        _LOGGER.warning("Koda phonics rescue unavailable from %s", bundle_dir, exc_info=True)
        return None


def build_causal_clip(
    ring: Any,
    det: int,
    read_hi: int,
    pcm: Callable[[bytes], np.ndarray],
) -> np.ndarray | None:
    lo = det - 16000
    clip = np.zeros(CLIP_LEN, np.float32)
    a = max(lo, 0)
    b = min(read_hi, det + 6400)
    if b <= a:
        return None
    chunk = ring.read(a, b)
    if len(chunk) != 2 * (b - a):
        return None
    y = np.asarray(pcm(chunk)).reshape(-1)
    n = b - a
    if y.size != n:
        return None
    clip[a - lo : a - lo + n] = y
    e = read_hi - lo
    if 0 <= e < CLIP_LEN:
        clip[e:] = 0.0
    return clip
