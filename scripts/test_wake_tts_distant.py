import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.wake_tts_distant import near_koda


def test_near_koda_catches_neighbours_and_passes_distant_speech():
    koda = "K OW D AH".split()
    code = "K OW D".split()
    soda = "S OW D AH".split()
    the_cold = "DH AH K OW L D".split()
    maybe_it = "M EY B IY IH T".split()
    fashion = "F AE SH AH N".split()
    assert near_koda(koda)
    assert near_koda(code)
    assert near_koda(soda)
    assert near_koda(the_cold)
    assert not near_koda(maybe_it)
    assert not near_koda(fashion)
