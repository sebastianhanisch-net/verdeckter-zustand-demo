"""Die gemeinsamen Kern-Dateien der Reihe sind unverändert (Prüfsumme über den Inhalt ohne Unterschied der Zeilenenden)."""
import hashlib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SHA256 = {
    "rw_pomdp.py": "bdd1473d51c15749f284d1149ed7736d1fb8a92dfae4839bfb84b3eeeea3239e",
    "rw_rng.py": "76eb2bca74ed0acf557f780937f4f2bf8b07178ec9a36f6b27da0f28e8cdd186",
}


@pytest.mark.parametrize("datei", list(SHA256))
def test_kern_ist_unveraendert(datei):
    daten = (ROOT / datei).read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(daten).hexdigest() == SHA256[datei]
