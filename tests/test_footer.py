"""Footer: die App endet mit dem Portfolio-Absatz, und die README hat denselben Absatz als letzten."""
import os
import re
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
MARKER = "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net)"


def _footer():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=int(os.environ.get("APPTEST_TIMEOUT", "300")))
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    captions = [c.value for c in at.caption if MARKER in c.value]
    assert len(captions) == 1
    return captions[0]


def test_app_footer():
    text = _footer()
    assert "(https://sebastianhanisch.net/ueber-mich.html)" in text
    assert re.search(r"\]\(https://sebastianhanisch\.net/[a-z0-9-]+\.html\)\.$", text)
    assert "Kontakt aufnehmen" not in text


def test_readme_endet_mit_demselben_absatz():
    absaetze = [p.strip() for p in re.split(r"\n\s*\n", (ROOT / "README.md").read_text(encoding="utf-8")) if p.strip()]
    assert absaetze[-1] == _footer()
