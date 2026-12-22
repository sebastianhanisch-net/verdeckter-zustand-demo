"""Sichtbare Texte: Reihensatz mit allen Geschwistern, Live- und GitHub-Link, keine absoluten Pfade."""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
GESCHWISTER = ("belief-demo", "belief-wertfunktion-demo", "punktbasiert-demo", "gedaechtnis-fenster-demo", "pomdp-lernen-demo", "pomdp-verfahrenswahl-demo")
VERBOTEN = [r"\bStück \d", r"C:\\", r"C:/", r"/c/Users"]
# Die gemeinsamen Kern-Dateien (rw_*) bleiben unverändert
DATEIEN = [p for p in ROOT.rglob("*") if p.suffix in {".py", ".md", ".json", ".txt", ".yml", ".toml"} and "__pycache__" not in p.parts
           and ".pytest_cache" not in p.parts and p.name != "test_texte.py" and not p.name.startswith("rw_")]


def lies(name):
    return (ROOT / name).read_text(encoding="utf-8")


def test_es_gibt_dateien_zum_pruefen():
    assert len(DATEIEN) > 10


@pytest.mark.parametrize("muster", VERBOTEN)
def test_keine_absoluten_pfade(muster):
    treffer = [p.name for p in DATEIEN if re.search(muster, p.read_text(encoding="utf-8"))]
    assert not treffer, f"{muster}: {treffer}"


def test_readme_kopf_und_reihensatz():
    text = lies("README.md")
    assert "Teil der Reihe „Teilbeobachtbare Entscheidungen“" in text
    for repo in GESCHWISTER:
        assert f"https://github.com/sebastianhanisch-net/{repo}" in text, repo
    assert "https://github.com/sebastianhanisch-net/verdeckter-zustand-demo" in text
    assert "https://sebastianhanisch-verdeckter-zustand-demo.streamlit.app/" in text


def test_app_verlinkt_alle_geschwister_und_grenzt_ab():
    text = lies("app.py")
    assert "Teil der Reihe „Teilbeobachtbare Entscheidungen“" in text
    for repo in GESCHWISTER:
        assert f"/{repo}" in text, repo
    assert "verdeckte-information-demo" in text and "gegen die Natur" in text
    assert "verdeckte-information-demo" in lies("README.md")


def test_kein_server_port_in_der_streamlit_konfiguration():
    assert "port" not in lies(".streamlit/config.toml")


def test_echte_umlaute_in_app_und_readme():
    for name in ("app.py", "README.md", "vdz_evaluation.py", "vdz_constants.py", "vdz_charts.py", "vdz_presets.py"):
        text = re.sub(r"https?://\S+|[\w./-]+-demo|gedaechtnis\S*", "", lies(name))
        assert not re.search(r"\b(fuer|ueber|Ueber|koennen|waere|Guete|Zustaende|Oeffnen|oeffnen|hoeren|Gehoer|wuerfeln|gewuerfelt|zufaellig|Schaetzung|Eintraege|naechste)\b", text), name
