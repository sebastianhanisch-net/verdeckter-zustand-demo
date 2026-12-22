"""Layout: fester Kopf, Schnellstart oben in der Seitenleiste, aktives Preset hervorgehoben."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import vdz_constants as C

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def _app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=300)
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


def _typen(at) -> dict:
    return {b.label: b.proto.type for b in at.sidebar.button if b.label in C.PRESETS}


def test_presets_stehen_in_der_seitenleiste_oben():
    at = _app()
    assert [b.label for b in at.sidebar.button] == list(C.PRESETS)
    assert not [b for b in at.main.button if b.label in C.PRESETS]


def test_titel_im_festen_kopf():
    at = _app()
    assert "st-key-kopf" in " ".join(h.proto.body for h in at.get("html"))
    assert at.title[0].value.endswith("Reicht die letzte Meldung?")


def test_beim_start_ist_das_erste_preset_markiert():
    assert [n for n, t in _typen(_app()).items() if t == "primary"] == [next(iter(C.PRESETS))]


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_angeklicktes_preset_bleibt_markiert(name):
    at = _app()
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert [n for n, t in _typen(at).items() if t == "primary"] == [name]
    at.run()
    assert [n for n, t in _typen(at).items() if t == "primary"] == [name]


def test_aenderung_der_guete_und_der_welt_hebt_die_markierung_auf():
    at = _app()
    at.sidebar.select_slider(key="q_slider").set_value(70).run()
    assert "primary" not in _typen(at).values()
    at = _app()
    at.sidebar.radio(key="welt_radio").set_value("gang").run()
    assert [n for n, t in _typen(at).items() if t == "primary"] == ["Gang, Standard (0,9)"]
    at.sidebar.select_slider(key="q_slider").set_value(70).run()
    assert "primary" not in _typen(at).values()


def test_jeder_regler_der_seitenleiste_gehoert_zu_den_presets():
    at = _app()
    assert [r.key for r in at.sidebar.radio] == ["welt_radio"]
    assert [s.key for s in at.sidebar.select_slider] == ["q_slider"]
    assert not at.sidebar.slider and not at.sidebar.selectbox and not at.sidebar.number_input
    assert all(set(p) == {"welt", "q"} and p["q"] in C.Q_STUFEN for p in C.PRESETS.values())
    assert set(C.PRESET_HELP) == set(C.PRESETS)
