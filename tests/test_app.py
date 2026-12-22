"""Rauchtest mit AppTest: jede Welt an jeder Reglerstelle, jedes Preset, Permalink."""
import os

import pytest
from streamlit.testing.v1 import AppTest

import vdz_constants as C

APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))


def app(welt=None, q=None) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    if welt is not None:
        at.query_params["welt"] = welt
        at.query_params["q"] = str(q)
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


def test_start_ist_tiger_mit_standardguete():
    at = app()
    assert at.sidebar.radio(key="welt_radio").value == "tiger"
    assert at.sidebar.select_slider(key="q_slider").value == 85
    assert [t.label for t in at.tabs] == ["Reicht die letzte Meldung?", "Hilft Würfeln?"]
    assert len(at.warning) + len(at.info) + len(at.success) >= 2


@pytest.mark.parametrize("welt", C.WELTEN)
@pytest.mark.parametrize("q", C.Q_STUFEN)
def test_jede_welt_an_jeder_stelle_laeuft_ohne_fehler(welt, q):
    at = app(welt, q)
    assert at.sidebar.radio(key="welt_radio").value == welt
    assert at.sidebar.select_slider(key="q_slider").value == q
    texte = [m.value for m in list(at.warning) + list(at.info) + list(at.success)]
    assert len(texte) == 2 and not any("nan" in t for t in texte)


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_jedes_preset_laeuft(name):
    at = app()
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert not at.exception
    assert at.sidebar.radio(key="welt_radio").value == C.PRESETS[name]["welt"]
    assert at.sidebar.select_slider(key="q_slider").value == C.PRESETS[name]["q"]


def test_die_guete_wird_je_welt_gemerkt():
    at = app()
    at.sidebar.select_slider(key="q_slider").set_value(95).run()
    at.sidebar.radio(key="welt_radio").set_value("gang").run()
    assert at.sidebar.select_slider(key="q_slider").value == 90
    at.sidebar.select_slider(key="q_slider").set_value(70).run()
    at.sidebar.radio(key="welt_radio").set_value("tiger").run()
    assert at.sidebar.select_slider(key="q_slider").value == 95
    at.sidebar.radio(key="welt_radio").set_value("gang").run()
    assert at.sidebar.select_slider(key="q_slider").value == 70
    assert not at.exception


@pytest.mark.parametrize("welt,roh,erwartet", [("gang", "0.9", 50), ("gang", "87", 85), ("gang", "abc", 90), ("mond", "95", 95)])
def test_permalink_wird_begrenzt_und_eingerastet(welt, roh, erwartet):
    at = app(welt, roh)
    assert at.sidebar.select_slider(key="q_slider").value == erwartet


def test_adresszeile_spiegelt_die_einstellung():
    at = app()
    at.sidebar.radio(key="welt_radio").set_value("gang").run()
    at.sidebar.select_slider(key="q_slider").set_value(95).run()
    spiegel = {k: ([v] if isinstance(v, str) else list(v)) for k, v in at.query_params.items()}
    assert spiegel == {"welt": ["gang"], "q": ["95"]}


def test_die_seite_endet_mit_verweis_auf_die_naechste_demo_und_den_aufklappern():
    at = app()
    assert any("belief-demo" in m.value and "nächste Demo" in m.value for m in at.markdown)
    assert [e.label for e in at.expander if e.label.startswith(("Wann", "📐"))] == ["Wann die letzte Meldung doch reicht", "📐 Mathematische Formulierung"]
