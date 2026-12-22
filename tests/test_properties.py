"""Eigenschaften, die für jede Sensorgüte gelten müssen, und Abgleich der vorgerechneten Gang-Datei mit neu gerechneten Werten."""
import numpy as np
import pytest

import rw_pomdp as M
import vdz_constants as C
import vdz_precompute as pre

ALLE = [(welt, q) for welt in C.WELTEN for q in C.Q_STUFEN]


@pytest.fixture(scope="module")
def werte():
    return {(welt, q): pre.werte(welt, q) for welt, q in ALLE}


def test_reihenfolge_blind_optimum_zustand_bekannt(werte):
    for k, w in werte.items():
        assert w["vblind"] <= w["vstern"] + 2e-4, k
        assert w["vstern"] <= w["vmdp"] + 2e-4, k
        assert w["vdet"] <= w["vstoch"] + 1e-6 <= w["vstern"] + 2e-4, k


def test_blind_haengt_nicht_an_der_guete(werte):
    for welt in C.WELTEN:
        vb = [werte[welt, q]["vblind"] for q in C.Q_STUFEN]
        assert max(vb) - min(vb) < 2e-4


def test_tiger_nur_hoeren_und_blind_sind_minus_c_durch_eins_minus_gamma(werte):
    for q in C.Q_STUFEN:
        w = werte["tiger", q]
        assert w["vdet"] == pytest.approx(-20, abs=1e-6), q
        assert w["vblind"] == pytest.approx(-20, abs=2e-4), q


def test_optimum_waechst_mit_der_guete(werte):
    for welt in C.WELTEN:
        v = [werte[welt, q]["vstern"] for q in C.Q_STUFEN]
        assert all(b >= a - 2e-4 for a, b in zip(v, v[1:]))


def test_uhr_nicht_schlechter_als_ohne_uhr():
    for code, h in [(95, 4), (95, 8), (85, 6)]:
        P = M.tiger(code / 100)
        assert M.beste_uhr(P, h) >= M.beste_fenster(P, 1, h=h).wert - 1e-7


def test_sichtbar_bei_sehr_gutem_gehoer_ist_reaktiv_optimal():
    z = pre.sichtbar_zeile(99)
    assert z["vdet"] == pytest.approx(z["vstern"], abs=2e-4)


@pytest.mark.parametrize("q", [50, 70, 90, 95, 100])
def test_gang_datei_stimmt_mit_neu_gerechneten_werten(q):
    """Stützstellen der Datei neu rechnen (mit Toleranz; die gefundene Regel ist flach, deshalb nur grob verglichen)."""
    alt = pre.lade_gang()["zeilen"][str(q)]
    neu = pre.berechne("gang", q)
    for feld in ("vstern", "vblind", "vmdp", "vdet"):
        assert neu[feld] == pytest.approx(alt[feld], abs=2e-4), (q, feld)
    assert neu["vstoch"] == pytest.approx(alt["vstoch"], abs=0.01)
    assert np.allclose(neu["pi"], alt["pi"], atol=0.02)


def test_bei_zufallsmeldung_haengt_die_angegebene_regel_nicht_von_der_meldung_ab():
    """q = 50 %: Die Meldung trägt nichts, die angegebene Regel ist für beide Meldungen gleich und hat den gespeicherten Wert."""
    zeile = pre.lade_gang()["zeilen"]["50"]
    neu = pre.berechne("gang", 50)
    for pi in (zeile["pi"], neu["pi"]):
        assert np.allclose(pi[0], pi[1])
    assert neu["vstoch"] == pytest.approx(zeile["vstoch"], abs=0.01)


def test_gang_datei_enthaelt_alle_reglerstellen():
    zeilen = pre.lade_gang()["zeilen"]
    assert set(map(str, C.Q_STUFEN)) <= set(zeilen)
    assert set(zeilen) == set(map(str, C.GANG_Q_TABELLE))
