"""Verdikte als reine Funktionen: Einordnung, Art und jede Zahl im Text an handgesetzten Werten."""
import math

import pytest

import vdz_evaluation as ev


def werte(vstern, vblind, vdet, vstoch, pi=None):
    return {"vstern": vstern, "vblind": vblind, "vdet": vdet, "vstoch": vstoch, "pi": pi or [[1, 0, 0], [1, 0, 0]]}


def test_zahl_deutsch_mit_minus_und_ohne_minus_null():
    assert ev.zahl(-20.0) == "−20,0"
    assert ev.zahl(3.2155, 2) == "3,22"
    assert ev.zahl(-0.0001) == "0,0"


def test_anteil_ist_nur_bei_wert_ueber_eins_definiert():
    assert ev.anteil(-20, 34, 18) == pytest.approx(54 / 16)
    assert math.isnan(ev.anteil(1, 2, 1.0))
    assert math.isnan(ev.anteil(1, 2.0, 1.5))


@pytest.mark.parametrize("v,vs,vb,art", [
    (0, 17.9, 17.5, "kein_wert"),
    (34.06, 34.06, 17.73, "optimal"),
    (-20, 19.4, -20, "gleich_blind"),
    (3.2, 34.1, 17.7, "unter_blind"),
    (33.6, 43.2, -20, "zwischen"),
])
def test_einordnung(v, vs, vb, art):
    assert ev.art(v, vs, vb) == art
    assert ev.ARTEN[art] in {"success", "info", "warning"}


def test_verdikt_unter_blind_nennt_alle_zahlen():
    art, text = ev.verdict_reaktiv("gang", 90, werte(34.064, 17.731, -20.0, 3.2155))
    assert art == "warning" and "Schlechter als blind" in text
    for z in ("3,2", "17,7", "34,1", "1,89", "3,31", "0,90"):
        assert z in text, z


def test_verdikt_gleich_blind():
    art, text = ev.verdict_reaktiv("tiger", 85, werte(19.371, -20.0, -20.0, -20.0))
    assert art == "warning" and "−20,0" in text and "19,4" in text and "1,00" in text


def test_verdikt_kein_wert_und_nichtssagende_meldung():
    art, text = ev.verdict_reaktiv("gang", 55, werte(18.553, 17.731, -20.0, -11.4))
    assert art == "info" and "0,82" in text and "Anteil davon wäre nicht sinnvoll" in text
    art, text = ev.verdict_reaktiv("gang", 50, werte(17.731, 17.731, -20.0, -12.9))
    assert art == "info" and "nichts über den Ort" in text
    art, text = ev.verdict_reaktiv("tiger", 50, werte(-20.0, -20.0, -20.0, -20.0))
    assert art == "info" and "nichts über die Seite" in text


def test_verdikt_zwischen_und_optimal():
    art, text = ev.verdict_reaktiv("tiger", 95, werte(43.151, -20.0, -20.0, -16.944))
    assert art == "info" and "besser als nicht hinzusehen" in text and "0,95" in text and "ohne Würfeln 1,00" in text
    art, text = ev.verdict_reaktiv("tiger", 99, werte(76.4, -20.0, 76.4, 76.4))
    assert art == "success" and "reicht" in text


def test_verdikt_wuerfeln():
    art, text = ev.verdict_wuerfeln("tiger", 85, 0.0, -20.0, -20.0, -819.4, -20.0, 19.4)
    assert art == "warning" and "hilft nicht" in text and "−819,4" in text
    art, text = ev.verdict_wuerfeln("gang", 90, 0.29, 3.22, -20.0, -195.7, 17.73, 34.06)
    assert art == "warning" and "0,290" in text and "3,22" in text and "unter „blind“" in text and "−195,7" in text
    art, text = ev.verdict_wuerfeln("tiger", 95, 0.059, -16.94, -20.0, -809.0, -20.0, 43.151)
    assert art == "info" and "−16,94" in text and "43,2" in text
    art, text = ev.verdict_wuerfeln("gang", 55, 0.18, -11.4, -20.0, -195.7, 17.73, 18.55)
    assert art == "info" and "kaum etwas wert" in text
    art, text = ev.verdict_wuerfeln("gang", 50, 0.166, -12.9, -20.0, -195.7, 17.73, 17.73)
    assert art == "info" and "nichts über den Ort" in text and "kaum etwas wert" not in text and "0,00 Punkte" not in text
    art, text = ev.verdict_wuerfeln("tiger", 50, 0.0, -20.0, -20.0, -900.0, -20.0, -20.0)
    assert art == "info" and "hilft nicht" in text


def test_regel_satz():
    w = werte(34.06, 17.73, -20.0, 3.22, pi=[[0, 0.71, 0.29], [0, 1, 0]])
    t = ev.regel_satz("gang", w)
    assert "bei „Stirnwand“ in 29 % der Fälle abliefern, sonst rechts" in t and "bei „Regalgang“ immer rechts" in t and "liefert nie ab" in t
    t = ev.regel_satz("tiger", werte(19.4, -20.0, -20.0, -20.0))
    assert "hört nur zu" in t and "nur die Hörkosten" in t
    t = ev.regel_satz("tiger", werte(43.15, -20.0, -20.0, -16.9, pi=[[0.94, 0, 0.06], [0.94, 0.06, 0]]))
    assert "nach „hört links“ in 6 % der Fälle rechts öffnen, sonst hören" in t


def test_zaehlung_der_breite():
    zeilen = [{"vunten": 10, "vblind": 0, "vfest": -1, "vstoch": 5}, {"vunten": 0.5, "vblind": 0, "vfest": -1, "vstoch": -1},
              {"vunten": 3, "vblind": 0, "vfest": -2, "vstoch": -1}]
    assert ev.zaehle_breite(zeilen, 1.0) == {"alle": 3, "nutz": 2, "fest_unter_blind": 2, "stoch_unter_blind": 1}
    assert ev.ziel_an_der_wand({"n": 4, "ziel": 3}) and not ev.ziel_an_der_wand({"n": 5, "ziel": 2})
