"""Jede Aussage aus README und App an neu gerechneten oder gespeicherten Werten, und Abgleich der Anzeigetexte mit der README."""
import itertools
import json
import re
from pathlib import Path

import numpy as np
import pytest

import rw_pomdp as M
import vdz_constants as C
import vdz_evaluation as ev
import vdz_precompute as pre
import vdz_reaktiv as R

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")
AUS = pre.lade_ausnahmen()
BREITE = json.loads((ROOT / "vdz_breite.json").read_text(encoding="utf-8"))


def werte(welt, q):
    return pre.werte(welt, q)


def g(w):
    return ev.anteil(w["vstoch"], w["vstern"], w["vblind"])


# ------------------------------------------------------------------ Kernaussage und Tabellen

def test_kernaussage_gang():
    w = werte("gang", 90)
    assert ev.zahl(w["vblind"]) == "17,7" and ev.zahl(w["vstoch"]) == "3,2" and ev.zahl(w["vdet"], 0) == "−20" and ev.zahl(w["vstern"]) == "34,1"
    assert w["vstoch"] < w["vblind"] < w["vstern"]
    for z in ("17,7", "3,2", "−20", "34,1"):
        assert z in README


def test_tiger_bis_q_neun_zehntel_nicht_besser_als_blind():
    for q in (0.6, 0.7, 0.8, 0.85, 0.9):
        P = M.tiger(q)
        fest = M.beste_fenster(P, 1).wert
        assert max(M.reaktiv_stochastisch(P)[0], fest) == pytest.approx(-20, abs=1e-4)
        assert M.wert_blind(P) == pytest.approx(-20, abs=2e-4)


@pytest.mark.parametrize("welt,q", [("tiger", 85), ("tiger", 95), ("tiger", 99), ("gang", 70), ("gang", 90), ("gang", 100)])
def test_readme_tabellenzeile(welt, q):
    w = werte(welt, q)
    zeile = f"| {ev.zahl(q / 100, 2 if welt == 'tiger' else 1)} | {ev.zahl(w['vstern'])} | {ev.zahl(w['vstoch'])} | {ev.zahl(g(w), 2)} |"
    assert zeile in README, zeile


def test_tiger_tabellenkopf_und_gang_tabellenkopf():
    for q in (85, 95, 99):
        w = werte("tiger", q)
        assert w["vblind"] == pytest.approx(-20, abs=2e-4) and w["vdet"] == pytest.approx(-20, abs=1e-6)
    for q in (70, 90, 100):
        w = werte("gang", q)
        assert ev.zahl(w["vblind"]) == "17,7" and ev.zahl(w["vdet"], 0) == "−20"


def test_gang_feste_policy_liefert_an_jeder_stelle_nie_ab():
    for q in C.Q_STUFEN:
        w = werte("gang", q)
        assert R.liefert_nie_ab(w["vdet"]), q
        P = M.gang(q=q / 100)
        assert all(P.aktionen[a] != "abliefern" for a in w["det_voll"])


# ------------------------------------------------------------------ Würfeln

def test_wuerfeln_gang():
    w_best, v_best = R.bestes_w("gang", 0.9)
    v0, v1 = R.kurve("gang", 0.9, [0.0, 1.0])
    assert f"{100 * w_best:.0f} %" == "29 %" and ev.zahl(v_best, 2) == "3,22" and ev.zahl(v0, 0) == "−20" and ev.zahl(v1) == "−195,7"
    assert v_best == pytest.approx(werte("gang", 90)["vstoch"], abs=1e-4)          # die Familie enthält die gefundene beste Policy


def test_wuerfeln_tiger():
    w_best, v_best = R.bestes_w("tiger", 0.95)
    assert w_best == pytest.approx(0.0585, abs=5e-4) and ev.zahl(v_best, 2) == "−16,94" and "w rund 0,06" in README
    assert ev.zahl(float(R.kurve("tiger", 0.95, [1.0])[0]), 0) == "−809"
    assert R.bestes_w("tiger", 0.85)[0] == 0.0 and R.bestes_w("tiger", 0.9)[0] == 0.0
    assert R.bestes_w("tiger", 0.91)[0] > 0.0
    assert float(R.kurve("tiger", 0.85, [1.0])[0]) == pytest.approx(-819.425, abs=1e-6)


@pytest.mark.parametrize("q", [70, 85, 95])
def test_suche_erreicht_die_familie_des_tigers(q):
    assert werte("tiger", q)["vstoch"] >= R.bestes_w("tiger", q / 100)[1] - 1e-4


# ------------------------------------------------------------------ Wann die letzte Meldung doch reicht

def test_zwei_entscheidungen_ist_reaktiv_optimal_ab_drei_im_allgemeinen_nicht():
    for welt, q in [("tiger", 0.85), ("gang", 0.9)]:
        P = R.modell(welt, q)
        assert M.beste_fenster(P, 1, h=2).wert == pytest.approx(M.loese(P, h=2).wert(), abs=1e-7)
    P = R.modell("gang", 0.9)
    assert max(M.reaktiv_stochastisch(P, h=3)[0], M.beste_fenster(P, 1, h=3).wert) < M.loese(P, h=3).wert() - 0.1


def test_zwei_entscheidungen_nur_die_beste_reaktive_policy_ist_optimal():
    """Nicht jede reaktive Policy erreicht bei zwei Entscheidungen das Optimum: die neun festen (mit frei gewählter erster Aktion) streuen weit."""
    for welt, q, stern, schlechteste in [("tiger", 0.85, -2.0, -84.5), ("gang", 0.9, 0.6, -14.6)]:
        P = R.modell(welt, q)
        werte_fest = []
        for belegung in itertools.product(range(P.A), repeat=P.O):
            ende = [P.R[:, a] for a in belegung]                                    # zweite Entscheidung: Aktion je Meldung
            werte_fest.append(max(float(P.b0 @ (P.R[:, erste] + sum((P.T[erste] * P.Z[erste][:, o]) @ ende[o] for o in range(P.O))))
                                  for erste in range(P.A)))
        assert max(werte_fest) == pytest.approx(M.loese(P, h=2).wert(), abs=1e-7)
        assert max(werte_fest) == pytest.approx(stern, abs=0.05) and min(werte_fest) == pytest.approx(schlechteste, abs=0.05)
    app = (ROOT / "app.py").read_text(encoding="utf-8")
    assert "erreicht die **beste** reaktive Policy" in app and "die **beste** reaktive Policy mit freier erster Aktion" in README
    assert "jede reaktive Policy" not in app + README


def test_app_einleitung_gang_unter_blind_tiger_nie_unter_blind():
    """„Im Gang weniger als gar nicht hinzusehen; beim Tiger bis q = 0,9 nichts gegenüber dem Nichthinsehen“ an jeder Reglerstelle."""
    for q in C.Q_STUFEN:
        gang, tiger = werte("gang", q), werte("tiger", q)
        assert gang["vstoch"] < gang["vblind"] - 1, q
        assert tiger["vstoch"] >= tiger["vblind"] - 2e-4, q
        if q <= 90:
            assert tiger["vstoch"] == pytest.approx(tiger["vblind"], abs=2e-4), q
    app = (ROOT / "app.py").read_text(encoding="utf-8")
    assert "beim Tiger bringt sie bis q = 0,9 nichts" in app


def test_uhr_vergleich_nennt_beide_klassen():
    z = AUS["schicht_gang"][0]
    assert ev.zahl(ev.anteil(z["vdet"], z["vstern"], z["vblind"]), 2) == "4,91"          # ohne Uhr fest wäre der Anteil ein anderer
    app = (ROOT / "app.py").read_text(encoding="utf-8")
    for text in (app, README):
        assert "beste gefundene gewürfelte Policy" in text and "beste feste Regel je Schritt" in text


def test_sichtbarer_neustart():
    z = {x["q"]: x for x in AUS["sichtbar"]}
    for q in (85, 90):
        assert z[q]["vstoch"] == pytest.approx(-20, abs=1e-4)
    for q in (905, 91, 92, 95, 99):
        assert z[q]["vstoch"] > -20 + 1e-3
    assert z[99]["vstoch"] == pytest.approx(z[99]["vstern"], abs=2e-4)
    assert ev.zahl(ev.anteil(z[95]["vstoch"], z[95]["vstern"], z[95]["vblind"]), 2) == "0,15"
    assert z[95]["vdet"] == pytest.approx(1310 / 39, abs=1e-6)


def test_sichtbarer_neustart_die_beste_policy_oeffnet_die_andere_tuer_und_hoert_nach_neu():
    for q in (0.905, 0.95, 0.99):
        P = M.tiger(q, sichtbar=True)
        regel = [P.aktionen[a] for a in M.beste_fenster(P, 1).voll]
        assert regel == ["rechts öffnen", "links öffnen", "hören"], (q, regel)


def test_uhr_tabelle():
    z = {(x["q"], x["h"]): x for x in AUS["uhr"]}
    for h in (4, 6, 8, 12):
        assert z[99, h]["vuhr"] == pytest.approx(z[99, h]["vstern"], abs=2e-4)
        assert z[85, h]["vuhr"] == pytest.approx(z[85, h]["vblind"], abs=2e-4)


def test_uhr_im_gang():
    z = AUS["schicht_gang"][0]
    assert z["q"] == 90 and z["h"] == 8
    assert ev.zahl(ev.anteil(z["vstoch"], z["vstern"], z["vblind"]), 2) == "2,85"
    assert ev.zahl(ev.anteil(z["vuhr"], z["vstern"], z["vblind"]), 2) == "0,48"
    assert z["vblind"] < z["vuhr"]


@pytest.mark.parametrize("code,h", [(95, 6), (99, 4)])
def test_uhr_zeile_neu_gerechnet(code, h):
    alt = next(x for x in AUS["uhr"] if (x["q"], x["h"]) == (code, h))
    neu = pre.uhr_zeile(code, h)
    for k in ("vstern", "vblind", "vuhr"):
        assert neu[k] == pytest.approx(alt[k], abs=2e-4)


def test_blindplan_drei_mal_rechts_dann_abliefern():
    plan = AUS["blindplan"]
    assert [p["aktion"] for p in plan[:8]] == ["rechts"] * 3 + ["abliefern"] + ["rechts"] * 3 + ["abliefern"]
    assert all(p["eindeutig"] for p in plan[:8]) and plan[3]["p_ziel"] == pytest.approx(0.925, abs=1e-6)


def test_start_und_abzinsung_aendern_das_bild_nicht():
    """Gang q = 0,9: an jedem gemessenen Start-Belief und jeder Abzinsung bleibt die reaktive Policy unter blind."""
    for block in ("start", "gamma"):
        for name, z in AUS[block].items():
            assert z["vstoch"] < z["vblind"] < z["vstern"], (block, name)


# ------------------------------------------------------------------ Breite

def test_breite_zaehlungen_stehen_in_der_readme():
    z = ev.breite_zaehlung(BREITE)
    namen = {"wand": "| Gang, Ziel an der Wand (81 Varianten, Schwelle 1)", "mitte": "| Gang, Ziel innen (81 Varianten, Schwelle 1)",
             "zufall": "| Zufällige kleine Aufgaben (120, Schwelle 0,1)"}
    for k, kopf in namen.items():
        x = z[k]
        assert f"{kopf} | {x['nutz']} | {x['fest_unter_blind']} | {x['stoch_unter_blind']} |" in README, x
    assert z["wand"]["alle"] == z["mitte"]["alle"] == 81 and z["zufall"]["alle"] == 120
    assert z["wand"]["fest_unter_blind"] == z["wand"]["nutz"]
    assert z["zufall"]["stoch_unter_blind"] < z["zufall"]["nutz"] / 4


def test_breite_gitter_stimmt_mit_dem_skript_ueberein():
    import sys
    sys.path.insert(0, str(ROOT / "tools"))
    import vdz_breite as B

    assert [(z["n"], z["ziel"], z["p"], z["fehl"], z["q"]) for z in BREITE["gang"]] == B.GANG_GITTER
    assert [(z["S"], z["A"], z["i"]) for z in BREITE["zufall"]] == B.ZUFALL_GITTER


@pytest.mark.slow
@pytest.mark.parametrize("nr", [0, 40, 77, 100, 140])
def test_breite_gang_zeile_neu_gerechnet(nr):
    import sys
    sys.path.insert(0, str(ROOT / "tools"))
    import vdz_breite as B

    alt = BREITE["gang"][nr]
    neu = B.gang_zeile(alt["n"], alt["ziel"], alt["p"], alt["fehl"], alt["q"])
    for k in ("vblind", "vfest"):
        assert neu[k] == pytest.approx(alt[k], abs=2e-4)
    assert neu["vstoch"] == pytest.approx(alt["vstoch"], abs=0.01)
    assert neu["vunten"] == pytest.approx(alt["vunten"], abs=0.05)


@pytest.mark.parametrize("nr", [0, 33, 66, 99])
def test_breite_zufallszeile_neu_gerechnet(nr):
    import sys
    sys.path.insert(0, str(ROOT / "tools"))
    import vdz_breite as B

    alt = BREITE["zufall"][nr]
    neu = B.zufall_zeile(alt["S"], alt["A"], alt["i"])
    for k in ("vblind", "vfest"):
        assert neu[k] == pytest.approx(alt[k], abs=2e-4)
    assert neu["vstoch"] == pytest.approx(alt["vstoch"], abs=0.01)


# ------------------------------------------------------------------ Welten und Verfahren

def test_beschreibung_der_welten():
    P = M.gang()
    assert P.S == 4 and P.aktionen[2] == "abliefern" and P.beobachtungen == ["Stirnwand", "Regalgang"]
    assert np.allclose(P.R[:, 0], -1) and np.allclose(P.R[:, 1], -1) and np.allclose(P.R[:, 2], [-30, -30, -30, 10])
    assert P.T[1, 0, 1] == pytest.approx(0.9) and P.T[0, 1, 0] == pytest.approx(0.9)
    assert np.allclose(P.T[2, 3], 0.25) and np.allclose(P.T[2, :3], np.eye(4)[:3])      # im Ziel: neue zufällige Zelle; sonst bleibt er stehen
    assert np.allclose(M.gang(q=1.0).Z[0, :, 0], [1, 0, 0, 1])          # äußere Zellen: Stirnwand
    T = M.tiger(0.85)
    assert np.allclose(T.R, [[-1, -100, 10], [-1, 10, -100]])
    assert np.allclose(T.Z[1], 0.5) and np.allclose(T.Z[2], 0.5) and np.allclose(T.T[1], 0.5)


def test_fehlerschranke_des_optimums():
    for q in C.Q_STUFEN:
        assert M.loese(M.tiger(q / 100)).schranke <= 1e-4
    assert all(z["schranke"] <= 1e-4 for z in pre.lade_gang()["zeilen"].values())


def test_neun_zuordnungen_bei_zwei_meldungen():
    assert M.gang().A ** M.gang().O == 9


def test_preset_hilfen():
    assert ev.art(*[werte("tiger", 85)[k] for k in ("vstoch", "vstern", "vblind")]) == "gleich_blind"
    assert ev.art(*[werte("tiger", 95)[k] for k in ("vstoch", "vstern", "vblind")]) == "zwischen"
    for q in (90, 100):
        assert ev.art(*[werte("gang", q)[k] for k in ("vstoch", "vstern", "vblind")]) == "unter_blind"
    assert g(werte("tiger", 95)) > 0.9                                       # „aber wenig“


# ------------------------------------------------------------------ App gegen README

def test_readme_und_app_nennen_dieselbe_schwelle_und_dieselben_hinweise():
    app = (ROOT / "app.py").read_text(encoding="utf-8")
    for satz in ("q > 0,9", "0,15", "Reicht die letzte Meldung", "Teilbeobachtbare Entscheidungen"):
        assert satz in app and satz in README, satz


def test_handzahlen_der_readme():
    assert 110 * 0.95 - 100 > -1
    for z in ("1310/39", "33,59", "q > 0,9"):
        assert z in README
    assert re.search(r"−1/\(1 − 0,95\) = −20", README)
