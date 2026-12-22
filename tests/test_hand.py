"""Handrechnungen (Brüche) gegen Kette und Kern."""
from fractions import Fraction as F

import numpy as np
import pytest

import rw_pomdp as M
import vdz_reaktiv as R

GAMMA = F(95, 100)


def nur_hoeren(P):
    pi = np.zeros((P.O, P.A))
    pi[:, 0] = 1
    return pi


def oeffnen_nach_meldung(P):
    """hört links -> rechts öffnen, hört rechts -> links öffnen, neu -> hören."""
    pi = np.zeros((P.O, P.A))
    pi[0, 2] = 1
    pi[1, 1] = 1
    if P.O == 3:
        pi[2, 0] = 1
    return pi


def durchgang(q):
    """Hören, dann die Gegentür öffnen: -1 + 0,95 (10 q - 100 (1 - q))."""
    return -1 + GAMMA * (10 * q - 100 * (1 - q))


def test_nur_hoeren_ist_minus_20():
    P = M.tiger()
    v, a0 = R.kette_wert(P, nur_hoeren(P))
    assert v == pytest.approx(float(F(-1, 1) / (1 - GAMMA)), abs=1e-9) and a0 == 0
    assert v == pytest.approx(-20, abs=1e-9)


@pytest.mark.parametrize("q,bruch", [(F(85, 100), F(-2870, 39)), (F(95, 100), F(1310, 39))])
def test_oeffnen_nach_jeder_meldung_bei_sichtbarem_neustart(q, bruch):
    hand = durchgang(q) / (1 - GAMMA ** 2)
    assert hand == bruch
    P = M.tiger(float(q), sichtbar=True)
    v, a0 = R.kette_wert(P, oeffnen_nach_meldung(P))
    assert a0 == 0 and v == pytest.approx(float(bruch), abs=1e-8)


def test_schwelle_oeffnen_gegen_hoeren_ist_q_gleich_neun_zehntel():
    assert 110 * F(9, 10) - 100 == -1
    P_unter, P_ueber = M.tiger(0.899, sichtbar=True), M.tiger(0.901, sichtbar=True)
    assert R.kette_wert(P_unter, oeffnen_nach_meldung(P_unter))[0] < -20 < R.kette_wert(P_ueber, oeffnen_nach_meldung(P_ueber))[0]


def test_oeffnen_bei_unsichtbarem_neustart():
    q = F(85, 100)
    hand = durchgang(q) + GAMMA ** 2 * F(-45) / (1 - GAMMA)     # nach dem Neustart: eine zufällige Meldung, -45 im Mittel je Schritt
    assert hand == F(-32777, 40)
    assert float(R.kurve("tiger", 0.85, [1.0])[0]) == pytest.approx(float(hand), abs=1e-8)


def test_gang_w_null_ist_nur_fahrtkosten_und_w_eins_sehr_schlecht():
    v0, v29, v1 = R.kurve("gang", 0.9, [0.0, 0.29, 1.0])
    assert v0 == pytest.approx(-20, abs=1e-9)
    assert v29 == pytest.approx(3.2155, abs=1e-3)
    assert v1 == pytest.approx(-195.70, abs=1e-2)


def test_blinder_plan_drei_mal_rechts_dann_abliefern():
    """Wert des Plans durch Fortschreiben der Ortsverteilung (ohne Kern): Zyklus aus rechts, rechts, rechts, abliefern."""
    P = M.gang(q=0.9)
    b = np.full(4, 0.25)
    wert, gewicht = 0.0, 1.0
    for t in range(1600):
        a = 2 if t % 4 == 3 else 1
        wert += gewicht * float(b @ P.R[:, a])
        gewicht *= 0.95
        b = b @ P.T[a]
    assert wert == pytest.approx(M.wert_blind(P), abs=2e-4)
    assert wert == pytest.approx(17.73, abs=0.005)


def test_handbeispiel_zwei_entscheidungen_reaktiv_ist_optimal():
    """Bei zwei Entscheidungen sieht die zweite genau eine Meldung: Schicht h = 2."""
    for P in [M.tiger(q) for q in (0.6, 0.85, 0.99)] + [M.gang(q=q) for q in (0.55, 0.8, 1.0)]:
        assert M.beste_fenster(P, 1, h=2).wert == pytest.approx(M.loese(P, h=2).wert(), abs=1e-7)
