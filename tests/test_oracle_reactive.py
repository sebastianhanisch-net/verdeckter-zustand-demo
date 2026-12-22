"""Orakel: die eigene Kette (vdz_reaktiv) gegen die Regler-Bewertung des Kerns, gegen eine Aufzählung in reinem Python, gegen scipy mit Mehrfachstart
und gegen eine Simulation."""
import itertools

import numpy as np
import pytest

import rw_pomdp as M
import rw_rng as rng
import vdz_constants as C
import vdz_reaktiv as R

WELTEN_Q = [("tiger", 0.85), ("tiger", 0.97), ("gang", 0.7), ("gang", 0.9), ("gang", 1.0)]


def zufalls_pi(nr, P):
    u = rng.uniform(4711, 7, nr, np.arange(P.O * P.A)).reshape(P.O, P.A) + 0.05
    return u / u.sum(1, keepdims=True)


def kern_wert(P, pi, a0):
    """Dieselbe Policy als Regler des Kerns: Startknoten mit der ersten Aktion, dann ein Knoten je Meldung."""
    pis = np.vstack([np.eye(P.A)[a0], pi])
    weiter = np.zeros((1 + P.O, P.A, P.O), int)
    for o in range(P.O):
        weiter[:, :, o] = 1 + o
    return M.wert_regler(P, M.Regler(pis, weiter, 0))


@pytest.mark.parametrize("welt,q", WELTEN_Q)
def test_eigene_kette_gleicht_der_regler_bewertung_des_kerns(welt, q):
    P = R.modell(welt, q)
    for nr in range(40):
        pi = zufalls_pi(nr, P)
        v, a0 = R.kette_wert(P, pi)
        assert v == pytest.approx(kern_wert(P, pi, a0), abs=1e-7)
        for a in range(P.A):
            assert kern_wert(P, pi, a) <= v + 1e-7          # die erste Aktion ist die beste


@pytest.mark.parametrize("welt,q", WELTEN_Q)
def test_beste_feste_policy_gleich_vollaufzaehlung_mit_der_kette(welt, q):
    P = R.modell(welt, q)
    beste = max(R.kette_wert(P, np.eye(P.A)[list(akt)])[0] for akt in itertools.product(range(P.A), repeat=P.O))
    assert beste == pytest.approx(M.beste_fenster(P, 1).wert, abs=1e-7)


@pytest.mark.parametrize("welt,q", [("tiger", 0.95), ("gang", 0.9)])
def test_suche_des_kerns_wird_von_scipy_nicht_uebertroffen(welt, q):
    minimize = pytest.importorskip("scipy.optimize").minimize
    P = R.modell(welt, q)

    def negativ(x):
        e = np.exp(np.clip(x.reshape(P.O, P.A), -30, 30))
        return -R.kette_wert(P, e / e.sum(1, keepdims=True))[0]

    kern = M.reaktiv_stochastisch(P)[0]
    werte = []
    for i in range(6):
        x0 = (rng.uniform(777101, 60, i, np.arange(P.O * P.A)) - 0.5) * 8
        werte.append(-minimize(negativ, x0, method="BFGS", jac="3-point", options={"maxiter": 200}).fun)
    assert max(werte) <= kern + 0.01
    assert max(werte) >= kern - 0.5                          # die Referenz findet die Gegend auch


@pytest.mark.parametrize("welt,q", [("tiger", 0.95), ("gang", 0.9)])
def test_kette_stimmt_mit_der_simulation_ueberein(welt, q):
    """Laufnummern unter 2^16 (sonst überlappten die Zufallsströme)."""
    P = R.modell(welt, q)
    pi = M.reaktiv_stochastisch(P)[1]
    v, a0 = R.kette_wert(P, pi)
    n, schritte = 4000, 220
    nr = np.arange(n)
    s = rng.auswahl(3, 1, nr, 0, P.b0)
    a = np.full(n, a0)
    ertrag, gewicht = np.zeros(n), 1.0
    for t in range(schritte):
        ertrag += gewicht * P.R[s, a]
        gewicht *= R.GAMMA
        u = rng.uniform(3, 2, nr, t)
        s = (u[:, None] > np.cumsum(P.T[a, s], axis=1)).sum(1).clip(0, P.S - 1)
        u2 = rng.uniform(3, 3, nr, t)
        o = (u2[:, None] > np.cumsum(P.Z[a, s], axis=1)).sum(1).clip(0, P.O - 1)
        u3 = rng.uniform(3, 4, nr, t)
        a = (u3[:, None] > np.cumsum(pi[o], axis=1)).sum(1).clip(0, P.A - 1)
    fehler = ertrag.std(ddof=1) / np.sqrt(n)
    assert abs(ertrag.mean() - v) < 5 * fehler + 0.01


def test_optimum_des_kerns_gegen_belief_baum_im_kurzen_horizont():
    """V* der Schicht bis h = 4 gegen die Rekursion über alle Aktionen und Meldungen, ohne α-Vektoren."""

    def baum(P, b, rest):
        if rest == 0:
            return 0.0
        best = -np.inf
        for a in range(P.A):
            v = float(b @ P.R[:, a])
            for o in range(P.O):
                u = b @ P.M[a, o]
                p = u.sum()
                if p > 0:
                    v += p * baum(P, u / p, rest - 1)
            best = max(best, v)
        return best

    for welt, q in [("tiger", 0.85), ("gang", 0.9)]:
        P = R.modell(welt, q)
        for h in (1, 2, 3, 4):
            assert M.loese(P, h=h).wert() == pytest.approx(baum(P, P.b0, h), abs=1e-7)


def test_welten_der_konstanten_sind_die_welten_des_kerns():
    assert set(C.WELTEN) == {"tiger", "gang"}
    assert R.modell("tiger", 0.85).A == 3 and R.modell("gang", 0.9).S == 4
    with pytest.raises(ValueError):
        R.modell("mond", 0.9)
