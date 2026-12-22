"""Reaktive Policys (nur die letzte Meldung): eigene Markov-Kette, unabhängig von der Regler-Bewertung des Kerns, die Würfel-Kurve und die Regel in Worten.

Zustand der Kette: (Weltzustand nach der Aktion, Meldung aus diesem Zustand). Die Policy wählt je Meldung eine Verteilung über die Aktionen; die erste Aktion ist frei
(es gibt noch keine Meldung) und wird am besten gewählt."""
import numpy as np

import rw_pomdp as M
from vdz_constants import WELT_GANG, WELT_TIGER

GAMMA = M.GAMMA_DAUER


def modell(welt, q):
    """Die Welt bei Sensorgüte q (0 bis 1)."""
    if welt == WELT_TIGER:
        return M.tiger(q)
    if welt == WELT_GANG:
        return M.gang(q=q)
    raise ValueError(f"unbekannte Welt {welt!r}")


def kette_werte(P, pis, gamma=GAMMA):
    """Ertrag der reaktiven Policys pis (n, Meldungen, Aktionen) ab dem Start-Belief, mit der besten ersten Aktion. -> (Werte (n,), erste Aktionen (n,))"""
    pis = np.asarray(pis, float)
    n, O, A = pis.shape
    S = P.S
    W = np.einsum("aqt,atp->aqtp", P.T, P.Z)                                     # P(s', o' | s, a)
    M_pi = np.zeros((n, S, O, S, O))
    r = np.zeros((n, S, O))
    for o in range(O):
        for a in range(A):
            r[:, :, o] += pis[:, o, a, None] * P.R[None, :, a]
            M_pi[:, :, o, :, :] += pis[:, o, a, None, None, None] * W[a][None, :, :, :]
    V = np.linalg.solve(np.eye(S * O)[None] - gamma * M_pi.reshape(n, S * O, S * O), r.reshape(n, S * O, 1))[:, :, 0].reshape(n, S, O)
    erst = np.stack([P.b0 @ P.R[:, a] + gamma * np.einsum("s,stp,ntp->n", P.b0, W[a], V) for a in range(A)], axis=1)
    return erst.max(axis=1), erst.argmax(axis=1)


def kette_wert(P, pi, gamma=GAMMA):
    """Wert einer einzelnen Policy pi (Meldungen, Aktionen) und ihre erste Aktion."""
    v, a0 = kette_werte(P, np.asarray(pi, float)[None], gamma)
    return float(v[0]), int(a0[0])


def familie(welt, ws):
    """Die Ein-Parameter-Familie der Würfel-Kurve, je w eine Policy (n, Meldungen, Aktionen).

    Gang: an der Stirnwand mit Wahrscheinlichkeit w abliefern, sonst rechts; im Regalgang rechts.
    Tiger: nach einer Meldung mit Wahrscheinlichkeit w die andere Tür öffnen, sonst hören."""
    ws = np.atleast_1d(np.asarray(ws, float))
    pis = np.zeros((len(ws), 2, 3))
    if welt == WELT_GANG:
        pis[:, 0, 2] = ws
        pis[:, 0, 1] = 1 - ws
        pis[:, 1, 1] = 1
    elif welt == WELT_TIGER:
        pis[:, :, 0] = (1 - ws)[:, None]
        pis[:, 0, 2] = ws           # Meldung „hört links“: die rechte Tür öffnen
        pis[:, 1, 1] = ws           # Meldung „hört rechts“: die linke Tür öffnen
    else:
        raise ValueError(f"unbekannte Welt {welt!r}")
    return pis


def kurve(welt, q, ws):
    """Ertrag der Familie über w bei Sensorgüte q."""
    return kette_werte(modell(welt, q), familie(welt, ws))[0]


def bestes_w(welt, q, schritte=2001):
    """w mit dem größten Ertrag der Familie auf [0, 1]: grobes Raster, dann verfeinert. -> (w, Wert)"""
    P = modell(welt, q)
    ws = np.linspace(0.0, 1.0, schritte)
    v = kette_werte(P, familie(welt, ws))[0]
    i = int(np.argmax(v))
    fein = np.linspace(max(0.0, ws[i] - ws[1]), min(1.0, ws[i] + ws[1]), 401)
    vf = kette_werte(P, familie(welt, fein))[0]
    j = int(np.argmax(vf))
    if vf[j] <= v[0] + 1e-9:                       # Gleichstand mit „nie würfeln“: w = 0 nennen
        return 0.0, float(v[0])
    return float(fein[j]), float(vf[j])


# ------------------------------------------------------------------ Regel in Worte

def _prozent(x):
    p = 100.0 * x
    return "unter 1 %" if p < 1 else f"{p:.0f} %"


def _anteile(zeile, aktionen, schwelle=0.005):
    return sorted([(float(x), aktionen[a]) for a, x in enumerate(zeile) if x > schwelle], reverse=True)


def regel_in_worten(welt, pi):
    """Satzfragment zur gewürfelten Policy pi (Meldungen, Aktionen). Beschreibt nur die Meldungen dieser Welt (keine, die nie vorkommen)."""
    P = modell(welt, 0.9)
    namen, meldungen = P.aktionen, P.beobachtungen
    vorne = "bei" if welt == WELT_GANG else "nach"
    teile = []
    for o, meldung in enumerate(meldungen):
        a = _anteile(pi[o], namen)
        if len(a) == 1:
            teile.append(f"{vorne} „{meldung}“ immer {a[0][1]}")
        else:
            haupt = a[0][1]
            rest = ", ".join(f"in {_prozent(x)} der Fälle {n}" for x, n in a[1:])
            teile.append(f"{vorne} „{meldung}“ {rest}, sonst {haupt}")
    if welt == WELT_TIGER and all(len(_anteile(pi[o], namen)) == 1 and _anteile(pi[o], namen)[0][1] == "hören" for o in range(len(meldungen))):
        return "hört nur zu"
    return "; ".join(teile)


def liefert_nie_ab(v_fest, gamma=GAMMA, schritt=-1.0):
    """Nur im Gang: ein Wert von genau -1 je Schritt für immer heißt, dass nie abgeliefert wird (ein Abliefern brächte +10 oder -30)."""
    return abs(v_fest - schritt / (1 - gamma)) < 1e-6
