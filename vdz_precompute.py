"""Werte je Welt und Sensorgüte. Tiger rechnet die App live; der Gang wird vorgerechnet (vdz_gang.json), weil das Optimum je nach Sensorgüte Sekunden braucht.
Dazu die Tabellen für den Aufklapper „Wann die letzte Meldung doch reicht“ (vdz_ausnahmen.json).

Neu rechnen: python vdz_precompute.py"""
import json
import os

import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "1")

import rw_pomdp as M  # noqa: E402
import vdz_constants as C  # noqa: E402
import vdz_reaktiv as R  # noqa: E402

HIER = os.path.dirname(os.path.abspath(__file__))
GANG_DATEI = os.path.join(HIER, "vdz_gang.json")
AUSNAHMEN_DATEI = os.path.join(HIER, "vdz_ausnahmen.json")

SICHTBAR_Q = (85, 90, 905, 91, 92, 95, 99)      # 905 = 0,905 (Promille, wo mehr als zwei Stellen nötig sind)
UHR_Q = (70, 85, 95, 99)
UHR_H = (4, 6, 8, 12)
SCHICHT_Q = (90, 100)
SCHICHT_H = 8
RASTER_STARTS = {"gleichverteilt": None, "Zelle 0": [1, 0, 0, 0], "Zelle 1": [0, 1, 0, 0], "Zelle 2": [0, 0, 1, 0], "Zelle 3": [0, 0, 0, 1],
                 "Zelle 0 oder 3": [0.5, 0, 0, 0.5]}
GAMMAS = (0.8, 0.9, 0.95, 0.99)


def q_aus_code(code):
    """Sensorgüte aus der Kurzschreibweise: 85 -> 0,85; 905 -> 0,905; 100 -> 1,0."""
    return code / 1000.0 if code > 100 else code / 100.0


def _runden(x, n=8):
    return np.round(np.asarray(x, float), n).tolist()


def berechne(welt, q_prozent):
    """Alle Werte der Hauptansicht für eine Welt und Güte (in Prozent)."""
    q = q_prozent / 100.0
    P = R.modell(welt, q)
    L = M.loese(P, max_sek=300)
    if not L.ok:
        raise M.Grenze(f"Optimum nicht fertig: {welt} q={q}")
    vb = M.wert_blind(P)
    fest = M.beste_fenster(P, 1)
    vs, pi, a0 = M.reaktiv_stochastisch(P)
    if fest.wert > vs:                    # die Suche ist lokal; die feste Policy ist ein Sonderfall der gewürfelten
        vs = fest.wert
        pi = np.eye(P.A)[fest.voll]
        a0 = int(fest.praefix[0][0])
    if q_prozent == 50:
        # Die Meldung ist dann reiner Zufall, es wirkt nur der Mittelwert über die Meldungen. Alle gleichwertigen Aufteilungen
        # haben denselben Wert; die Suche findet je nach Rechner eine andere. Angegeben wird die für jede Meldung gleiche.
        pi = np.tile(np.mean(pi, axis=0), (P.O, 1))
    return {
        "welt": welt,
        "q": q_prozent,
        "vstern": round(L.wert(), 8),
        "schranke": float(f"{L.schranke:.3g}"),
        "vblind": round(vb, 8),
        "vmdp": round(M.wert_mdp(P), 8),
        "vdet": round(fest.wert, 8),
        "det_voll": [int(a) for a in fest.voll],
        "det_start": int(fest.praefix[0][0]),
        "vstoch": round(float(vs), 8),
        "pi": _runden(pi, 6),
        "start": int(a0),
    }


def gang_tabelle():
    return {"gamma": M.GAMMA_DAUER, "zeilen": {str(q): berechne(C.WELT_GANG, q) for q in C.GANG_Q_TABELLE}}


def lade_gang():
    with open(GANG_DATEI, encoding="utf-8") as f:
        return json.load(f)


def lade_ausnahmen():
    with open(AUSNAHMEN_DATEI, encoding="utf-8") as f:
        return json.load(f)


def werte(welt, q_prozent):
    """Gang: vorgerechnet; Tiger: live."""
    if welt == C.WELT_GANG:
        return lade_gang()["zeilen"][str(int(q_prozent))]
    return berechne(welt, int(q_prozent))


# ------------------------------------------------------------------ Tabellen für „Wann die letzte Meldung doch reicht“

def sichtbar_zeile(code):
    """Tiger, bei dem man sieht, dass eine neue Runde beginnt (dritte Meldung „neu“)."""
    P = M.tiger(q_aus_code(code), sichtbar=True)
    L = M.loese(P, max_sek=300)
    vb = M.wert_blind(P)
    fest = M.beste_fenster(P, 1)
    vs = max(M.reaktiv_stochastisch(P)[0], fest.wert)
    return {"q": code, "vstern": round(L.wert(), 8), "vblind": round(vb, 8), "vdet": round(fest.wert, 8), "vstoch": round(float(vs), 8)}


def uhr_zeile(code, h):
    """Tiger in der Schicht (h Entscheidungen, keine Abzinsung): die Policy darf den Schritt kennen."""
    P = M.tiger(q_aus_code(code))
    L = M.loese(P, h=h, max_sek=300)
    vb = M.wert_blind(P, h=h)
    return {"q": code, "h": h, "vstern": round(L.wert(), 8), "vblind": round(vb, 8), "vuhr": round(M.beste_uhr(P, h), 8)}


def schicht_gang_zeile(code, h=SCHICHT_H):
    P = M.gang(q=q_aus_code(code))
    L = M.loese(P, h=h, max_sek=300)
    vb = M.wert_blind(P, h=h)
    fest = M.beste_fenster(P, 1, h=h)
    vs = max(M.reaktiv_stochastisch(P, h=h)[0], fest.wert)
    return {"q": code, "h": h, "vstern": round(L.wert(), 8), "vblind": round(vb, 8), "vdet": round(fest.wert, 8), "vstoch": round(float(vs), 8),
            "vuhr": round(M.beste_uhr(P, h), 8)}


def achsen_zeile(start_name=None, gamma=None):
    """Gang q = 0,9: anderer Start-Belief oder andere Abzinsung."""
    b0 = RASTER_STARTS[start_name] if start_name else None
    P = M.gang(q=0.9)
    if b0 is not None:
        P = M.POMDP(P.T, P.Z, P.R, b0, name=P.name, aktionen=P.aktionen, beobachtungen=P.beobachtungen)
    g = M.GAMMA_DAUER if gamma is None else gamma
    L = M.loese(P, gamma=g, max_sek=300)
    vb = M.wert_blind(P, gamma=g)
    fest = M.beste_fenster(P, 1, gamma=g)
    vs = max(M.reaktiv_stochastisch(P, gamma=g)[0], fest.wert)
    return {"vstern": round(L.wert(), 8), "vblind": round(vb, 8), "vdet": round(fest.wert, 8), "vstoch": round(float(vs), 8), "ok": bool(L.ok)}


def blindplan(schritte=16):
    """Die optimale Policy ohne jede Meldung im Gang: je Schritt die Aktion und die Wahrscheinlichkeit, im Ziel zu stehen."""
    P = M.ohne_beobachtung(M.gang(q=0.9))
    L = M.loese(P)
    b = P.b0.copy()
    out = []
    for _ in range(schritte):
        pr = L.politik(b)[0]
        a = int(np.argmax(pr))
        out.append({"aktion": P.aktionen[a], "eindeutig": bool((pr > 0).sum() == 1), "p_ziel": round(float(b[3]), 6)})
        b = b @ P.T[a]
    return out


def ausnahmen():
    return {
        "sichtbar": [sichtbar_zeile(q) for q in SICHTBAR_Q],
        "uhr": [uhr_zeile(q, h) for q in UHR_Q for h in UHR_H],
        "schicht_gang": [schicht_gang_zeile(q) for q in SCHICHT_Q],
        "start": {name: achsen_zeile(start_name=name) for name in RASTER_STARTS},
        "gamma": {str(g): achsen_zeile(gamma=g) for g in GAMMAS},
        "blindplan": blindplan(),
    }


def _schreibe(pfad, daten):
    with open(pfad, "w", encoding="utf-8", newline="\n") as f:
        json.dump(daten, f, ensure_ascii=False, indent=1)
        f.write("\n")


if __name__ == "__main__":
    import time

    t = time.perf_counter()
    _schreibe(GANG_DATEI, gang_tabelle())
    print(f"Gang: {time.perf_counter() - t:.1f} s", flush=True)
    t = time.perf_counter()
    _schreibe(AUSNAHMEN_DATEI, ausnahmen())
    print(f"Ausnahmen: {time.perf_counter() - t:.1f} s", flush=True)
