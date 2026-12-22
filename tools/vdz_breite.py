"""Breite: Wie oft bleibt die reaktive Policy unter „blind“? (A) 162 Gang-Varianten, (B) 120 zufällige kleine Aufgaben.
Dauerbetrieb (Abzinsung 0,95), Start gleichverteilt. Schreibt vdz_breite.json in den Wurzelordner.

„Fest“ ist exakt (alle Zuordnungen Meldung -> Aktion), „gewürfelt“ ist die beste gefundene Policy (lokale Suche, Raster 8, 2 Starts). Dass „Sensor mehr als X wert“
ist, wird mit einer unteren Schranke für das Optimum belegt (punktbasierte Iteration, 200 Punkte): so hängt keine Zählung an einer Zeitgrenze.

Aufruf: python tools/vdz_breite.py"""
import json
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
HIER = os.path.dirname(os.path.abspath(__file__))
WURZEL = os.path.dirname(HIER)
sys.path.insert(0, WURZEL)

import numpy as np  # noqa: E402

import rw_pomdp as M  # noqa: E402

GANG_GITTER = [(n, ziel, p, fehl, q) for n in (3, 4, 5) for ziel in (n - 1, (n - 1) // 2) for p in (0.0, 0.1, 0.3)
               for fehl in (-10.0, -30.0, -100.0) for q in (0.8, 0.9, 1.0)]
ZUFALL_GITTER = [(S, A, i) for S in (3, 4) for A in (2, 3) for i in range(30)]


def satz(P):
    """V_blind (exakt), untere Schranke für V*, beste feste und beste gefundene gewürfelte reaktive Policy."""
    vb = M.wert_blind(P, max_sek=600)
    pb = M.pbvi(P, M.pbvi_punkte(P, 200))
    unten = max(pb.wert(), vb)
    fest = M.beste_fenster(P, 1).wert
    stoch = max(M.reaktiv_stochastisch(P, raster=8, starts=2)[0], fest)
    return {"vblind": round(float(vb), 8), "vunten": round(float(unten), 8), "vfest": round(float(fest), 8), "vstoch": round(float(stoch), 8)}


def gang_zeile(n, ziel, p, fehl, q):
    return {"n": n, "ziel": ziel, "p": p, "fehl": fehl, "q": q, **satz(M.gang(n=n, ziel=ziel, q=q, p=p, fehl=fehl))}


def zufall_zeile(S, A, i):
    return {"S": S, "A": A, "i": i, **satz(M.zufalls_pomdp(i, S, A, 2))}


if __name__ == "__main__":
    from vdz_evaluation import breite_zaehlung

    t = time.perf_counter()
    gang = []
    for k, args in enumerate(GANG_GITTER):
        gang.append(gang_zeile(*args))
        if k % 27 == 26:
            print(f"Gang {k + 1}/{len(GANG_GITTER)}, {time.perf_counter() - t:.0f} s", flush=True)
    zufall = []
    for k, args in enumerate(ZUFALL_GITTER):
        zufall.append(zufall_zeile(*args))
        if k % 30 == 29:
            print(f"Zufall {k + 1}/{len(ZUFALL_GITTER)}, {time.perf_counter() - t:.0f} s", flush=True)
    daten = {"gang": gang, "zufall": zufall}
    with open(os.path.join(WURZEL, "vdz_breite.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(daten, f, ensure_ascii=False, indent=0)
        f.write("\n")
    for name, z in breite_zaehlung(daten).items():
        print(name, z)
    print("Gesamt", len(gang), len(zufall), f"{time.perf_counter() - t:.0f} s")
