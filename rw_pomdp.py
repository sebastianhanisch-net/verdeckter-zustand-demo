"""Gemeinsamer Kern der Reihe „Teilbeobachtbare Entscheidungen“: Modelle, Belief-Filter, exakte alpha-Vektor-Wertiteration, exakte Politikbewertung,
QMDP, Most-likely-State, punktbasierte Iteration (PBVI), reaktive und Fenster-Politiken.
Nur numpy. scipy wird nur dann geladen, wenn das eigene kleine LP sein Ergebnis nicht selbst bestätigen kann. Zufall nur über rw_rng (SplitMix64).

Konventionen:
  Zustand s, Aktion a: Belohnung R[s, a] (am Zustand VOR der Aktion), dann s' ~ T[a, s, :], dann Beobachtung o ~ Z[a, s', :].
  Vor der ersten Aktion gibt es keine Beobachtung; der Start-Belief ist b0.
  Zwei Einstellungen: "Schicht" (h Entscheidungen, gamma = 1, V_0 = 0) und "Dauerbetrieb" (h = None, gamma = 0,95).
  Politik = Funktion pol(B, rest) -> Wahrscheinlichkeiten (n x A); B: n Beliefs, rest: noch ausstehende Entscheidungen (None im Dauerbetrieb).
  Gleichstand: alle Aktionen bis TOL_AKTION unter dem Maximum bekommen gleiche Anteile (kein Brechen nach Listenreihenfolge).
"""
import time

import numpy as np

import rw_rng as rng

GAMMA_SCHICHT = 1.0
GAMMA_DAUER = 0.95
EPS_DAUER = 1e-4          # Zielschranke für max |V - V*| im Dauerbetrieb
TOL_AKTION = 1e-8         # Aktionen, die so nah am Maximum liegen, gelten als gleichwertig
TOL_LINIE = 1e-9          # Vektoren, die sich überall um höchstens so viel unterscheiden, gelten als gleich
TOL_LP = 1e-9             # Mindestvorsprung, damit ein Vektor beim Beschneiden (drei und mehr Zustände) bleibt
TOL_STUECK = 1e-12        # Mindestlänge eines Belief-Stücks (zwei Zustände)
AUFLOESUNGEN = (1e-4, 1e-3, 1e-2, 3e-2)   # Belief-Raster der Bewertung im Dauerbetrieb, feinste zuerst

STROM_PBVI = 41
STROM_ZEUGEN = 42
STROM_SUCHE = 43
STROM_INSTANZ = 44
STROM_LAUF_ZUSTAND = 45
STROM_LAUF_BEOBACHTUNG = 46
STROM_LAUF_AKTION = 47


class Grenze(RuntimeError):
    """Eine gesetzte Obergrenze (Vektoren, Knoten, Zeit) wurde überschritten; es wird nie still gekürzt."""


# ================================================================ Modelle

class POMDP:
    """T (A, S, S), Z (A, S', O), R (S, A), b0 (S,). Namenslisten sind nur Beschriftung."""

    def __init__(self, T, Z, R, b0=None, name="", zustaende=None, aktionen=None, beobachtungen=None):
        self.T = np.asarray(T, float)
        self.Z = np.asarray(Z, float)
        self.R = np.asarray(R, float)
        self.A, self.S, _ = self.T.shape
        self.O = self.Z.shape[2]
        self.b0 = np.full(self.S, 1.0 / self.S) if b0 is None else np.asarray(b0, float)
        self.name = name
        self.zustaende = list(zustaende) if zustaende else [f"s{i}" for i in range(self.S)]
        self.aktionen = list(aktionen) if aktionen else [f"a{i}" for i in range(self.A)]
        self.beobachtungen = list(beobachtungen) if beobachtungen else [f"o{i}" for i in range(self.O)]
        assert self.Z.shape == (self.A, self.S, self.O) and self.R.shape == (self.S, self.A) and self.b0.shape == (self.S,)
        assert np.allclose(self.T.sum(2), 1) and np.allclose(self.Z.sum(2), 1) and abs(self.b0.sum() - 1) < 1e-12
        assert self.T.min() >= 0 and self.Z.min() >= 0 and self.b0.min() >= 0
        # M[a, o, s, s'] = P(s', o | s, a)
        self.M = np.stack([np.stack([self.T[a] * self.Z[a][:, o][None, :] for o in range(self.O)]) for a in range(self.A)])


def tiger(q=0.85, c=1.0, gewinn=10.0, strafe=-100.0, sichtbar=False, b0=0.5):
    """Tiger. Zustände 0 = Tiger links, 1 = Tiger rechts; Aktionen 0 hören (-c), 1 links öffnen, 2 rechts öffnen; Beobachtungen 0 = hört links,
    1 = hört rechts (richtig mit q). Nach dem Öffnen liegt der Tiger neu (0,5/0,5) und die Beobachtung ist gleichverteilt.
    sichtbar=True: nach dem Öffnen kommt sicher die dritte Beobachtung "neu". b0 = P(Tiger rechts) am Start."""
    T = np.zeros((3, 2, 2))
    T[0] = np.eye(2)
    T[1] = 0.5
    T[2] = 0.5
    O = 3 if sichtbar else 2
    Z = np.zeros((3, 2, O))
    Z[0, :, :2] = [[q, 1 - q], [1 - q, q]]
    if sichtbar:
        Z[1:, :, 2] = 1.0
    else:
        Z[1:] = 0.5
    R = np.array([[-c, strafe, gewinn], [-c, gewinn, strafe]], float)
    obs = ["hört links", "hört rechts"] + (["neu"] if sichtbar else [])
    return POMDP(T, Z, R, [1 - b0, b0], name=f"tiger(q={q}, c={c}{', sichtbar' if sichtbar else ''})",
                 zustaende=["Tiger links", "Tiger rechts"], aktionen=["hören", "links öffnen", "rechts öffnen"], beobachtungen=obs)


def gang(n=4, ziel=3, q=0.9, p=0.1, schritt=-1.0, gewinn=10.0, fehl=-30.0):
    """Lagerroboter im Gang mit verrauschter Ortung. n Zellen, Ziel in Zelle `ziel`. Aktionen 0 links, 1 rechts, 2 abliefern.
    Fahren (schritt) gelingt mit 1-p, sonst bleibt der Roboter stehen; an der Wand bleibt er immer stehen. Abliefern am Ziel: +gewinn, danach neuer
    Auftrag in einer gleichverteilten Zelle; woanders: fehl, Roboter bleibt. Sensor (nach jeder Aktion, aus der neuen Zelle): 0 = "Stirnwand"
    (Endzellen 0 und n-1), 1 = "Regalgang" (alle anderen); richtig mit q. Start gleichverteilt."""
    T = np.zeros((3, n, n))
    for s in range(n):
        for a, ziel_s in ((0, max(s - 1, 0)), (1, min(s + 1, n - 1))):
            T[a, s, ziel_s] += 1 - p
            T[a, s, s] += p
        if s == ziel:
            T[2, s, :] = 1.0 / n
        else:
            T[2, s, s] = 1.0
    Z = np.zeros((3, n, 2))
    for s in range(n):
        richtig = 0 if s in (0, n - 1) else 1
        Z[:, s, richtig] = q
        Z[:, s, 1 - richtig] = 1 - q
    R = np.zeros((n, 3))
    R[:, 0] = schritt
    R[:, 1] = schritt
    R[:, 2] = fehl
    R[ziel, 2] = gewinn
    return POMDP(T, Z, R, np.full(n, 1.0 / n), name=f"gang(n={n}, ziel={ziel}, q={q}, p={p}, schritt={schritt}, fehl={fehl})",
                 zustaende=[f"Zelle {i}" for i in range(n)], aktionen=["links", "rechts", "abliefern"], beobachtungen=["Stirnwand", "Regalgang"])


def zufalls_pomdp(instanz, S, A, O, seed=777, hauptsymbol=1.5):
    """Zufällige kleine Aufgabe (nur Grundrechenarten, also plattformgleich): Gewichte u^2 zeilenweise normiert, je Zustand ein Hauptsymbol mit
    Zusatzgewicht, R gleichverteilt in [-1, 1], Start gleichverteilt."""
    n = A * S * S + A * S * O + S * A
    u = rng.uniform(seed, STROM_INSTANZ, instanz, np.arange(n))
    T = u[:A * S * S].reshape(A, S, S) ** 2 + 1e-3
    T = T / T.sum(2, keepdims=True)
    Z = u[A * S * S:A * S * S + A * S * O].reshape(A, S, O) ** 2 + 1e-3
    haupt = rng.ganzzahl(seed, STROM_INSTANZ, instanz, n + np.arange(S), O)
    for s in range(S):
        Z[:, s, haupt[s]] += hauptsymbol
    Z = Z / Z.sum(2, keepdims=True)
    R = u[-S * A:].reshape(S, A) * 2 - 1
    return POMDP(T, Z, R, name=f"zufall({instanz}, S={S}, A={A}, O={O})")


def ohne_beobachtung(P):
    """Dieselbe Aufgabe mit nur einer (leeren) Beobachtung; ihr Optimum ist der Wert "blind" V_blind."""
    return POMDP(P.T, np.ones((P.A, P.S, 1)), P.R, P.b0, name=P.name + " blind", zustaende=P.zustaende, aktionen=P.aktionen, beobachtungen=["nichts"])


# ================================================================ Belief-Filter

def belief_schritt(P, b, a, o):
    """Bayes-Filter: (b', P(o | b, a)); b' = None, wenn die Beobachtung unmöglich ist."""
    u = np.asarray(b, float) @ P.M[a, o]
    p = float(u.sum())
    return (u / p if p > 0 else None), p


def nachfolger(P, B, a):
    """B (n, S) -> B2 (n, O, S) und Wahrscheinlichkeiten po (n, O); bei po = 0 steht in B2 eine Nullzeile."""
    U = np.stack([B @ P.M[a, o] for o in range(P.O)], axis=1)
    po = U.sum(2)
    return U / np.where(po > 0, po, 1.0)[:, :, None], po


def belief_folge(P, schritte, b0=None):
    """Beliefs nach den Paaren (a, o) in `schritte`; Zeile 0 ist der Start-Belief."""
    b = P.b0 if b0 is None else np.asarray(b0, float)
    out = [b]
    for a, o in schritte:
        b, p = belief_schritt(P, b, a, o)
        if b is None:
            raise ValueError("unmögliche Beobachtung in der Folge")
        out.append(b)
    return np.array(out)


def gleich_anteile(Q, tol=TOL_AKTION):
    """Q (n, A) -> Wahrscheinlichkeiten: gleiche Anteile für alle Aktionen bis tol unter dem Zeilenmaximum."""
    m = Q >= Q.max(axis=1, keepdims=True) - tol
    return m / m.sum(axis=1, keepdims=True)


# ================================================================ Obere Hülle bei zwei Zuständen
# Ein Vektor (v0, v1) ist die Gerade v0 (1 - x) + v1 x über x = b(Zustand 1). Eine Hülle ist (L, t): Geraden L (m, 2), nach x geordnet, mit
# Grenzen 0 = t_0 < t_1 < ... < t_m = 1; auf [t_i, t_{i+1}] ist L[i] maximal.

def huelle_2(V):
    """Exakte obere Hülle beliebiger Geraden: Indizes (nach x geordnet) und Grenzen t. Eine Gerade fällt nur weg, wenn das Stück, auf dem sie
    keiner anderen unterliegt, höchstens TOL_STUECK lang ist (paarweise Schnittpunkte, keine Kettenentscheidung)."""
    V = np.asarray(V, float)
    if len(V) == 1:
        return np.array([0]), np.array([0.0, 1.0])
    _, erst = np.unique(np.round(V / TOL_LINIE).astype(np.int64), axis=0, return_index=True)
    erst.sort()
    a = V[erst, 0]
    s = V[erst, 1] - a
    n = len(erst)
    lo, hi = np.zeros(n), np.ones(n)
    block = max(1, 2_000_000 // n)
    for c0 in range(0, n, block):
        sl = slice(c0, min(n, c0 + block))
        da = a[sl, None] - a[None, :]                     # a_i - a_j
        ds = s[None, :] - s[sl, None]                     # s_j - s_i
        steiler, flacher = ds > 1e-13, ds < -1e-13
        x = da / np.where(steiler | flacher, ds, 1.0)
        hi[sl] = np.minimum(1.0, np.where(steiler, x, np.inf).min(1))
        lo[sl] = np.maximum(0.0, np.where(flacher, x, -np.inf).max(1))
        unterlegen = (~(steiler | flacher) & (da < -1e-12)).any(1)
        hi[sl] = np.where(unterlegen, -1.0, hi[sl])
    k = np.flatnonzero(hi - lo > TOL_STUECK)
    k = k[np.lexsort((s[k], lo[k]))]
    if len(k) > 1:
        neu = np.ones(len(k), bool)
        neu[1:] = np.abs(V[erst[k[1:]]] - V[erst[k[:-1]]]).max(1) > TOL_LINIE
        k = k[neu]
    t = np.concatenate([[0.0], lo[k][1:], [1.0]])
    idx = erst[k]
    L2, pos, t = _vorsprung_beschneiden(V[idx], np.arange(len(idx)), t)
    return idx[pos], t


TOL_VORSPRUNG = 1e-9      # Gerade, die die Huelle der uebrigen nirgends um mehr als so viel hebt, faellt weg


def _vorsprung_beschneiden(L, lab, t):
    """Wertbasiertes Beschneiden der Huelle (zwei Zustaende): entfernt wiederholt die Gerade mit dem kleinsten Vorsprung, solange er <= TOL_VORSPRUNG ist.
    Vorsprung = Hoehe ueber der Huelle der uebrigen (am Schnitt der Nachbarn bzw. am Rand). Rundungssplitter (Stuecke der Laenge ~1e-11 an Dreifachpunkten)
    haben Vorsprung ~1e-14 und fallen so weg; echte Stuecke, auch sehr kurze mit merklichem Vorsprung, bleiben."""
    keep = np.arange(len(L))
    while len(keep) > 1:
        a = L[keep, 0]
        s = L[keep, 1] - L[keep, 0]
        m = len(keep)
        vor = np.full(m, np.inf)
        vor[0] = a[0] - a[1]
        vor[m - 1] = (a[m - 1] + s[m - 1]) - (a[m - 2] + s[m - 2])
        if m > 2:
            d = s[:-2] - s[2:]
            x = np.clip((a[2:] - a[:-2]) / np.where(d == 0, 1.0, d), 0.0, 1.0)
            vor[1:-1] = np.where(d == 0, np.inf, (a[1:-1] + s[1:-1] * x) - np.maximum(a[:-2] + s[:-2] * x, a[2:] + s[2:] * x))
        j = int(np.argmin(vor))
        if vor[j] > TOL_VORSPRUNG:
            break
        keep = np.delete(keep, j)
    if len(keep) == len(L):
        return L, lab, t
    L, lab = L[keep], lab[keep]
    a, s = L[:, 0], L[:, 1] - L[:, 0]
    t = np.concatenate([[0.0], np.clip((a[:-1] - a[1:]) / (s[1:] - s[:-1]), 0.0, 1.0), [1.0]]) if len(L) > 1 else np.array([0.0, 1.0])
    return L, lab, t


def _stuecke_saeubern(L, lab, von, bis):
    halt = bis - von > TOL_STUECK
    L, lab, von = L[halt], lab[halt], von[halt]
    if len(L) > 1:
        neu = np.ones(len(L), bool)
        neu[1:] = np.abs(L[1:] - L[:-1]).max(1) > TOL_LINIE
        L, lab, von = L[neu], lab[neu], von[neu]
    return _vorsprung_beschneiden(L, lab, np.concatenate([[0.0], von[1:], [1.0]]))


def _gemeinsame_stuecke(t1, t2):
    t = np.unique(np.concatenate([t1, t2]))
    mitte = 0.5 * (t[:-1] + t[1:])
    i = np.clip(np.searchsorted(t1, mitte, "right") - 1, 0, len(t1) - 2)
    j = np.clip(np.searchsorted(t2, mitte, "right") - 1, 0, len(t2) - 2)
    return t, i, j


def _huelle_summe(L1, t1, L2, t2):
    """Hülle der Summe zweier konvexer stückweise linearer Funktionen (Kreuzsumme und Beschneiden in einem Schritt, linear in der Größe)."""
    t, i, j = _gemeinsame_stuecke(t1, t2)
    L = L1[i] + L2[j]
    L, _, t = _stuecke_saeubern(L, np.zeros(len(L), int), t[:-1], t[1:])
    return L, t


def _huelle_max(L1, lab1, t1, L2, lab2, t2):
    """Hülle des Maximums zweier Hüllen; bei deckungsgleichen Geraden bleibt die erste (nur die Beschriftung, Entscheidungen laufen über q())."""
    t, i, j = _gemeinsame_stuecke(t1, t2)
    x0, x1 = t[:-1], t[1:]
    d = L1[i] - L2[j]
    d0 = d[:, 0] * (1 - x0) + d[:, 1] * x0
    d1 = d[:, 0] * (1 - x1) + d[:, 1] * x1
    erst_vorn = (d0 > 0) | ((d0 == 0) & (d1 >= 0))
    erst_hinten = (d1 > 0) | ((d1 == 0) & (d0 >= 0))
    kreuzt = d0 * d1 < 0
    xs = np.where(kreuzt, x0 + (x1 - x0) * d0 / np.where(kreuzt, d0 - d1, 1.0), x1)
    L = np.stack([np.where(erst_vorn[:, None], L1[i], L2[j]), np.where(erst_hinten[:, None], L1[i], L2[j])], 1).reshape(-1, 2)
    lab = np.stack([np.where(erst_vorn, lab1[i], lab2[j]), np.where(erst_hinten, lab1[i], lab2[j])], 1).reshape(-1)
    return _stuecke_saeubern(L, lab, np.stack([x0, xs], 1).reshape(-1), np.stack([xs, x1], 1).reshape(-1))


def stuecke(G, labels):
    """Zwei Zustände: Liste (x0, x1, Aktion, Vektor) der oberen Hülle, x = P(Zustand 1)."""
    idx, t = huelle_2(G)
    return [(float(t[i]), float(t[i + 1]), int(labels[j]), G[j]) for i, j in enumerate(idx)]


# ================================================================ LP und Beschneiden bei drei und mehr Zuständen

def _spiel(K):
    """max über b im Simplex von min_j b . K[:, j] (Matrixspiel, eigenes Simplexverfahren mit S Nebenbedingungen). Gibt (b, Wert); der Wert ist
    direkt aus b nachgerechnet (also erreichbar). Lässt sich die Optimalität nicht über die Gegenseite bestätigen, rechnet scipy (HiGHS) nach."""
    S, n = K.shape
    if n == 1:
        i = int(np.argmax(K[:, 0]))
        b = np.zeros(S)
        b[i] = 1.0
        return b, float(K[i, 0])
    schub = 1.0 - K.min()
    breite = n + S + 1
    tab = np.zeros((S, breite))
    tab[:, :n] = K + schub
    tab[:, n:n + S] = np.eye(S)
    tab[:, -1] = 1.0
    z = np.zeros(breite)
    z[:n] = -1.0
    basis = np.arange(n, n + S)
    for it in range(20 * S + 200):
        if it < 10 * S:
            j = int(np.argmin(z[:-1]))
            if z[j] >= -1e-12:
                break
        else:                                             # Bland gegen Zyklen
            neg = np.flatnonzero(z[:-1] < -1e-12)
            if not len(neg):
                break
            j = int(neg[0])
        col = tab[:, j]
        pos = col > 1e-11
        if not pos.any():
            break
        quote = np.where(pos, tab[:, -1] / np.where(pos, col, 1.0), np.inf)
        kand = np.flatnonzero(quote <= quote.min() + 1e-12)
        r = int(kand[np.argmin(basis[kand])])
        zeile = tab[r] / tab[r, j]
        fak = tab[:, j].copy()
        tab -= fak[:, None] * zeile[None, :]
        tab[r] = zeile
        z -= z[j] * zeile
        basis[r] = j
    b = np.clip(z[n:n + S], 0.0, None)
    y = np.zeros(n)
    innen = basis < n
    y[basis[innen]] = np.clip(tab[innen, -1], 0.0, None)
    if b.sum() > 0 and y.sum() > 0:
        b = b / b.sum()
        y = y / y.sum()
        unten = float((b @ K).min())
        oben = float((K @ y).max())
        if oben - unten <= 1e-8 * (1.0 + abs(oben)):
            return b, unten
    return _spiel_scipy(K)


def _spiel_scipy(K):
    from scipy.optimize import linprog
    S, n = K.shape
    c = np.zeros(S + 1)
    c[-1] = -1.0
    erg = linprog(c, A_ub=np.hstack([-K.T, np.ones((n, 1))]), b_ub=np.zeros(n), A_eq=[[1.0] * S + [0.0]], b_eq=[1.0],
                  bounds=[(0, 1)] * S + [(None, None)], method="highs")
    if erg.status != 0:
        raise Grenze(f"LP ohne Lösung: {erg.message}")
    b = np.clip(erg.x[:S], 0, None)
    b = b / b.sum()
    return b, float((b @ K).min())


def _spiele(K):
    """Viele Matrixspiele gleicher Größe auf einmal, K (N, S, n). Gibt (b, unten, oben): unten ist mit b erreicht, oben durch eine Mischung der
    Spalten belegt. Sobald oben <= TOL_LP feststeht, wird nicht weitergerechnet (dann zählt nur "kein Vorsprung")."""
    N, S, n = K.shape
    schub = 1.0 - K.min((1, 2))
    breite = n + S + 1
    tab = np.zeros((N, S, breite))
    tab[:, :, :n] = K + schub[:, None, None]
    tab[:, :, n:n + S] = np.eye(S)
    tab[:, :, -1] = 1.0
    z = np.zeros((N, breite))
    z[:, :n] = -1.0
    basis = np.tile(np.arange(n, n + S), (N, 1))
    b = np.zeros((N, S))
    y = np.zeros((N, n))
    nr = np.arange(N)
    schranke = schub + TOL_LP
    runden = 10 * S + 30
    for it in range(runden + 1):
        ks = np.arange(len(nr))
        j = z[:, :-1].argmin(1)
        fertig = (z[ks, j] >= -1e-12) | (z[:, -1] * schranke >= 1.0) | (it == runden)
        col = tab[ks, :, j]
        pos = col > 1e-11
        fertig |= ~pos.any(1)
        if fertig.any():
            f = np.flatnonzero(fertig)
            b[nr[f]] = np.clip(z[f, n:n + S], 0.0, None)
            innen = basis[f] < n
            zeile_nr, platz = np.nonzero(innen)
            y[nr[f[zeile_nr]], basis[f[zeile_nr], platz]] = np.clip(tab[f[zeile_nr], platz, -1], 0.0, None)
            weiter = ~fertig
            if not weiter.any():
                break
            nr, tab, z, basis, schranke = nr[weiter], tab[weiter], z[weiter], basis[weiter], schranke[weiter]
            j, col, pos = j[weiter], col[weiter], pos[weiter]
            ks = np.arange(len(nr))
        quote = np.where(pos, tab[:, :, -1] / np.where(pos, col, 1.0), np.inf)
        r = quote.argmin(1)
        zeile = tab[ks, r] / col[ks, r][:, None]
        tab -= col[:, :, None] * zeile[:, None, :]
        tab[ks, r] = zeile
        z -= z[ks, j][:, None] * zeile
        basis[ks, r] = j
    sb = b.sum(1, keepdims=True)
    b = np.where(sb > 0, b / np.where(sb > 0, sb, 1.0), 1.0 / S)
    unten = (b[:, None, :] @ K)[:, 0].min(1)
    sy = y.sum(1)
    oben = np.where(sy > 0, (K @ y[:, :, None])[:, :, 0].max(1) / np.where(sy > 0, sy, 1.0), np.inf)
    return b, unten, oben


def _vorspruenge(phi, D):
    """Für jede Zeile von phi (N, S) der Vorsprung max_b min_d b . (phi - d) gegenüber D (n, S) samt Belief. Unbestätigte Fälle rechnet _spiel."""
    K = np.transpose(phi[:, None, :] - D[None, :, :], (0, 2, 1))
    b, unten, oben = _spiele(K)
    for i in np.flatnonzero((unten <= TOL_LP) & (oben > TOL_LP)):
        b[i], unten[i] = _spiel(K[i])
    return b, unten


def _pruefpunkte(S, anzahl=None):
    """Ecken, Mitte und feste Zufallspunkte des Simplex (SplitMix64)."""
    anzahl = 100 * S if anzahl is None else anzahl
    u = rng.uniform(1, STROM_ZEUGEN, S, np.arange(anzahl * S)).reshape(anzahl, S) ** 2 + 1e-12
    return np.vstack([np.eye(S), np.full((1, S), 1.0 / S), u / u.sum(1, keepdims=True)])


def _nicht_dominiert(V):
    """Indizes nach Entfernen punktweise unterlegener und gleicher Vektoren (nacheinander, damit nie beide Zwillinge fallen)."""
    n, S = V.shape
    ordn = np.argsort(-V.sum(1), kind="stable")
    X = V[ordn]
    # Vorauslese: was schon unter einem der Spitzenvektoren liegt, fällt sofort
    spitzen = np.unique((_pruefpunkte(S, 20) @ X.T).argmax(1))
    lebt = np.ones(n, bool)
    for i in spitzen:
        if lebt[i]:
            unter = (X[i] >= X - TOL_LINIE).all(1)
            unter[i] = False
            lebt &= ~unter
    W = np.empty_like(X)
    halt = []
    rest = np.flatnonzero(lebt)
    for c0 in range(0, len(rest), 512):
        blk = rest[c0:c0 + 512]
        m0 = len(halt)
        if m0:
            frei = np.ones(len(blk), bool)
            for k0 in range(0, m0, 1024):
                offen = np.flatnonzero(frei)
                if not len(offen):
                    break
                frei[offen] = ~(W[None, k0:min(m0, k0 + 1024)] >= X[blk[offen]][:, None, :] - TOL_LINIE).all(2).any(1)
            blk = blk[frei]
        for i in blk:
            m = len(halt)
            if m > m0 and (W[m0:m] >= X[i] - TOL_LINIE).all(1).any():
                continue
            W[m] = X[i]
            halt.append(i)
    return np.sort(ordn[np.array(halt, dtype=int)])


def beschneide_lp(V, punkte=None):
    """Minimale Menge (Lark-Filter, viele LPs gleichzeitig): Indizes in V und je behaltenem Vektor ein Zeugen-Belief."""
    V = np.asarray(V, float)
    idx = _nicht_dominiert(V)
    W = V[idx]
    n, S = W.shape
    if n == 1:
        return idx, np.full((1, S), 1.0 / S)
    # lexikografisch absteigend: bei Gleichstand an einem Belief gewinnt der erste (ein echter Eckvektor)
    lex = np.lexsort(W.T[::-1])[::-1]
    idx, W = idx[lex], W[lex]
    pkt = _pruefpunkte(S) if punkte is None else np.vstack([_pruefpunkte(S), punkte])
    werte = pkt @ W.T
    best = werte.argmax(1)
    spitze = werte[np.arange(len(pkt)), best]
    werte[np.arange(len(pkt)), best] = -np.inf
    klar = np.flatnonzero(spitze - werte.max(1) > TOL_LP)
    drin, erst = np.unique(best[klar], return_index=True)
    zeuge = {int(i): pkt[klar[e]] for i, e in zip(drin, erst)}
    if not zeuge:
        w = W @ np.full(S, 1.0 / S)
        zeuge[int(np.argmax(w >= w.max() - 1e-12))] = np.full(S, 1.0 / S)
    offen = np.ones(n, bool)
    offen[list(zeuge)] = False
    D = W[list(zeuge)]
    while offen.any():
        kand = np.flatnonzero(offen)
        blk = kand[-max(16, min(2000, 600_000 // (S * len(D)))):]
        b, vorsprung = _vorspruenge(W[blk], D)
        offen[blk[vorsprung <= TOL_LP]] = False
        zb = b[vorsprung > TOL_LP]
        if not len(zb):
            continue
        rest = np.flatnonzero(offen)
        werte = zb @ W[rest].T
        sieger = rest[np.argmax(werte >= werte.max(1, keepdims=True) - 1e-12, axis=1)]
        neu, erst = np.unique(sieger, return_index=True)
        for i, e in zip(neu, erst):
            zeuge[int(i)] = zb[e]
        offen[neu] = False
        D = np.vstack([D, W[neu]])
    drin = list(zeuge)
    drin.sort(key=lambda i: idx[i])
    return idx[drin], np.array([zeuge[i] for i in drin])


# ================================================================ Ein exakter Schritt und die Wertiteration

def _schritt_2(P, G, gamma):
    ganz = None
    kreuz = 0
    for a in range(P.A):
        acc = None
        for o in range(P.O):
            V = P.R[:, a][None, :] / P.O + gamma * G @ P.M[a, o].T
            idx, t = huelle_2(V)
            if acc is None:
                acc = (V[idx], t)
            else:
                acc = _huelle_summe(acc[0], acc[1], V[idx], t)
                kreuz += len(acc[0])
        L, t = acc
        lab = np.full(len(L), a)
        ganz = (L, lab, t) if ganz is None else _huelle_max(ganz[0], ganz[1], ganz[2], L, lab, t)
    L, lab, t = ganz
    zeugen = 0.5 * (t[:-1] + t[1:])
    return L, lab, np.stack([1 - zeugen, zeugen], 1), kreuz


def _schritt_lp(P, G, gamma, max_vektoren, ende):
    alle, lab, kreuz = [], [], 0
    zeugen_alt = []
    for a in range(P.A):
        acc = None
        for o in range(P.O):
            V = P.R[:, a][None, :] / P.O + gamma * G @ P.M[a, o].T
            idx, z = beschneide_lp(V)
            V = V[idx]
            if acc is None:
                acc, acc_z = V, z
            else:
                summe = (acc[:, None, :] + V[None, :, :]).reshape(-1, P.S)
                kreuz += len(summe)
                if len(summe) > 40 * max_vektoren:
                    raise Grenze(f"Kreuzsumme mit {len(summe)} Vektoren (Obergrenze {40 * max_vektoren})")
                idx, acc_z = beschneide_lp(summe, np.vstack([acc_z, z]))
                acc = summe[idx]
            if time.time() > ende:
                raise Grenze("Zeitgrenze im Schritt")
        alle.append(acc)
        lab.append(np.full(len(acc), a))
        zeugen_alt.append(acc_z)
    V = np.vstack(alle)
    idx, z = beschneide_lp(V, np.vstack(zeugen_alt))
    return V[idx], np.concatenate(lab)[idx], z, kreuz


def bellman_schritt(P, G, gamma, max_vektoren=3000, ende=np.inf):
    """Ein exakter Schritt: Vektormenge G (K, S) -> (G', Aktionsmarken, Zeugen-Beliefs, Zahl der gebildeten Summenvektoren)."""
    if P.S == 2:
        return _schritt_2(P, G, gamma)
    return _schritt_lp(P, G, gamma, max_vektoren, ende)


def sup_abstand(G1, G2, schwelle=None):
    """max über alle Beliefs von |V1(b) - V2(b)|, exakt (zwei Zustände: an den Knickstellen; sonst je Vektor ein LP).
    Mit `schwelle`: liegt schon der Wert auf Prüfpunkten darüber, wird dieser (kleinere) Wert zurückgegeben."""
    S = G1.shape[1]
    if S == 2:
        x = np.unique(np.concatenate([huelle_2(G1)[1], huelle_2(G2)[1]]))
        B = np.stack([1 - x, x], 1)
        return float(np.abs((B @ G1.T).max(1) - (B @ G2.T).max(1)).max())
    B = _pruefpunkte(S)
    grob = float(np.abs((B @ G1.T).max(1) - (B @ G2.T).max(1)).max())
    if schwelle is not None and grob > schwelle:
        return grob
    d = grob
    for X, Y in ((G1, G2), (G2, G1)):
        # nur Vektoren, deren einfache obere Schranke (bester einzelner Gegner) über dem bisher Gefundenen liegt
        ob = np.array([(alpha[None, :] - Y).max(1).min() for alpha in X])
        kand = np.flatnonzero(ob > d)
        block = max(16, 600_000 // (S * len(Y)))
        for c0 in range(0, len(kand), block):
            _, wert = _vorspruenge(X[kand[c0:c0 + block]], Y)
            d = max(d, float(wert.max()))
    return d


def _punkt_schritt(P, B, G, gamma):
    """Punktbasierter Schritt an den Beliefs B: je Punkt der beste neue Vektor (ohne Gleichstandsregel, nur zur Beschleunigung)."""
    n = len(B)
    bestw = np.full(n, -np.inf)
    neu = np.zeros((n, P.S))
    nl = np.zeros(n, int)
    for a in range(P.A):
        tot = np.tile(P.R[:, a], (n, 1))
        for o in range(P.O):
            Gao = gamma * G @ P.M[a, o].T
            tot += Gao[(B @ Gao.T).argmax(1)]
        w = (tot * B).sum(1)
        besser = w > bestw
        neu[besser], nl[besser], bestw[besser] = tot[besser], a, w[besser]
    return neu, nl, bestw


def _stuetzpunkte(P, zeugen, hoechstens=600):
    """Zusätzliche Punkte für die Beschleunigung bei drei und mehr Zuständen: von b0 erreichbare Beliefs und Nachfolger der Zeugen."""
    def eindeutig(B):
        _, erst = np.unique(np.round(B, 3), axis=0, return_index=True)
        return B[np.sort(erst)]

    menge = P.b0[None, :]
    front = menge
    while len(menge) < hoechstens // 2:
        neu = np.vstack([nachfolger(P, front, a)[0].reshape(-1, P.S) for a in range(P.A)])
        alt = len(menge)
        menge = eindeutig(np.vstack([menge, neu[neu.sum(1) > 0.5]]))[:hoechstens // 2]
        if len(menge) == alt:
            break
        front = menge[alt:]
    nach = np.vstack([nachfolger(P, zeugen[:100], a)[0].reshape(-1, P.S) for a in range(P.A)])
    return eindeutig(np.vstack([menge, nach[nach.sum(1) > 0.5]]))[:hoechstens]


def _vorausschau(P, G, B, gamma):
    """Q (n, A) = b . R + gamma * Summe über o von max über G."""
    Q = B @ P.R
    for a in range(P.A):
        for o in range(P.O):
            Q[:, a] += gamma * ((B @ P.M[a, o]) @ G.T).max(1)
    return Q


class Loesung:
    """Exakte Lösung. Schicht: stufen[t] = (G_t, Marken) für t = 0..h. Dauerbetrieb: G, marken; schranke begrenzt max |V - V*|.
    stat: je exaktem Schritt ein dict (vektoren, naiv, summen, sek). ok = False: eine Obergrenze hat abgebrochen."""

    def __init__(self, P, h, gamma):
        self.P, self.h, self.gamma = P, h, gamma
        self.stufen, self.stat = [], []
        self.G = self.marken = None
        self.schranke = 0.0
        self.ok = True
        self.schritte = 0
        self.sek = 0.0

    def vektoren(self, rest=None):
        if self.h is None:
            return self.G, self.marken
        rest = self.h if rest is None else rest
        if rest >= len(self.stufen):
            raise Grenze(f"Stufe {rest} wurde nicht erreicht (fertig bis {len(self.stufen) - 1})")
        return self.stufen[rest]

    def wert(self, b=None, rest=None):
        """V(b) (b: ein Belief oder (n, S)); Voreinstellung b0 und der volle Horizont."""
        G = self.vektoren(rest)[0]
        b = self.P.b0 if b is None else np.asarray(b, float)
        return (b @ G.T).max(-1) if b.ndim == 2 else float((G @ b).max())

    def q(self, B, rest=None):
        """Aktionswerte (n, A) durch eine Vorausschau auf V (im letzten Schritt nur R)."""
        G = self.G if self.h is None else self.vektoren((self.h if rest is None else rest) - 1)[0]
        return _vorausschau(self.P, G, np.atleast_2d(np.asarray(B, float)), self.gamma)

    def politik(self, B, rest=None):
        return gleich_anteile(self.q(B, rest))

    def aktionen(self, b=None, rest=None):
        """Liste der optimalen Aktionen im Belief b."""
        b = self.P.b0 if b is None else b
        return [int(a) for a in np.flatnonzero(self.politik(b, rest)[0] > 0)]


def loese(P, h=None, gamma=None, eps=EPS_DAUER, beschleunigt=True, max_vektoren=3000, max_sek=600.0, max_schritte=2000):
    """Exakte alpha-Vektor-Wertiteration.
    h gegeben (Schicht, gamma = 1): h exakte Schritte ab V_0 = 0.
    h = None (Dauerbetrieb, gamma = 0,95): bis gamma/(1-gamma) * sup |HV - V| <= eps. beschleunigt: zwischen den exakten Schritten punktbasierte
    Schritte an den Zeugen-Beliefs (ändert nur, wie schnell V konvergiert; die Schranke stammt immer aus dem letzten exakten Schritt).
    Überschreitet die Vektorzahl max_vektoren oder die Zeit max_sek: ok = False mit der dann gültigen Schranke (Schicht: nur fertige Stufen)."""
    gamma = (GAMMA_DAUER if h is None else GAMMA_SCHICHT) if gamma is None else gamma
    L = Loesung(P, h, gamma)
    t0 = time.time()
    ende = t0 + max_sek
    if h is not None:
        G = np.zeros((1, P.S))
        L.stufen.append((G, np.zeros(1, int)))
        for t in range(1, h + 1):
            ts = time.time()
            naiv = P.A * len(G) ** P.O
            try:
                G, lab, _, kreuz = bellman_schritt(P, G, gamma, max_vektoren, ende)
            except Grenze:
                L.ok = False
                break
            L.stufen.append((G, lab))
            L.stat.append(dict(vektoren=len(G), naiv=naiv, summen=kreuz, sek=time.time() - ts))
            L.schritte = t
            if len(G) > max_vektoren or time.time() > ende:
                L.ok = t == h
                break
        L.sek = time.time() - t0
        return L
    assert gamma < 1
    rund = 2 * P.O * TOL_LP / (1 - gamma)
    fak = gamma / (1 - gamma)
    G = np.full((1, P.S), P.R.min() / (1 - gamma)) if beschleunigt else np.zeros((1, P.S))
    lab = np.zeros(1, int)
    gitter = np.stack([1 - np.linspace(0, 1, 201), np.linspace(0, 1, 201)], 1) if P.S == 2 else None
    for it in range(1, max_schritte + 1):
        ts = time.time()
        naiv = P.A * len(G) ** P.O
        try:
            Gn, labn, zeugen, kreuz = bellman_schritt(P, G, gamma, max_vektoren, ende)
        except Grenze:
            L.ok = False
            break
        res = sup_abstand(Gn, G, schwelle=eps / fak)
        L.stat.append(dict(vektoren=len(Gn), naiv=naiv, summen=kreuz, sek=time.time() - ts))
        L.G, L.marken, L.schritte = Gn, labn, it
        L.schranke = fak * res + rund
        if L.schranke <= eps:
            break
        if len(Gn) > max_vektoren or time.time() > ende or it == max_schritte:
            L.schranke = fak * sup_abstand(Gn, G) + rund
            L.ok = False
            break
        G, lab = Gn, labn
        if beschleunigt:
            B = np.vstack([zeugen, np.eye(P.S)] + ([gitter] if gitter is not None else [_stuetzpunkte(P, zeugen)]))
            # Die Vektoren des exakten Schritts bleiben immer dabei, die Punktschritte legen nur etwas dazu: V fällt dadurch nirgends,
            # und vom unteren Startwert aus ist die Folge mindestens so schnell wie die reine Wertiteration.
            exakt = Gn
            alt = (B @ G.T).max(1)
            punkt = G[(B @ G.T).argmax(1)]
            for _ in range(200):
                neu, _, w = _punkt_schritt(P, B, G, gamma)
                behalten = alt >= w
                neu[behalten] = punkt[behalten]
                punkt = neu
                G = np.vstack([exakt, punkt])
                _, erst = np.unique(np.round(G / TOL_LINIE).astype(np.int64), axis=0, return_index=True)
                G = G[np.sort(erst)]
                jetzt = (B @ G.T).max(1)
                d = float(np.abs(jetzt - alt).max())
                alt = jetzt
                punkt = G[(B @ G.T).argmax(1)]
                if d <= 0.1 * eps / fak or time.time() > ende:
                    break
            G = G[huelle_2(G)[0]] if P.S == 2 else G[_nicht_dominiert(G)]
    if L.G is None:
        L.G, L.marken, L.schranke = G, lab, np.inf
    L.sek = time.time() - t0
    return L


def wert_blind(P, h=None, gamma=None, **kw):
    """V_blind: bester Ertrag ohne jede Beobachtung (nur Uhr und eigene Aktionen), exakt wie loese()."""
    L = loese(ohne_beobachtung(P), h, gamma, **kw)
    if not L.ok:
        raise Grenze(f"V_blind nicht fertig (Schranke {L.schranke:.3g})")
    return L.wert()


def anteil_verfehlt(v, v_stern, v_blind, mindest=1.0):
    """Kennzahl der Linie: (V* - V_pi) / (V* - V_blind). nan, wenn der Sensor weniger als `mindest` Ertragspunkte wert ist (Nenner)."""
    d = v_stern - v_blind
    return float((v_stern - v) / d) if d > mindest else float("nan")


# ================================================================ Regler: exakte Bewertung jeder Politik mit endlichem Gedächtnis

class Regler:
    """Knoten m mit Aktionsverteilung pi[m, a] und Nachfolger weiter[m, a, o]; Start in Knoten `start`."""

    def __init__(self, pi, weiter, start=0, beliefs=None):
        self.pi = np.asarray(pi, float)
        self.weiter = np.asarray(weiter, int)
        self.start = int(start)
        self.beliefs = beliefs
        self.n = len(self.pi)


def werte_je_knoten(P, regler, h=None, gamma=None, R=None):
    """V[m, s]: exakter Ertrag, wenn der Regler in Knoten m und die Welt in Zustand s steht (R: andere Belohnungsmatrix)."""
    gamma = (GAMMA_DAUER if h is None else GAMMA_SCHICHT) if gamma is None else gamma
    R = P.R if R is None else R
    pi, weiter = regler.pi, regler.weiter
    n, S = regler.n, P.S
    r = pi @ R.T
    if h is None and n * S <= 1500:
        M = np.zeros((n, S, n, S))
        knoten = np.arange(n)
        for a in range(P.A):
            for o in range(P.O):
                np.add.at(M, (knoten, slice(None), weiter[:, a, o]), pi[:, a, None, None] * P.M[a, o][None, :, :])
        return np.linalg.solve(np.eye(n * S) - gamma * M.reshape(n * S, n * S), r.reshape(n * S)).reshape(n, S)
    V = np.zeros((n, S))
    zeilen = [(a, np.flatnonzero(pi[:, a] > 0)) for a in range(P.A)]        # nur die Knoten, die a wirklich spielen
    zeilen = [(a, z, pi[z, a, None], weiter[z, a, :]) for a, z in zeilen if len(z)]
    for it in range(h if h is not None else 100_000):
        Vn = r.copy()
        for a, z, p, w in zeilen:
            for o in range(P.O):
                Vn[z] += gamma * p * (V[w[:, o]] @ P.M[a, o].T)
        if h is None:
            # Schranken nach MacQueen: V - Vn liegt überall zwischen gamma/(1-gamma) * min d und * max d (Übergänge sind Verteilungen)
            d = Vn - V
            unten, oben = d.min(), d.max()
            if (oben - unten) * gamma / (1 - gamma) <= 2e-9:
                return Vn + (unten + oben) / 2 * gamma / (1 - gamma)
        V = Vn
    return V


def wert_regler(P, regler, h=None, gamma=None, b0=None, R=None):
    V = werte_je_knoten(P, regler, h, gamma, R)
    return float((P.b0 if b0 is None else b0) @ V[regler.start])


def regler_aus_politik(P, pol, aufloesung=1e-4, max_knoten=100_000, b0=None):
    """Belief-Politik (Dauerbetrieb) als Regler: Knoten = Beliefs, die auf `aufloesung` gerundet verschieden sind (Vertreter = erster gefundener).
    Der Wert dieses Reglers ist exakt; er ist ein Wert der Belief-Politik, so genau die Auflösung die Beliefs trennt."""
    start = np.asarray(P.b0 if b0 is None else b0, float)
    schluessel = lambda B: np.round(B / aufloesung).astype(np.int64)
    nummer = {schluessel(start).tobytes(): 0}
    beliefs, pis, weiter = [start], [], []
    i = 0
    while i < len(beliefs):
        j = len(beliefs)
        B = np.array(beliefs[i:j])
        pr = pol(B, None)
        w = np.repeat(np.arange(i, j), P.A * P.O).reshape(j - i, P.A, P.O)
        for a in range(P.A):
            wahl = np.flatnonzero(pr[:, a] > 0)
            if not len(wahl):
                continue
            B2, po = nachfolger(P, B[wahl], a)
            z, o = np.nonzero(po > 1e-12)
            key, erst, inv = np.unique(schluessel(B2[z, o]), axis=0, return_index=True, return_inverse=True)
            nr = np.empty(len(key), int)
            for u in np.argsort(erst):                    # in der Reihenfolge des ersten Auftretens nummerieren
                k = key[u].tobytes()
                if k not in nummer:
                    nummer[k] = len(beliefs)
                    beliefs.append(B2[z[erst[u]], o[erst[u]]])
                nr[u] = nummer[k]
            w[wahl[z], a, o] = nr[inv.reshape(-1)]
        if len(beliefs) > max_knoten:
            raise Grenze(f"Regler hat mehr als {max_knoten} Belief-Knoten (Auflösung {aufloesung:g})")
        pis.append(pr)
        weiter.append(w)
        i = j
    return Regler(np.vstack(pis), np.vstack(weiter), 0, np.array(beliefs))


def wert_politik(P, pol, h=None, gamma=None, b0=None, aufloesung=None, max_knoten=100_000, anteile=False, info=None):
    """Ertrag der Belief-Politik ab b0, ohne Stichproben. Schicht: Vorwärtsrechnung über alle erreichbaren Beliefs (gleiche zusammengelegt).
    Dauerbetrieb: Wert des Reglers aus regler_aus_politik. aufloesung=None: die feinste aus AUFLOESUNGEN, die in max_knoten passt.
    anteile=True: zusätzlich die (mit gamma^t gewichteten) Aktionsanteile. info (dict) erhält aufloesung und knoten."""
    gamma = (GAMMA_DAUER if h is None else GAMMA_SCHICHT) if gamma is None else gamma
    if h is None:
        stufen = AUFLOESUNGEN if aufloesung is None else (aufloesung,)
        for res in stufen:
            try:
                r = regler_aus_politik(P, pol, res, max_knoten, b0)
                break
            except Grenze:
                if res == stufen[-1]:
                    raise
        if info is not None:
            info.update(aufloesung=res, knoten=r.n)
        v = wert_regler(P, r, None, gamma, b0)
        if not anteile:
            return v
        je = np.array([wert_regler(P, r, None, gamma, b0, R=np.tile(np.eye(P.A)[a], (P.S, 1))) for a in range(P.A)])
        return v, je / je.sum()
    B = np.asarray(P.b0 if b0 is None else b0, float)[None, :]
    p = np.ones(1)
    v, je = 0.0, np.zeros(P.A)
    for t in range(h):
        pr = pol(B, h - t)
        v += gamma ** t * float(p @ (pr * (B @ P.R)).sum(1))
        je += gamma ** t * (p @ pr)
        if t == h - 1:
            break
        neu_B, neu_p = [], []
        for a in range(P.A):
            gew = p * pr[:, a]
            wahl = np.flatnonzero(gew > 0)
            if not len(wahl):
                continue
            B2, po = nachfolger(P, B[wahl], a)
            masse = gew[wahl][:, None] * po
            ok = masse > 1e-15
            neu_B.append(B2[ok])
            neu_p.append(masse[ok])
        B2 = np.vstack(neu_B)
        p2 = np.concatenate(neu_p)
        _, erst, inv = np.unique(np.round(B2, 10), axis=0, return_index=True, return_inverse=True)
        B = B2[erst]
        p = np.bincount(inv.reshape(-1), weights=p2)
        if len(B) > max_knoten:
            raise Grenze(f"mehr als {max_knoten} Beliefs in Schritt {t + 1}")
    return (v, je / je.sum()) if anteile else v


# ================================================================ QMDP, Most-likely-State, Einmal-Regel

def mdp_q(P, h=None, gamma=None):
    """Q-Werte bei bekanntem Zustand. Dauerbetrieb: (S, A), exakt per Politikiteration. Schicht: Liste, Index rest = 1..h (Index 0: Nullen)."""
    gamma = (GAMMA_DAUER if h is None else GAMMA_SCHICHT) if gamma is None else gamma
    if h is not None:
        V = np.zeros(P.S)
        out = [np.zeros((P.S, P.A))]
        for _ in range(h):
            Q = P.R + gamma * (P.T @ V).T
            out.append(Q)
            V = Q.max(1)
        return out
    pol = np.argmax(P.R, 1)
    s = np.arange(P.S)
    for _ in range(1000):
        V = np.linalg.solve(np.eye(P.S) - gamma * P.T[pol, s], P.R[s, pol])
        Q = P.R + gamma * (P.T @ V).T
        neu = np.where(Q[s, pol] >= Q.max(1) - 1e-10, pol, Q.argmax(1))
        if np.array_equal(neu, pol):
            return Q
        pol = neu
    raise Grenze("Politikiteration des MDP bricht nicht ab")


def wert_mdp(P, h=None, gamma=None):
    """Obere Schranke: Ertrag, wenn der Zustand ab dem ersten Schritt bekannt wäre."""
    Q = mdp_q(P, h, gamma)
    return float(P.b0 @ (Q if h is None else Q[h]).max(1))


def pol_qmdp(P, h=None, gamma=None):
    """QMDP: Aktion mit größtem Erwartungswert b . Q_MDP(., a)."""
    Q = mdp_q(P, h, gamma)

    def pol(B, rest=None):
        Qr = Q if h is None else Q[h if rest is None else rest]
        return gleich_anteile(B @ Qr)
    return pol


def pol_mls(P, h=None, gamma=None):
    """Most-likely-State: beste MDP-Aktion im wahrscheinlichsten Zustand; bei gleich wahrscheinlichen Zuständen Mittel über diese Zustände."""
    Q = mdp_q(P, h, gamma)

    def pol(B, rest=None):
        Qr = Q if h is None else Q[h if rest is None else rest]
        je_zustand = gleich_anteile(Qr)
        oben = B >= B.max(1, keepdims=True) - TOL_AKTION
        return (oben / oben.sum(1, keepdims=True)) @ je_zustand
    return pol


def pol_einmal(P, info=0):
    """Einmal-Regel: kaufe die Information (Aktion `info`) genau dann, wenn EINE Beobachtung den erwarteten Sofortertrag der besten anderen Aktion
    um mehr als ihren Preis -b.R[:, info] hebt; sonst die beste andere Aktion."""
    andere = [a for a in range(P.A) if a != info]

    def pol(B, rest=None):
        jetzt = B @ P.R[:, andere]
        danach = sum(((B @ P.M[info, o]) @ P.R[:, andere]).max(1) for o in range(P.O))
        kauf = danach - jetzt.max(1) > -(B @ P.R[:, info]) + TOL_AKTION
        pr = np.zeros((len(B), P.A))
        pr[:, andere] = gleich_anteile(jetzt)
        pr[kauf] = 0.0
        pr[kauf, info] = 1.0
        return pr
    return pol


# ================================================================ PBVI

def gitter_punkte(S, n):
    """Alle Beliefs mit Vielfachen von 1/n (zwei Zustände: n + 1 gleichmäßige Punkte)."""
    def teile(rest, k):
        if k == 1:
            yield [rest]
            return
        for i in range(rest + 1):
            for r in teile(rest - i, k - 1):
                yield [i] + r
    return np.array(list(teile(n, S)), float) / n


def pbvi_punkte(P, n, seed=1, max_runden=400):
    """Belief-Menge nach Pineau u. a. (2003), Erweiterung durch Simulation aller Aktionen: je Runde und Punkt wird je Aktion eine Beobachtung
    gezogen, der Nachfolger mit dem größten L1-Abstand zur Menge kommt dazu (Gleichstand: gezogen), höchstens Verdopplung je Runde.
    Gibt höchstens n Punkte; weniger nur, wenn 30 Runden nacheinander nichts Neues ziehen (eine einzelne leere Runde ist oft nur Zufall)."""
    menge = [P.b0.copy()]
    z = leer = 0
    for _ in range(max_runden):
        if len(menge) >= n:
            break
        neu = []
        for b in menge:
            if len(menge) + len(neu) >= n:
                break
            kand = []
            for a in range(P.A):
                B2, po = nachfolger(P, b[None, :], a)
                o = int(rng.auswahl(seed, STROM_PBVI, 0, z, po[0]))
                z += 1
                kand.append(B2[0, o])
            kand = np.array(kand)
            abst = np.abs(kand[:, None, :] - np.array(menge + neu)[None, :, :]).sum(2).min(1)
            oben = np.flatnonzero(abst >= abst.max() - 1e-12)
            j = oben[int(rng.ganzzahl(seed, STROM_PBVI, 1, z, len(oben)))]
            if abst[j] > 1e-9:
                neu.append(kand[j])
        leer = 0 if neu else leer + 1
        if leer >= 30:
            break
        menge += neu
    return np.array(menge)


class PunktLoesung:
    """Ergebnis von pbvi(): Vektoren G mit Aktionsmarken (Schicht: stufen[rest]), backups = Zahl der Punkt-Backups."""

    def __init__(self, P, h, gamma, punkte):
        self.P, self.h, self.gamma, self.punkte = P, h, gamma, punkte
        self.stufen = []
        self.G = self.marken = None
        self.backups = 0
        self.schritte = 0
        self.ok = h is not None            # Dauerbetrieb: True erst, wenn die Werte an den Punkten stehen

    def vektoren(self, rest=None):
        if self.h is None:
            return self.G, self.marken
        return self.stufen[self.h if rest is None else rest]

    def wert(self, b=None, rest=None):
        """Wertschätzung der Vektormenge in b (im Dauerbetrieb eine untere Schranke)."""
        G = self.vektoren(rest)[0]
        return float((G @ (self.P.b0 if b is None else b)).max())

    def politik(self, B, rest=None):
        """Wie Belief-optimal: eine Vorausschau auf die Vektormenge (im letzten Schritt nur R), Gleichstand zu gleichen Anteilen."""
        G = self.G if self.h is None else self.vektoren((self.h if rest is None else rest) - 1)[0]
        return gleich_anteile(_vorausschau(self.P, G, np.atleast_2d(B), self.gamma))

    def politik_marke(self, B, rest=None):
        """Lehrbuch-Ausführung von PBVI: Aktion des besten Vektors, ohne Vorausschau. Kann viel schlechter sein als .wert."""
        G, lab = self.vektoren(rest)
        W = B @ G.T
        Q = np.full((len(B), self.P.A), -np.inf)
        for a in range(self.P.A):
            if (lab == a).any():
                Q[:, a] = W[:, lab == a].max(1)
        return gleich_anteile(Q)


def _pbvi_schritt(P, B, G, gamma):
    """Backup an den Punkten B. Gleich gute Vektoren je Beobachtung werden gemittelt, gleich gute Aktionen beide behalten."""
    n = len(B)
    V = np.zeros((P.A, n, P.S))
    W = np.zeros((n, P.A))
    for a in range(P.A):
        tot = np.tile(P.R[:, a], (n, 1))
        for o in range(P.O):
            Gao = gamma * G @ P.M[a, o].T
            sc = B @ Gao.T
            m = sc >= sc.max(1, keepdims=True) - 1e-10
            tot += (m @ Gao) / m.sum(1, keepdims=True)
        V[a] = tot
        W[:, a] = (tot * B).sum(1)
    i, a = np.nonzero(W >= W.max(1, keepdims=True) - TOL_AKTION)
    neu = V[a, i]
    _, erst = np.unique(np.column_stack([a, np.round(neu / TOL_LINIE)]).astype(np.int64), axis=0, return_index=True)
    erst.sort()
    return neu[erst], a[erst], W.max(1)


def pbvi(P, punkte, h=None, gamma=None, tol=1e-7, max_schritte=2000):
    """Punktbasierte Wertiteration auf der Menge `punkte`. Dauerbetrieb: Start min R / (1 - gamma), Werte an den Punkten fallen nie, Abbruch,
    wenn sie um weniger als tol steigen (dann .ok = True). Schicht: h Stufen ab V_0 = 0."""
    gamma = (GAMMA_DAUER if h is None else GAMMA_SCHICHT) if gamma is None else gamma
    L = PunktLoesung(P, h, gamma, punkte)
    B = np.asarray(punkte, float)
    if h is not None:
        G = np.zeros((1, P.S))
        L.stufen.append((G, np.zeros(1, int)))
        for _ in range(h):
            G, lab, _ = _pbvi_schritt(P, B, G, gamma)
            L.stufen.append((G, lab))
        L.schritte, L.backups = h, h * len(B)
        return L
    G, lab = np.full((1, P.S), P.R.min() / (1 - gamma)), np.zeros(1, int)
    for it in range(1, max_schritte + 1):
        W = B @ G.T
        alt = W.max(1)
        neu, labn, w = _pbvi_schritt(P, B, G, gamma)
        # Wo der neue Satz an einem Punkt schlechter wäre, bleibt der alte Vektor: die Werte an den Punkten fallen nie. Ohne das kann die
        # Iteration kreisen (beobachtet im Tiger mit 5 Punkten: Ertrag der Politik je nach Schrittzahl 9,29 oder -10).
        schlechter = w < alt - 1e-12
        if schlechter.any():
            i = np.unique(W[schlechter].argmax(1))
            neu, labn = np.vstack([neu, G[i]]), np.concatenate([labn, lab[i]])
        d = float(np.maximum(w - alt, 0.0).max())
        G, lab = neu, labn
        if d < tol:
            L.ok = True
            break
    L.G, L.marken, L.schritte, L.backups = G, lab, it, it * len(B)
    return L


# ================================================================ Fenster-Politiken (k = 1: reaktiv; k = 0: feste Aktion)
# Inhalt "O": die letzten k Beobachtungen; "AO": die letzten k Paare (Aktion, Beobachtung). Fensternummer: Basis-Zahl, ältestes Zeichen zuerst.
# Startfenster: "eigen" (solange weniger als k Zeichen da sind, hat jede Vorgeschichte eine eigene Aktion; Standard),
#               "null" (mit dem Zeichen 0 aufgefüllt), "frei" (bestes volles Fenster als Start).

class Fenster:
    """Ergebnis der Fenstersuche. voll: Aktion je vollem Fenster; praefix[t]: Aktion je Vorgeschichte der Länge t < k (nur start = "eigen");
    exakt = True: über alle Politiken der Klasse bewiesen optimal, sonst untere Schranke aus lokaler Suche."""

    def __init__(self, **kw):
        self.__dict__.update(kw)


def _basis(P, inhalt):
    assert inhalt in ("O", "AO")
    return P.O if inhalt == "O" else P.A * P.O


def fenster_regler(P, k, voll, inhalt="O", start="eigen", praefix=None, startfenster=0):
    """Regler einer deterministischen Fenster-Politik."""
    B = _basis(P, inhalt)
    W = B ** k
    voll = np.asarray(voll, int)
    assert len(voll) == W
    laengen = list(range(k)) if start == "eigen" else []
    anfang = np.concatenate([[0], np.cumsum([B ** t for t in laengen])]).astype(int)
    n = int(anfang[-1]) + W
    akt = np.concatenate([np.asarray(praefix[t], int) for t in laengen] + [voll])
    weiter = np.zeros((n, P.A, P.O), int)
    for t in laengen + [k]:
        ab = anfang[t] if t in laengen else anfang[-1]
        for w in range(B ** t):
            for a in range(P.A):
                for o in range(P.O):
                    z = o if inhalt == "O" else a * P.O + o
                    if t + 1 < k and start == "eigen":
                        ziel = anfang[t + 1] + w * B + z
                    else:
                        ziel = anfang[-1] + (w * B + z) % W
                    weiter[ab + w, a, o] = ziel
    knoten = 0 if start == "eigen" else int(anfang[-1]) + int(startfenster)
    return Regler(np.eye(P.A)[akt], weiter, knoten)


def _u_voll(P, k, inhalt, sig, gamma, rest):
    """Wert U[n, s, w] ab vollem Fenster w für n Politiken sig (n, W); rest = None: unendlich, sonst Zahl der restlichen Schritte."""
    B = _basis(P, inhalt)
    n, W = sig.shape
    S = P.S
    r = P.R.T[sig].transpose(0, 2, 1).reshape(n, S * W)
    M = np.zeros((n, S, W, S, W))
    for w in range(W):
        for o in range(P.O):
            if inhalt == "O":
                w2 = (w * B + o) % W
                M[:, :, w, :, w2] += P.M[sig[:, w], o]
            else:
                for a in range(P.A):
                    w2 = (w * B + a * P.O + o) % W
                    M[:, :, w, :, w2] += (sig[:, w] == a)[:, None, None] * P.M[a, o]
    M = M.reshape(n, S * W, S * W)
    if rest is None:
        U = np.linalg.solve(np.eye(S * W)[None] - gamma * M, r[..., None])[..., 0]
    else:
        U = np.zeros((n, S * W))
        for _ in range(rest):
            U = r + gamma * (M @ U[..., None])[..., 0]
    return U.reshape(n, S, W)


def _fenster_werte(P, k, inhalt, start, sig, h, gamma, praefix=False):
    """Wert der n Politiken sig (volle Fenster); bei start = "eigen" werden die kurzen Vorgeschichten exakt optimiert.
    Gibt (Werte, Startfenster je Politik); mit praefix=True (nur n = 1) zusätzlich die optimalen Präfix-Aktionen je Länge."""
    B = _basis(P, inhalt)
    n = len(sig)
    if start != "eigen":
        U = _u_voll(P, k, inhalt, sig, gamma, h)
        v = np.einsum("s,nsw->nw", P.b0, U)
        if start == "null":
            return v[:, 0], np.zeros(n, int)
        assert start == "frei"
        return v.max(1), v.argmax(1)
    D = k if h is None else min(k, h)
    U = _u_voll(P, k, inhalt, sig, gamma, None if h is None else h - k) if (h is None or h > k) else None
    AO = P.A * P.O
    # Vorgeschichten aller Längen (Kind von Nummer i mit (a, o): i * AO + a * O + o): Gewichte b0 * P(...) und Fensternummer
    gew, fen = [P.b0[None, :]], [np.zeros(1, int)]
    for t in range(D):
        gew.append(np.einsum("ns,aost->naot", gew[t], P.M).reshape(-1, P.S))
        z = np.tile(np.arange(P.O), P.A) if inhalt == "O" else np.arange(AO)
        fen.append((fen[t][:, None] * B + z[None, :]).reshape(-1))
    blatt = np.zeros((n, len(gew[D])))
    if not (h is not None and D == h):
        for w in np.unique(fen[D]):
            wahl = fen[D] == w
            blatt[:, wahl] = gamma ** D * (U[:, :, w] @ gew[D][wahl].T)
    V = blatt
    beste = [None] * D
    for t in range(D - 1, -1, -1):
        Q = gamma ** t * (gew[t] @ P.R)[None, :, :] + V.reshape(n, len(gew[t]), P.A, P.O).sum(3)
        if praefix:
            beste[t] = Q[0].argmax(1)
        V = Q.max(2)
    v = V[:, 0]
    if not praefix:
        return v, np.zeros(n, int)
    akt = [np.zeros(B ** t, int) for t in range(k)]
    weg = np.zeros(1, int)                              # die unter der Politik erreichbaren Vorgeschichten
    for t in range(D):
        a = beste[t][weg]
        akt[t][fen[t][weg]] = a
        weg = (weg[:, None] * AO + a[:, None] * P.O + np.arange(P.O)[None, :]).reshape(-1)
    return v, np.zeros(n, int), akt


def beste_fenster(P, k, h=None, gamma=None, inhalt="O", start="eigen", max_politiken=20_000, neustarts=4, seed=1, vorschlaege=(), paare_bis=40):
    """Beste deterministische Politik auf dem Fenster der Länge k (stationär; Schicht: ohne Uhr).
    Gibt es höchstens max_politiken Belegungen der vollen Fenster, wird aufgezählt (exakt), sonst lokal gesucht (Änderung von einem oder zwei
    Fenstern; Paare nur bei höchstens paare_bis vollen Fenstern) ab festen Aktionen, `vorschlaege` und Zufallsstarts (SplitMix64); dann ist der
    Wert eine untere Schranke."""
    gamma = (GAMMA_DAUER if h is None else GAMMA_SCHICHT) if gamma is None else gamma
    B = _basis(P, inhalt)
    W = B ** k
    if W * P.S > 4000:
        raise Grenze(f"Fenster zu groß ({W} volle Fenster)")
    block = max(1, min(4_000_000 // (W * P.S) ** 2, 2_000_000 // (P.A * P.O) ** k))
    anzahl = P.A ** W if W * np.log2(P.A) < 62 else None

    def werte(sig):
        return np.concatenate([_fenster_werte(P, k, inhalt, start, sig[i:i + block], h, gamma)[0] for i in range(0, len(sig), block)])

    if anzahl is not None and anzahl <= max_politiken:
        sig = (np.arange(anzahl)[:, None] // P.A ** np.arange(W - 1, -1, -1)) % P.A
        v = werte(sig)
        i = int(np.argmax(v))
        best, wert, exakt, geprueft = sig[i], float(v[i]), True, anzahl
    else:
        starts = [np.full(W, a) for a in range(P.A)] + [np.asarray(x, int) for x in vorschlaege]
        for r in range(neustarts):
            starts.append(rng.ganzzahl(seed, STROM_SUCHE, r, np.arange(W), P.A))
        aend = [((i, a),) for i in range(W) for a in range(P.A)]
        if W <= paare_bis:
            aend += [((i, a), (j, b)) for i in range(W) for j in range(i + 1, W) for a in range(P.A) for b in range(P.A)]
        best, wert, exakt, geprueft = None, -np.inf, False, 0
        for s0 in starts:
            cur = np.array(s0, int)
            vc = float(werte(cur[None])[0])
            stufe = 1
            while True:
                liste = [c for c in aend if len(c) == stufe]
                if not liste:
                    break
                kand = np.repeat(cur[None], len(liste), 0)
                for z, c in enumerate(liste):
                    for i, a in c:
                        kand[z, i] = a
                v = werte(kand)
                geprueft += len(kand)
                j = int(np.argmax(v))
                if v[j] > vc + 1e-10:
                    cur, vc, stufe = kand[j], float(v[j]), 1
                elif stufe == 1:
                    stufe = 2
                else:
                    break
            if vc > wert:
                best, wert = cur, vc
    if start == "eigen":
        _, sw, praefix = _fenster_werte(P, k, inhalt, start, np.asarray(best)[None], h, gamma, praefix=True)
    else:
        _, sw = _fenster_werte(P, k, inhalt, start, np.asarray(best)[None], h, gamma)
        praefix = None
    regler = fenster_regler(P, k, best, inhalt, start, praefix, int(sw[0]))
    return Fenster(k=k, inhalt=inhalt, start=start, wert=wert, voll=np.asarray(best), praefix=praefix, startfenster=int(sw[0]), exakt=exakt,
                   geprueft=geprueft, regler=regler)


def fenster_vorschlag(P, k, pol, inhalt="O"):
    """Startpunkt für die Suche: je volles Fenster die Aktion, die die Belief-Politik pol nach diesem Fenster wählt (ab b0, unterwegs mit den
    Aktionen von pol bzw. bei "AO" mit denen des Fensters)."""
    B = _basis(P, inhalt)
    out = np.zeros(B ** k, int)
    for w in range(B ** k):
        b = P.b0
        for t in range(k - 1, -1, -1):
            z = (w // B ** t) % B
            a, o = (int(np.argmax(pol(b[None, :], None)[0])), z) if inhalt == "O" else divmod(z, P.O)
            neu, p = belief_schritt(P, b, a, o)
            b = b if neu is None else neu
        out[w] = int(np.argmax(pol(b[None, :], None)[0]))
    return out


def fenster_erweitern(P, erg, inhalt="O"):
    """Politik der Länge k als Vorschlag für k + 1 (das jüngste k-Stück entscheidet); damit fällt der Suchwert nie unter den der kürzeren Länge."""
    B = _basis(P, inhalt)
    return np.asarray(erg.voll)[np.arange(B ** (erg.k + 1)) % B ** erg.k]


def reaktiv_stochastisch(P, h=None, gamma=None, raster=12, starts=3):
    """Beste gefundene stationäre stochastische reaktive Politik (Verteilung je letzter Beobachtung, Startaktion frei): Raster der Schrittweite
    1/raster, dann Verschieben von Anteilen bis 1e-5. Untere Schranke (kein Beweis). Gibt (Wert, pi (O, A), a0)."""
    gamma = (GAMMA_DAUER if h is None else GAMMA_SCHICHT) if gamma is None else gamma
    S, O, A = P.S, P.O, P.A

    def werte(pis):
        n = len(pis)
        T = np.einsum("noa,aqst->nsotq", pis, P.M).reshape(n, S * O, S * O)
        r = np.einsum("noa,sa->nso", pis, P.R).reshape(n, S * O)
        if h is None:
            W = np.linalg.solve(np.eye(S * O)[None] - gamma * T, r[..., None])[..., 0]
        else:
            W = np.zeros((n, S * O))
            for _ in range(h - 1):
                W = r + gamma * (T @ W[..., None])[..., 0]
        W = W.reshape(n, S, O)
        je = np.array([P.b0 @ P.R[:, a] + (gamma * np.einsum("qt,ntq->n", P.b0 @ P.M[a], W) if h != 1 else np.zeros(n)) for a in range(A)])
        return je.max(0), je.argmax(0)

    zeilen = gitter_punkte(A, raster)
    while len(zeilen) ** O > 120_000:
        raster -= 1
        if raster < 1:
            raise Grenze("zu viele Beobachtungen für das Raster")
        zeilen = gitter_punkte(A, raster)
    m = len(zeilen)
    nr = (np.arange(m ** O)[:, None] // m ** np.arange(O - 1, -1, -1)) % m
    pis = zeilen[nr]
    v = np.concatenate([werte(pis[i:i + 5000])[0] for i in range(0, len(pis), 5000)])
    best, wert = None, -np.inf
    zuege = [(o, i, j) for o in range(O) for i in range(A) for j in range(A) if i != j]
    for k in np.argsort(-v, kind="stable")[:starts]:
        cur, vc = pis[k].copy(), float(v[k])
        d = 1.0 / raster
        while d > 1e-5:
            kand = np.repeat(cur[None], len(zuege), 0)
            for z, (o, i, j) in enumerate(zuege):
                m_ = min(d, kand[z, o, i])
                kand[z, o, i] -= m_
                kand[z, o, j] += m_
            vk = werte(kand)[0]
            j = int(np.argmax(vk))
            if vk[j] > vc + 1e-11:
                cur, vc = kand[j], float(vk[j])
            else:
                d /= 2
        if vc > wert:
            best, wert = cur, vc
    return wert, best, int(werte(best[None])[1][0])


def beste_uhr(P, h, gamma=None, max_menge=20_000):
    """Schicht: beste deterministische Politik aus (Uhrzeit, letzte Beobachtung), exakt durch Rückwärtsrechnung über alle Reststrategien
    (punktweise unterlegene werden gestrichen). Gibt den Wert; Grenze, wenn die Menge max_menge übersteigt."""
    gamma = GAMMA_SCHICHT if gamma is None else gamma
    S, O, A = P.S, P.O, P.A
    regeln = (np.arange(A ** O)[:, None] // A ** np.arange(O - 1, -1, -1)) % A
    U = np.zeros((1, S, O))
    for _ in range(h - 1):
        # K[n, a, s] = Fortsetzung nach Aktion a, wenn die nächste Beobachtung gespeichert wird
        K = gamma * np.einsum("aqst,ntq->nas", P.M, U)
        teile = []
        for d in regeln:
            V = np.stack([P.R[:, d[o]][None, :] + K[:, d[o], :] for o in range(O)], axis=2)
            teile.append(V.reshape(len(U), S * O))
        V = np.vstack(teile)
        if len(V) > 40 * max_menge:
            raise Grenze(f"{len(V)} Reststrategien")
        V = V[_nicht_dominiert(V)]
        if len(V) > max_menge:
            raise Grenze(f"{len(V)} nicht unterlegene Reststrategien")
        U = V.reshape(len(V), S, O)
    K = gamma * np.einsum("aqst,ntq->nas", P.M, U)
    return float(max((P.b0 @ (P.R[:, a][None, :] + K[:, a, :]).T).max() for a in range(A)))


# ================================================================ Ein Lauf zum Anschauen

def lauf(P, pol, schritte, seed=1, nr=0, h=None):
    """Ein simulierter Lauf (nur zur Anzeige, nie zur Bewertung): Zustände, Aktionen, Beobachtungen, Beliefs, Belohnungen."""
    s = int(rng.auswahl(seed, STROM_LAUF_ZUSTAND, nr, 0, P.b0))
    b = P.b0.copy()
    out = dict(s=[s], a=[], o=[], r=[], b=[b])
    for t in range(schritte):
        pr = pol(b[None, :], None if h is None else h - t)[0]
        a = int(rng.auswahl(seed, STROM_LAUF_AKTION, nr, t, pr))
        out["a"].append(a)
        out["r"].append(float(P.R[s, a]))
        s = int(rng.auswahl(seed, STROM_LAUF_ZUSTAND, nr, t + 1, P.T[a, s]))
        o = int(rng.auswahl(seed, STROM_LAUF_BEOBACHTUNG, nr, t, P.Z[a, s]))
        b, _ = belief_schritt(P, b, a, o)
        out["s"].append(s)
        out["o"].append(o)
        out["b"].append(b)
    return {k: np.array(v) for k, v in out.items()}
