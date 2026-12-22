"""Zufall für den Reward-Design-Kern: zählerbasiertes, vektorisiertes SplitMix64.

Der i-te Wert hängt nur von (Zufalls-Seed, Strom, Lauf, Zähler) ab, nicht davon, in welcher Reihenfolge oder in welchem Stapel die Werte abgerufen
werden. Damit sind alle Zahlen auf jeder Plattform bitgleich: verwendet werden nur ganzzahlige Operationen (uint64, Überlauf modulo 2^64) und
eine Division durch eine Zweierpotenz (exakt). Kein exp, log, sin, cos, keine libm-Funktion.

Zähler-Aufbau: Strom (16 Bit) | Lauf (16 Bit) | Zähler (32 Bit). Der Zähler ist frei wählbar, z. B. (Episode * T + Schritt) * K + k.
Jeder Zweck hat seinen eigenen Strom, damit eine Änderung an einem Verfahren die Würfe der anderen nicht verschiebt.
Die Kopie-Konvention der Linie: Datei wortgleich als `<präfix>_rng.py` in die Demo kopieren, nicht hier ändern."""

import numpy as np

MASK = (1 << 64) - 1
_G = np.uint64(0x9E3779B97F4A7C15)
_C1 = np.uint64(0xBF58476D1CE4E5B9)
_C2 = np.uint64(0x94D049BB133111EB)
_S30, _S27, _S31, _S11, _S32 = np.uint64(30), np.uint64(27), np.uint64(31), np.uint64(11), np.uint64(32)

# Ströme (jeder Zweck eigener Strom)
STROM_WAND = 1        # Regale
STROM_GEFAHR = 2      # Gefahrzellen (Rangschlüssel)
STROM_STATION = 3     # Stationszellen (Rangschlüssel)
STROM_ERKUNDEN = 10   # Lerner: ε-Münze
STROM_ZUFALLSAKTION = 11
STROM_RUTSCHEN = 12   # Lerner: Rutschen
STROM_TIEBREAK = 13   # Lerner: Gleichstand beim Lernen
STROM_PRIORITAET = 14  # Lerner: feste Priorität (Zustand, Aktion) für die gierige Politik
STROM_DATEN = 20      # Präferenzdaten und Ähnliches


def splitmix_u64(seed: int, idx) -> np.ndarray:
    """Wert Nummer idx (ab 0) der SplitMix64-Folge mit Startwert `seed`; idx ganzzahliges Array oder Skalar."""
    with np.errstate(over="ignore"):
        z = np.uint64(seed & MASK) + (np.asarray(idx, dtype=np.uint64) + np.uint64(1)) * _G
        z = (z ^ (z >> _S30)) * _C1
        z = (z ^ (z >> _S27)) * _C2
        return z ^ (z >> _S31)


def index(strom: int, lauf, zaehler) -> np.ndarray:
    """Zusammengesetzter Zähler: Strom (unter 2^16), Lauf (unter 2^16), Zähler (unter 2^32); vektorisiert."""
    return ((np.uint64(strom) << np.uint64(48)) | (np.asarray(lauf, dtype=np.uint64) << _S32)
            | np.asarray(zaehler, dtype=np.uint64))


def roh(seed: int, strom: int, lauf, zaehler) -> np.ndarray:
    return splitmix_u64(seed, index(strom, lauf, zaehler))


def uniform(seed: int, strom: int, lauf, zaehler) -> np.ndarray:
    """Gleichverteilt in [0, 1) mit 53 Bit (exakt: ganze Zahl mal 2^-53)."""
    z = roh(seed, strom, lauf, zaehler)
    return (z >> _S11).astype(np.float64) * (1.0 / float(1 << 53))


def ganzzahl(seed: int, strom: int, lauf, zaehler, n: int) -> np.ndarray:
    """Ganzzahl in 0..n-1 (n < 2^31): obere 32 Bit mal n, geteilt durch 2^32 (rein ganzzahlig, kein Rest der Division)."""
    z = roh(seed, strom, lauf, zaehler)
    return (((z >> _S32) * np.uint64(n)) >> _S32).astype(np.int64)


def auswahl(seed: int, strom: int, lauf, zaehler, gewichte) -> np.ndarray:
    """Index nach den Gewichten (letzte Achse; Summe beliebig > 0). Kumulierte Summe in Gleitkomma (nur Grundrechenarten); u * Summe < kumuliert."""
    w = np.asarray(gewichte, dtype=np.float64)
    c = np.cumsum(w, axis=-1)
    u = uniform(seed, strom, lauf, zaehler) * c[..., -1]
    return np.minimum((c <= u[..., None]).sum(axis=-1), w.shape[-1] - 1)


def rang_auswahl(seed: int, strom: int, lauf, kandidaten: np.ndarray, k: int) -> np.ndarray:
    """k Elemente aus `kandidaten` ohne Zurücklegen: kleinste Schlüssel (Schlüssel = uniform über Position; stabil sortiert, Gleichstand nach Position)."""
    kandidaten = np.asarray(kandidaten)
    if k <= 0 or len(kandidaten) == 0:
        return kandidaten[:0]
    schluessel = uniform(seed, strom, lauf, np.arange(len(kandidaten)))
    ordnung = np.argsort(schluessel, kind="stable")[:k]
    return np.sort(kandidaten[ordnung])


# Referenzwerte (feste, aus der Definition von SplitMix64 mit Startwert 0 bzw. 1234567; geprüft von test_kern.py gegen eine reine Python-Ganzzahlrechnung)
REFERENZ_SEED0 = (0xE220A8397B1DCDAF, 0x6E789E6AA1B965F4, 0x06C45D188009454F)
