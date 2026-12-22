"""Kennzahlen, Zahlenformat und Verdikte. Jedes Verdikt ist eine reine Funktion (Art, Text); Art ist success, info oder warning."""
import math

import vdz_constants as C
import vdz_reaktiv as R


def zahl(x, stellen=1):
    """Deutsche Schreibweise mit echtem Minuszeichen; -0,0 wird 0,0."""
    t = f"{x:.{stellen}f}"
    if float(t) == 0:
        t = t.lstrip("-")
    return t.replace(".", ",").replace("-", "−")


def prozent(x, stellen=0):
    return zahl(100.0 * x, stellen) + " %"


def anteil(v, vstern, vblind, mindest=C.D_MINDEST):
    """g = (V* - V) / (V* - V_blind), verfehlter Anteil des Beobachtungswerts; nan, wenn der Sensor höchstens `mindest` Punkte wert ist."""
    d = vstern - vblind
    return (vstern - v) / d if d > mindest else math.nan


def art(v, vstern, vblind):
    """Einordnung der besten reaktiven Policy: 'kein_wert' (D <= 1), 'optimal', 'gleich_blind', 'unter_blind', 'zwischen'."""
    if vstern - vblind <= C.D_MINDEST:
        return "kein_wert"
    if vstern - v <= 1e-4:
        return "optimal"
    if abs(v - vblind) <= 1e-4:
        return "gleich_blind"
    if v < vblind:
        return "unter_blind"
    return "zwischen"


ARTEN = {"kein_wert": "info", "optimal": "success", "gleich_blind": "warning", "unter_blind": "warning", "zwischen": "info"}


def _sagt_nichts(welt):
    return "Die Meldungen sagen nichts über den Ort." if welt == C.WELT_GANG else "Die Meldungen sagen nichts über die Seite."


def verdict_reaktiv(welt, q_prozent, w):
    """Urteil zur Hauptfrage aus den Werten w (vstern, vblind, vdet, vstoch)."""
    vs, vb, vd, vw = w["vstern"], w["vblind"], w["vdet"], w["vstoch"]
    k = art(vw, vs, vb)
    d = vs - vb
    kopf = f"**{C.WELT_NAMEN[welt]}, Sensorgüte {zahl(q_prozent / 100.0, 2)}:** "
    if k == "kein_wert":
        if d < 1e-4:
            text = kopf + _sagt_nichts(welt) + f" „blind“ und Belief-optimal erzielen beide {zahl(vs)}."
        else:
            text = kopf + (f"Der Sensor bringt hier höchstens {zahl(d, 2)} Ertragspunkte gegenüber „blind“; ein Anteil davon wäre nicht sinnvoll. "
                           f"Die beste gefundene reaktive Policy erzielt {zahl(vw)}, „blind“ {zahl(vb)}.")
        return ARTEN[k], text
    g_fest, g_stoch = anteil(vd, vs, vb), anteil(vw, vs, vb)
    mit_zufall = vw - vd > 1e-4
    if k == "gleich_blind":
        text = kopf + (f"Auch die beste gefundene reaktive Policy bringt nur so viel wie gar nicht hinsehen ({zahl(vw)}); Belief-optimal erzielt {zahl(vs)}. "
                       f"Verfehlter Anteil des Beobachtungswerts: {zahl(g_stoch, 2)}.")
    elif k == "unter_blind":
        was = "gefundene reaktive Policy (mit Würfeln)" if mit_zufall else "reaktive Policy"
        text = kopf + (f"**Schlechter als blind.** Die beste {was} erzielt {zahl(vw)}, gar nicht hinsehen {zahl(vb)}, Belief-optimal {zahl(vs)}. "
                       f"Verfehlter Anteil: {zahl(g_stoch, 2)} (ohne Würfeln {zahl(g_fest, 2)}).")
    elif k == "optimal":
        text = kopf + f"Die letzte Meldung reicht: reaktiv erzielt {zahl(vw)} und damit so viel wie Belief-optimal."
    else:
        besser = f"besser als nicht hinzusehen ({zahl(vb)}), aber nur"
        welche = "Die beste gefundene reaktive Policy (mit Würfeln)" if mit_zufall else "Die beste reaktive Policy"
        text = kopf + (f"{welche} ist {besser} {zahl(vw)} gegenüber Belief-optimal {zahl(vs)}. "
                       f"Verfehlter Anteil: {zahl(g_stoch, 2)}" + (f" (ohne Würfeln {zahl(g_fest, 2)})." if mit_zufall else "."))
    return ARTEN[k], text


def zaehle_breite(zeilen, mindest):
    """Zählung über Aufgaben (vdz_breite.json), in denen der Sensor nachweislich mehr als `mindest` Ertragspunkte wert ist (untere Schranke für das Optimum)."""
    nutz = [z for z in zeilen if z["vunten"] - z["vblind"] > mindest]
    return {"alle": len(zeilen), "nutz": len(nutz),
            "fest_unter_blind": sum(z["vfest"] < z["vblind"] - 1e-6 for z in nutz),
            "stoch_unter_blind": sum(z["vstoch"] < z["vblind"] - 1e-6 for z in nutz)}


def ziel_an_der_wand(z):
    return z["ziel"] == z["n"] - 1


def breite_zaehlung(daten):
    """Die drei Zählungen aus vdz_breite.json: Gang mit Ziel an der Wand, Gang mit Ziel innen, zufällige Aufgaben."""
    return {"wand": zaehle_breite([z for z in daten["gang"] if ziel_an_der_wand(z)], C.D_MINDEST),
            "mitte": zaehle_breite([z for z in daten["gang"] if not ziel_an_der_wand(z)], C.D_MINDEST),
            "zufall": zaehle_breite(daten["zufall"], C.D_MINDEST_ZUFALL)}


def regel_satz(welt, w):
    """Die gefundene Regel in einem Satz (gewürfelt, und was die feste tut)."""
    text = "Die beste gefundene gewürfelte Policy " + ("hört nur zu" if R.regel_in_worten(welt, w["pi"]) == "hört nur zu" else "handelt so: " + R.regel_in_worten(welt, w["pi"])) + "."
    if welt == C.WELT_GANG and R.liefert_nie_ab(w["vdet"]):
        text += f" Die beste feste Policy liefert nie ab (Ertrag {zahl(w['vdet'])}: nur die Fahrtkosten)."
    elif welt == C.WELT_TIGER and abs(w["vdet"] + 20) < 1e-6:
        text += f" Die beste feste Policy hört nur zu (Ertrag {zahl(w['vdet'])}: nur die Hörkosten)."
    return text


def verdict_wuerfeln(welt, q_prozent, kurve_bestes_w, kurve_bester_wert, v0, v1, vblind, vstern):
    """Urteil zum Würfeln: bestes w der Ein-Parameter-Familie, ihr Wert, der Wert bei w = 0 und w = 1, blind und Belief-optimal."""
    wort = "an der Stirnwand abliefern" if welt == C.WELT_GANG else "die andere Tür öffnen"
    bei1 = f" Wer immer {wort} würde (w = 1), erzielt {zahl(v1)}."
    if kurve_bestes_w <= 0:
        return ("warning" if vstern - vblind > C.D_MINDEST else "info"), (
            f"**Würfeln hilft nicht:** Der höchste Ertrag liegt bei w = 0 ({zahl(v0)}), jedes Würfeln macht es schlechter." + bei1)
    stoff = f"**Würfeln hilft:** bei w = {zahl(kurve_bestes_w, 3)} erzielt die Familie {zahl(kurve_bester_wert, 2)} statt {zahl(v0, 2)} ohne Würfeln."
    if vstern - vblind < 1e-4:
        return "info", stoff + " " + _sagt_nichts(welt) + bei1
    if vstern - vblind <= C.D_MINDEST:
        return "info", stoff + f" Der Sensor ist hier kaum etwas wert (höchstens {zahl(vstern - vblind, 2)} Punkte gegenüber „blind“)." + bei1
    if kurve_bester_wert < vblind - 1e-4:
        return "warning", stoff + f" Das Höchste der Kurve liegt aber noch unter „blind“ ({zahl(vblind)}) und weit unter Belief-optimal ({zahl(vstern)})." + bei1
    if vstern - kurve_bester_wert > 1e-4:
        return "info", stoff + f" Belief-optimal erzielt {zahl(vstern)}." + bei1
    return "success", stoff + bei1
