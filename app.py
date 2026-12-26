# ruff: noqa: E402  (die Hilfsimporte stehen absichtlich hinter dem ersten Aufruf von modul_frisch)
"""Verdeckter Zustand: Reicht die letzte Meldung? Interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Zwei kleine Welten, in denen man den Zustand nicht sieht: der Tiger hinter einer von zwei Türen und ein Lagerroboter im Gang mit verrauschtem Ortungssensor.
Verglichen werden Policys, die nur auf die letzte Meldung reagieren (fest, gewürfelt), mit dem besten Plan ohne jede Meldung und dem Optimum mit Gedächtnis.

Lauffähig mit: streamlit run app.py
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import modul_frisch

modul_frisch.aktualisieren(__file__)      # vor den Hilfsimporten: nach einem Update neu laden, bevor einzelne Namen importiert werden

import json

import numpy as np
import streamlit as st

import vdz_constants as C
import vdz_evaluation as ev
import vdz_precompute as pre
import vdz_reaktiv as R
from vdz_charts import build_balken, build_kurve
from vdz_layout import dunkles_design, kopf_css
from vdz_presets import (
    Q_KEY,
    WELT_KEY,
    init_session_state_defaults,
    load_permalink_settings,
    q_merken,
    q_vorbereiten,
    sidebar_presets,
    sync_query_params,
)

modul_frisch.aktualisieren(__file__)      # zweiter Aufruf: Stand der eben erst geladenen Hilfsmodule merken

st.set_page_config(page_title="Verdeckter Zustand – Sebastian Hanisch", layout="wide")

HIER = os.path.dirname(os.path.abspath(__file__))
GITHUB = "https://github.com/sebastianhanisch-net"


@st.cache_data(show_spinner="Optimum wird berechnet ...")
def _werte(welt, q):
    return pre.werte(welt, q)


@st.cache_data(show_spinner=False)
def _kurve(welt, q):
    ws = np.linspace(0.0, C.KURVE_W_MAX[welt], 601)
    P_q = q / 100.0
    w_best, v_best = R.bestes_w(welt, P_q)
    v0, v1 = (float(v) for v in R.kurve(welt, P_q, [0.0, 1.0]))
    return ws, R.kurve(welt, P_q, ws), w_best, v_best, v0, v1


@st.cache_data(show_spinner=False)
def _tabellen():
    with open(os.path.join(HIER, "vdz_breite.json"), encoding="utf-8") as f:
        breite = json.load(f)
    return pre.lade_ausnahmen(), ev.breite_zaehlung(breite)


st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🚪 Verdeckter Zustand: Reicht die letzte Meldung?")

st.markdown(
    """
Oft sieht man den Zustand der Welt nicht, sondern bekommt nur eine **Meldung**, die auch falsch sein kann. Naheliegend ist es, einfach auf die **letzte Meldung** zu reagieren.
Wie weit das trägt, zeigen zwei kleine Welten: Im Gang bringt selbst die beste gefundene Regel dieser Art **weniger, als gar nicht hinzusehen** und nur mitzuzählen;
beim Tiger bringt sie bis q = 0,9 nichts gegenüber dem Nichthinsehen.
Wählen Sie links eine Welt und die **Sensorgüte q** (die Wahrscheinlichkeit, mit der eine Meldung richtig ist).

*Spiele mit verdeckter Information (Poker) zeigt die Demo [verdeckte-information-demo](https://github.com/sebastian-hanisch/verdeckte-information-demo); hier entscheidet man gegen die Natur, ohne Gegenspieler.*
"""
)
st.caption(
    f"Teil der Reihe „Teilbeobachtbare Entscheidungen“: [Wie sicher muss man sein?]({GITHUB}/belief-demo), [Was ist ein Belief wert?]({GITHUB}/belief-wertfunktion-demo), "
    f"[Abkürzungen beim Entscheiden unter Unsicherheit]({GITHUB}/punktbasiert-demo), [Wie weit zurück?]({GITHUB}/gedaechtnis-fenster-demo), "
    f"[Lernen, ohne alles zu sehen]({GITHUB}/pomdp-lernen-demo) und [Welches Verfahren wann?]({GITHUB}/pomdp-verfahrenswahl-demo)."
)

with st.expander("So funktioniert die Frage", expanded=True):
    st.markdown(
        """
1. **Die Welt hat einen Zustand, den man nicht sieht:** hinter welcher Tür der Tiger liegt oder in welcher Zelle der Roboter steht.
2. **Nach jeder Aktion kommt eine Meldung**, die mit Güte q richtig ist.
3. **Eine reaktive Policy** legt nur fest, was auf welche Meldung folgt, entweder fest („bei dieser Meldung immer das“) oder **gewürfelt** („in 29 % der Fälle das“).
4. **Vergleich:** „blind“ sieht keine Meldung und plant nur mit den eigenen Aktionen; **Belief-optimal** merkt sich alles Gesehene. Der Belief (was man nach allen Meldungen glaubt) ist Thema der nächsten Demo.
        """
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()
    st.header("⚙️ Einstellungen")
    welt = st.radio("Welt", C.WELTEN, format_func=lambda w: C.WELT_NAMEN[w], key=WELT_KEY)
    q_vorbereiten()
    q = st.select_slider("Sensorgüte q", options=list(C.Q_STUFEN), format_func=lambda v: ev.zahl(v / 100.0, 2), key=Q_KEY, on_change=q_merken,
                         help="Wahrscheinlichkeit, mit der eine Meldung richtig ist. 0,5 heißt: die Meldung sagt nichts.")

sync_query_params(welt, q)

w = _werte(welt, int(q))

if welt == C.WELT_TIGER:
    st.markdown(
        """
**Tiger hinter zwei Türen.** Aktionen: **hören** (kostet 1), **links** oder **rechts öffnen** (+10 an der richtigen Tür, −100 beim Tiger). Nach dem Öffnen liegt der Tiger neu,
die Meldung danach ist Zufall. Meldungen: „hört links“ oder „hört rechts“, richtig mit Güte q.
"""
    )
else:
    st.markdown(
        """
**Lagerroboter im Gang.** Vier Zellen nebeneinander, das Ziel ist die Zelle ganz rechts an der Wand. Aktionen: **links**, **rechts** (je −1, gelingt mit 0,9) und **abliefern**
(im Ziel +10, danach beginnt der nächste Auftrag in einer zufälligen Zelle; sonst −30, der Roboter bleibt stehen). Der Sensor meldet „Stirnwand“ (äußere Zellen) oder „Regalgang“ (innere), richtig mit Güte q.
"""
    )

reiter1, reiter2 = st.tabs(["Reicht die letzte Meldung?", "Hilft Würfeln?"])

with reiter1:
    st.plotly_chart(build_balken(welt, w), width="stretch", key=f"balken_{welt}")
    st.caption(
        "Ertrag = Summe der Belohnungen auf Dauer, spätere Schritte mit 0,95 je Schritt abgezinst, Start gleichverteilt. "
        "„Zustand bekannt“ sieht den Zustand direkt und ist eine obere Schranke. Belief-optimal ist mit Gedächtnis; „reaktiv, gewürfelt“ ist die beste gefundene Policy (lokale Suche)."
    )
    st.markdown(ev.regel_satz(welt, w))
    art, text = ev.verdict_reaktiv(welt, int(q), w)
    getattr(st, art)(text)
    st.caption(
        f"Verfehlter Anteil des Beobachtungswerts g = (Belief-optimal − Policy) / (Belief-optimal − blind): 0 = optimal, 1 = so gut wie blind, über 1 = schlechter als blind. "
        f"Werte: Belief-optimal {ev.zahl(w['vstern'])}, blind {ev.zahl(w['vblind'])}, fest {ev.zahl(w['vdet'])}, gewürfelt {ev.zahl(w['vstoch'])}."
    )

with reiter2:
    ws, ys, w_best, v_best, v0, v1 = _kurve(welt, int(q))
    st.plotly_chart(build_kurve(welt, ws, ys, w, w_best, v_best), width="stretch", key=f"kurve_{welt}")
    if welt == C.WELT_GANG:
        st.caption("Die Kurve zeigt eine Familie reaktiver Policys mit einer Stellschraube: an der Stirnwand mit Wahrscheinlichkeit w abliefern, sonst rechts fahren; im Regalgang immer rechts.")
    else:
        st.caption("Die Kurve zeigt eine Familie reaktiver Policys mit einer Stellschraube: nach einer Meldung mit Wahrscheinlichkeit w die andere Tür öffnen, sonst hören.")
    art, text = ev.verdict_wuerfeln(welt, int(q), w_best, v_best, v0, v1, w["vblind"], w["vstern"])
    getattr(st, art)(text)

aus, zaehlung = _tabellen()

with st.expander("Wann die letzte Meldung doch reicht"):
    st.markdown(
        "**Zwei Entscheidungen.** Bei nur zwei Entscheidungen erreicht die **beste** reaktive Policy mit frei gewählter erster Aktion das Optimum: Die zweite Entscheidung sieht genau "
        "eine Meldung, die erste keine. Das ist ein Gesetz, kein Messergebnis; ab drei Entscheidungen gilt es im Allgemeinen nicht mehr."
    )
    st.markdown("**Tiger, wenn man sieht, dass eine neue Runde beginnt** (dritte Meldung „neu“ nach dem Öffnen), Dauerbetrieb:")
    zeilen = [{"q": ev.zahl(pre.q_aus_code(z["q"]), 3).rstrip("0"), "beste reaktive Policy": ev.zahl(z["vstoch"], 2), "Belief-optimal": ev.zahl(z["vstern"], 2),
               "verfehlter Anteil g": ev.zahl(ev.anteil(z["vstoch"], z["vstern"], z["vblind"]), 3)} for z in aus["sichtbar"]]
    st.dataframe(zeilen, hide_index=True, width="stretch")
    st.caption(
        "Ab q > 0,9 öffnet die beste reaktive Policy die andere Tür nach einer Meldung und hört nach „neu“; bei q = 0,9 bringt Öffnen nicht mehr als weiter hören. "
        "Bei q = 0,99 ist das optimal, bei q = 0,95 ist der verfehlte Anteil noch 0,15."
    )
    st.markdown("**Tiger in einer Schicht mit h Entscheidungen (keine Abzinsung), die Policy darf den Schritt kennen** (beste feste Regel je Schritt; verfehlter Anteil g):")
    uhr = []
    for qc in sorted({z["q"] for z in aus["uhr"]}):
        zeile = {"q": ev.zahl(qc / 100.0, 2)}
        for z in (z for z in aus["uhr"] if z["q"] == qc):
            zeile[f"h = {z['h']}"] = ev.zahl(ev.anteil(z["vuhr"], z["vstern"], z["vblind"]), 3)
        uhr.append(zeile)
    st.dataframe(uhr, hide_index=True, width="stretch")
    g9 = aus["schicht_gang"][0]
    st.markdown(
        f"Im Gang hilft die Uhr ebenfalls: In der Schicht mit h = {g9['h']} und q = 0,9 sinkt g von {ev.zahl(ev.anteil(g9['vstoch'], g9['vstern'], g9['vblind']), 2)} "
        f"(ohne Uhr, beste gefundene gewürfelte Policy) auf {ev.zahl(ev.anteil(g9['vuhr'], g9['vstern'], g9['vblind']), 2)} (mit Uhr, beste feste Regel je Schritt), "
        "also besser als blind."
    )
    z = zaehlung
    st.markdown(
        f"**Andere Aufgaben.** „Schlechter als blind“ ist nicht allgemein. Von {z['zufall']['alle']} zufälligen kleinen Aufgaben ist der Sensor in {z['zufall']['nutz']} "
        f"nachweislich mehr als {ev.zahl(C.D_MINDEST_ZUFALL, 1)} Ertragspunkte wert; darunter lag die beste gefundene gewürfelte Policy nur in {z['zufall']['stoch_unter_blind']} "
        f"unter blind. Anders in {z['wand']['alle'] + z['mitte']['alle']} Varianten des Gangs (gezählt, wo der Sensor nachweislich mehr als 1 Punkt wert ist, "
        f"nach einer unteren Schranke aus 200 Stützpunkten): mit Ziel an der "
        f"Wand fest in {z['wand']['fest_unter_blind']} von {z['wand']['nutz']} und gewürfelt (beste gefundene) in {z['wand']['stoch_unter_blind']} von {z['wand']['nutz']} unter "
        f"blind, mit Ziel innen fest in {z['mitte']['fest_unter_blind']} von {z['mitte']['nutz']} und gewürfelt in {z['mitte']['stoch_unter_blind']} von {z['mitte']['nutz']}."
    )

st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    """
| Annahme | Was das bedeutet |
|---|---|
| **Zwei kleine Welten** | Punktwerte und Hörgenauigkeit des Tigers stammen aus [Kaelbling, Littman und Cassandra (1998)](https://people.csail.mit.edu/lpk/papers/aij98-pomdp.pdf), Abschnitt 5.1; der Gang ist selbst gebaut. |
| **Reaktiv = nur die letzte Meldung** | Die Demo sagt, dass die letzte Meldung nicht reicht, nicht, wie viel Gedächtnis nötig ist. |
| **Gewürfelt = gefundene Policy** | Die beste gewürfelte Policy kommt aus einer lokalen Suche; ihr Ertrag ist eine untere Schranke, besser könnte es noch gehen. |
| **Dauerbetrieb** | Die Balken gelten für unendlich viele Schritte mit Abzinsung 0,95; in einer festen Schicht und mit Uhr sieht es anders aus (Aufklapper oben). |
| **„Schlechter als blind“** | Im Gang mit Ziel an der Wand fast durchweg, mit Ziel innen seltener, bei zufälligen Aufgaben selten (siehe Aufklapper oben). |
"""
)

with st.expander("📐 Mathematische Formulierung"):
    st.markdown(
        r"""
**Gegeben und gesucht.** Gegeben sind die Übergänge $T(s' \mid s, a)$, die Belohnung $R(s, a)$, die Meldungswahrscheinlichkeit $Z(o \mid a, s')$ und der Start $b_0$.
Gesucht ist eine Policy mit möglichst großem Ertrag $V = \mathbb E\big[\sum_{t \ge 0} \gamma^t R(s_t, a_t)\big]$ mit $\gamma = 0{,}95$.

| Symbol | Bedeutung |
|---|---|
| $s$, $a$, $o$ | Zustand (nicht sichtbar), Aktion, Meldung |
| $\pi(a \mid o)$ | reaktive Policy: Wahrscheinlichkeit der Aktion $a$ nach der Meldung $o$ (fest: 0 oder 1) |
| $V^*$ | Optimum mit Gedächtnis (Policy über dem Belief), „Belief-optimal“ |
| $V_{\text{blind}}$ | Optimum ohne jede Meldung (nur eigene Aktionen und Zeit) |
| $g$ | $(V^* - V_\pi) / (V^* - V_{\text{blind}})$, nur wenn $V^* - V_{\text{blind}} > 1$ |

**Ertrag einer reaktiven Policy, exakt.** Zustand und letzte Meldung $(s, o)$ bilden eine Markov-Kette:
$$V(s, o) = \sum_a \pi(a \mid o)\Big[R(s,a) + \gamma \sum_{s'} T(s' \mid s,a) \sum_{o'} Z(o' \mid a, s')\, V(s', o')\Big].$$
Ohne erste Meldung wird die erste Aktion frei und am besten gewählt. Feste Policys werden vollständig aufgezählt (bei zwei Meldungen neun Zuordnungen), gewürfelte per lokaler Suche.

**Handrechnung (Tiger, sichtbares Öffnen).** Ein Durchgang „hören, dann die andere Tür öffnen“ bringt $-1 + 0{,}95\,(10q - 100(1-q))$. Wer bei sichtbarem Öffnen nach „neu“ wieder hört, erzielt
$$V = \frac{-1 + 0{,}95\,(110q - 100)}{1 - 0{,}95^2},$$
bei $q = 0{,}95$ also $1310/39 \approx 33{,}59$. Öffnen lohnt gegenüber weiterem Hören erst, wenn $110q - 100 > -1$, also $q > 0{,}9$. Wer nur hört, erzielt $-1/(1-0{,}95) = -20$.

**Verfahren.** Belief-optimal: α-Vektor-Wertiteration (Fehlerschranke höchstens 0,0001); wie sie entsteht, ist Thema späterer Demos.
"""
    )

st.markdown(
    f"Wie man mehr als die letzte Meldung nutzt, nämlich den **Belief**, und daraus entscheidet, zeigt die nächste Demo der Reihe: [Wie sicher muss man sein?]({GITHUB}/belief-demo)."
)

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)
