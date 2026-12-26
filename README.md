# Reicht die letzte Meldung? Entscheiden, ohne den Zustand zu sehen

Oft sieht man den Zustand der Welt nicht, sondern bekommt nur eine Meldung, die auch falsch sein kann. Reicht es dann, einfach auf die letzte Meldung zu reagieren?

**[→ Demo live ausprobieren](https://sebastianhanisch-verdeckter-zustand-demo.streamlit.app/)** · [GitHub](https://github.com/sebastianhanisch-net/verdeckter-zustand-demo)

Teil der Reihe „Teilbeobachtbare Entscheidungen“: [Wie sicher muss man sein?](https://github.com/sebastianhanisch-net/belief-demo), [Was ist ein Belief wert?](https://github.com/sebastianhanisch-net/belief-wertfunktion-demo), [Abkürzungen beim Entscheiden unter Unsicherheit](https://github.com/sebastianhanisch-net/punktbasiert-demo), [Wie weit zurück?](https://github.com/sebastianhanisch-net/gedaechtnis-fenster-demo), [Lernen, ohne alles zu sehen](https://github.com/sebastianhanisch-net/pomdp-lernen-demo) und [Welches Verfahren wann?](https://github.com/sebastianhanisch-net/pomdp-verfahrenswahl-demo).

Spiele mit verdeckter Information (Poker) zeigt die [verdeckte-information-demo](https://github.com/sebastian-hanisch/verdeckte-information-demo); hier entscheidet man gegen die Natur, ohne Gegenspieler.

## Was man sieht

1. **Zwei Welten:** der **Tiger** hinter einer von zwei Türen (hören −1; öffnen +10 an der richtigen Tür, −100 beim Tiger; nach dem Öffnen liegt er neu) und ein **Lagerroboter im Gang** (vier Zellen, Ziel an der rechten Wand, links und rechts je −1 und mit 0,9 erfolgreich; abliefern im Ziel +10, danach beginnt der nächste Auftrag in einer zufälligen Zelle, sonst −30 und der Roboter bleibt stehen). Der Sensor meldet „Stirnwand“ oder „Regalgang“. Beide Meldungen sind mit der **Sensorgüte q** richtig.
2. **Reicht die letzte Meldung?** Erträge im Vergleich: Zustand bekannt, Belief-optimal (mit Gedächtnis), blind (ohne jede Meldung), reaktiv gewürfelt, reaktiv fest; dazu die gefundene Regel und ein Urteil.
3. **Hilft Würfeln?** Der Ertrag einer Familie reaktiver Policys über der Wahrscheinlichkeit w, die Tür zu öffnen oder abzuliefern.
4. **Aufklapper:** wann die letzte Meldung doch reicht, und die Formeln.

## Kernaussage

Die letzte Meldung ist kein Ersatz für Gedächtnis: Wer nur auf sie reagiert, kann weniger erreichen als jemand, der gar nicht hinsieht und nur mitzählt. Beispiel Gang (vier Zellen, Ziel an der Wand, q = 0,9, Dauerbetrieb mit Abzinsung 0,95, Start gleichverteilt): ohne jede Meldung 17,7; nur mit der letzten Meldung als beste gefundene gewürfelte Policy 3,2 und als beste feste Policy −20; mit Gedächtnis 34,1.

Die Gründe: Im Gang sehen beide Enden gleich aus („Stirnwand“), das Ziel ist nur eines davon. Beim Tiger ist bis q = 0,9 eine einzelne Meldung nicht genug, um eine Tür zu öffnen; die beste reaktive Policy ist dort nicht besser als blind (−20).

## Zahlen (Dauerbetrieb, Abzinsung 0,95, Start gleichverteilt)

Verfehlter Anteil des Beobachtungswerts g = (Belief-optimal − Policy) / (Belief-optimal − blind): 0 = optimal, 1 = so gut wie blind, über 1 = schlechter als blind. g wird nur gezeigt, wenn der Sensor mehr als 1 Ertragspunkt wert ist.

**Tiger** (blind −20, beste feste Policy −20 an allen drei Stellen):

| q | Belief-optimal | reaktiv, gewürfelt (beste gefundene) | g |
|---|---|---|---|
| 0,85 | 19,4 | −20,0 | 1,00 |
| 0,95 | 43,2 | −16,9 | 0,95 |
| 0,99 | 76,5 | −10,9 | 0,91 |

**Gang** (blind 17,7 und beste feste Policy −20 unabhängig von q; die feste Policy liefert nie ab):

| q | Belief-optimal | reaktiv, gewürfelt (beste gefundene) | g |
|---|---|---|---|
| 0,7 | 22,1 | −6,0 | 6,38 |
| 0,9 | 34,1 | 3,2 | 1,89 |
| 1,0 | 46,6 | 8,4 | 1,32 |

**Würfeln:** Im Gang bei q = 0,9 bringt „an der Stirnwand in 29 % der Fälle abliefern, sonst rechts“ 3,22 statt −20 ohne Würfeln; wer dort immer abliefern würde (w = 1), käme auf −195,7. Beim Tiger hilft Würfeln erst bei q > 0,9 und wenig: bei q = 0,95 −16,94 (w rund 0,06, also in rund 6 % der Fälle öffnen) statt −20; immer öffnen (w = 1) ergibt −809.

## Wann die letzte Meldung doch reicht

* **Zwei Entscheidungen:** Die zweite Entscheidung sieht genau eine Meldung, die erste keine; die **beste** reaktive Policy mit freier erster Aktion ist dann optimal. Das ist ein Gesetz, keine Messung.
* **Sichtbarer Neustart** (Tiger meldet nach dem Öffnen „neu“, Dauerbetrieb): Bei q = 0,99 ist die beste reaktive Policy optimal, bei q = 0,95 ist der verfehlte Anteil 0,15, bei q ≤ 0,9 bringt Öffnen nicht mehr als weiter zu hören.
* **Mit Uhr** (Schicht mit h Entscheidungen, keine Abzinsung, die Policy kennt den Schritt und hat je Schritt eine feste Regel): Beim Tiger ist bei q = 0,99 und h = 4, 6, 8 oder 12 die beste Uhr-Policy optimal; bei q = 0,85 bringt die Uhr gegenüber blind nichts. Im Gang (h = 8, q = 0,9) sinkt g von 2,85 (ohne Uhr, beste gefundene gewürfelte Policy) auf 0,48 (mit Uhr, beste feste Regel je Schritt).

## Breite: nicht überall ist reaktiv schlechter als blind

Gezählt sind nur Aufgaben, in denen der Sensor nachweislich (untere Schranke für das Optimum aus 200 Stützpunkten) mehr wert ist als die genannte Schwelle. „Fest“ ist exakt, „gewürfelt“ ist die beste gefundene Policy: Die Zahl „gefunden unter blind“ kann also nur zu groß sein, nicht zu klein.

| Aufgaben | gezählt | fest unter blind | gewürfelt (gefunden) unter blind |
|---|---|---|---|
| Gang, Ziel an der Wand (81 Varianten, Schwelle 1) | 79 | 79 | 73 |
| Gang, Ziel innen (81 Varianten, Schwelle 1) | 67 | 49 | 39 |
| Zufällige kleine Aufgaben (120, Schwelle 0,1) | 61 | 9 | 9 |

Die Gang-Varianten laufen über Länge 3 bis 5, Rutschen 0 / 0,1 / 0,3, Fehlablieferung −10 / −30 / −100 und q = 0,8 / 0,9 / 1,0; die zufälligen Aufgaben haben 3 oder 4 Zustände, 2 oder 3 Aktionen und 2 Meldungen.

## Von Hand mitrechnen (Tiger, sichtbarer Neustart)

Ein Durchgang „hören, dann die andere Tür öffnen“ bringt −1 + 0,95 · (10 q − 100 (1 − q)). Wer nach „neu“ wieder hört, erzielt V = (−1 + 0,95 (110 q − 100)) / (1 − 0,95²): bei q = 0,95 sind das 1310/39 ≈ 33,59. Öffnen lohnt gegenüber weiterem Hören erst, wenn 110 q − 100 > −1, also q > 0,9. Nur hören ergibt −1/(1 − 0,95) = −20. Die Rechnung steht in `tests/test_hand.py`.

## Grenzen

* Zwei kleine Welten. Die Parameter des Tigers (Hören −1, Öffnen +10 / −100, Gehör 0,85, Neustart) folgen [Kaelbling, Littman und Cassandra (1998)](https://people.csail.mit.edu/lpk/papers/aij98-pomdp.pdf), Abschnitt 5.1; das Tiger-Problem steht schon bei [Cassandra, Kaelbling und Littman (1994)](https://cdn.aaai.org/AAAI/1994/AAAI94-157.pdf), dort mit Gehör 0,85 und Neustart, ohne Punktwerte. Der Gang ist selbst gebaut. Die Ergebnisse sind selbst gerechnet.
* „Gewürfelt“ ist eine lokale Suche: Ihr Ertrag ist eine untere Schranke für die beste gewürfelte Policy.
* Die Demo sagt, dass die letzte Meldung nicht reicht, nicht, wie viel Gedächtnis nötig ist.
* Alle Balken gelten im Dauerbetrieb; in einer festen Schicht und mit Uhr sieht es anders aus.
* „Schlechter als blind“ ist nicht allgemein (siehe Breite).

## Neu rechnen

* `python vdz_precompute.py` schreibt `vdz_gang.json` und `vdz_ausnahmen.json` (rund zwei Minuten, je nach Rechner).
* `python tools/vdz_breite.py` schreibt `vdz_breite.json` (rund sechs bis acht Minuten, je nach Rechner).
* Der Tiger wird in der App live gerechnet.

## Tests

178 Tests (`pytest`): die eigene Markov-Kette gegen die Regler-Bewertung des Kerns, gegen eine Vollaufzählung, gegen scipy mit Mehrfachstart und gegen eine Simulation; Handrechnungen mit Brüchen; Eigenschaften (blind ≤ Optimum ≤ Zustand bekannt, fest ≤ gewürfelt); die Ergebniszahlen dieser Seite; die App in jeder Reglerstellung.

```
pip install -r requirements-dev.txt
pytest
streamlit run app.py
```

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
