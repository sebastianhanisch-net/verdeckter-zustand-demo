"""Konstanten: Welten, Reglerstellen, Presets, Farben. Alle Zahlen gelten im Dauerbetrieb (unendlich viele Schritte, Abzinsung 0,95), Start gleichverteilt."""

WELT_TIGER, WELT_GANG = "tiger", "gang"
WELTEN = (WELT_TIGER, WELT_GANG)
WELT_NAMEN = {WELT_TIGER: "Tiger hinter zwei Türen", WELT_GANG: "Lagerroboter im Gang"}

Q_STUFEN = (50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 99, 100)          # Sensorgüte in Prozent (dieselben Stellen für beide Welten)
Q_STANDARD = {WELT_TIGER: 85, WELT_GANG: 90}
GANG_Q_TABELLE = (50, 55, 56, 57, 58, 60, 65, 70, 75, 80, 85, 90, 95, 99, 100)   # vorgerechnete Stellen (zusätzlich zu den Reglerstellen für die Messreihe)

KURVE_W_MAX = {WELT_TIGER: 0.2, WELT_GANG: 0.6}                        # Bildbereich der Würfel-Kurve
ACHSE_KAPPE = {WELT_TIGER: 100.0, WELT_GANG: None}                     # beim Tiger ist „Zustand bekannt“ (200) viel größer als alles andere
D_MINDEST = 1.0                                                        # darunter (Ertragspunkte) wird kein Anteil gezeigt
D_MINDEST_ZUFALL = 0.1                                                 # zufällige Aufgaben haben Belohnungen in [-1, 1]

PRESETS = {
    "Tiger, Standard (0,85)": {"welt": WELT_TIGER, "q": 85},
    "Tiger, sehr gutes Gehör (0,95): Würfeln hilft etwas": {"welt": WELT_TIGER, "q": 95},
    "Gang, Standard (0,9)": {"welt": WELT_GANG, "q": 90},
    "Gang, fehlerfreier Sensor (1,0)": {"welt": WELT_GANG, "q": 100},
}
PRESET_HELP = {
    "Tiger, Standard (0,85)": "Das Gehör liegt in 85 % der Fälle richtig. Die beste reaktive Policy hört dann nur zu.",
    "Tiger, sehr gutes Gehör (0,95): Würfeln hilft etwas": "Ab einer Güte über 0,9 bringt gelegentliches Öffnen nach einer Meldung etwas, aber wenig.",
    "Gang, Standard (0,9)": "Der Ortungssensor liegt in 90 % der Fälle richtig. Die beste gefundene reaktive Policy bleibt unter „blind“.",
    "Gang, fehlerfreier Sensor (1,0)": "Auch ein Sensor ohne Fehler sagt nur „Stirnwand“ oder „Regalgang“; die beiden Enden sehen gleich aus.",
}

FARBEN = {"mdp": "#8a8a8a", "vstern": "#1f3a5f", "blind": "#E67E22", "stoch": "#2F6B65", "det": "#4c78a8", "kurve": "#2F6B65"}
NAMEN = {
    "mdp": "Zustand bekannt",
    "vstern": "Belief-optimal (mit Gedächtnis)",
    "blind": "blind (ohne Hinsehen)",
    "stoch": "reaktiv, gewürfelt",
    "det": "reaktiv, fest",
}
