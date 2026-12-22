"""Regler (Welt, Sensorgüte), Permalink und Presets. Die Güte je Welt wird getrennt gemerkt."""
import streamlit as st

import vdz_constants as C

Q_KEY = "q_slider"            # Regler; sein Wert wird vor dem Zeichnen aus dem Merker der gewählten Welt gesetzt
WELT_KEY = "welt_radio"


def _merker(welt):
    return f"q_{welt}"


def init_session_state_defaults():
    if WELT_KEY not in st.session_state:
        st.session_state[WELT_KEY] = C.WELT_TIGER
    for welt in C.WELTEN:
        if _merker(welt) not in st.session_state:
            st.session_state[_merker(welt)] = C.Q_STANDARD[welt]


def q_nahe(x):
    """Die nächstliegende Reglerstelle."""
    return min(C.Q_STUFEN, key=lambda s: (abs(s - x), s))


def load_permalink_settings():
    """Einmal je Sitzung: Werte aus der Adresszeile übernehmen (auf gültige Stellen eingerastet)."""
    if "permalink_loaded" in st.session_state:
        return
    qp = st.query_params
    init_session_state_defaults()
    welt = qp.get("welt")
    if welt in C.WELTEN:
        st.session_state[WELT_KEY] = welt
    try:
        q = float(str(qp.get("q")).replace(",", "."))
    except (TypeError, ValueError):
        q = None
    if q is not None and q == q and abs(q) < 1e9:
        st.session_state[_merker(st.session_state[WELT_KEY])] = q_nahe(q)
    st.session_state["permalink_loaded"] = True


def sync_query_params(welt, q):
    try:
        st.query_params["welt"] = welt
        st.query_params["q"] = str(int(q))
    except Exception:
        pass


def q_vorbereiten():
    """Vor dem Zeichnen: den Regler auf den gemerkten Wert der gewählten Welt stellen."""
    st.session_state[Q_KEY] = st.session_state[_merker(st.session_state[WELT_KEY])]


def q_merken():
    st.session_state[_merker(st.session_state[WELT_KEY])] = st.session_state[Q_KEY]


def apply_preset(name):
    p = C.PRESETS[name]
    st.session_state[WELT_KEY] = p["welt"]
    st.session_state[_merker(p["welt"])] = p["q"]


def aktives_preset():
    """Name des Presets, dessen Welt und Güte genau den Reglern entsprechen, sonst None."""
    welt = st.session_state.get(WELT_KEY, C.WELT_TIGER)
    q = st.session_state.get(_merker(welt), C.Q_STANDARD[welt])
    for name, p in C.PRESETS.items():
        if p["welt"] == welt and p["q"] == q:
            return name
    return None


def sidebar_presets():
    """Schnellstart oben in der Seitenleiste; das aktive Preset ist hervorgehoben."""
    st.header("🎯 Schnellstart")
    st.caption("Ein Beispielszenario laden:")
    aktiv = aktives_preset()
    for name in C.PRESETS:
        st.button(name, width="stretch", on_click=apply_preset, args=(name,), help=C.PRESET_HELP.get(name, ""), key=f"preset_{name}",
                  type="primary" if aktiv == name else "secondary")
