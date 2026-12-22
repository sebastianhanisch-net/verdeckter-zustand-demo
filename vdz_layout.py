"""Fester Kopf: der Titel bleibt beim Scrollen oben (Stylesheet setzt an der Klasse `st-key-kopf` des Containers an)."""
import streamlit as st

HINTERGRUND_HELL = "#ffffff"
HINTERGRUND_DUNKEL = "#0e1117"


def dunkles_design() -> bool:
    """Läuft die App im dunklen Streamlit-Design? Ohne Angabe (z. B. in Tests) gilt das helle."""
    try:
        return st.context.theme.type == "dark"
    except Exception:
        return False


_KOPF_CSS = """
<style>
[data-testid="stLayoutWrapper"]:has(> .st-key-kopf),
.st-key-kopf {
  position: sticky;
  top: 3.75rem;
  z-index: 990;
  background-color: __HINTERGRUND__;
}
.st-key-kopf {
  padding: 0.25rem 0 0.5rem 0;
  border-bottom: 1px solid rgba(128, 128, 128, 0.3);
}
.st-key-kopf h1 { font-size: 1.5rem; padding: 0; line-height: 1.25; }
.st-key-kopf [data-testid="stMarkdownContainer"] { margin-bottom: 0; }
@media (max-width: 640px) {
  [data-testid="stLayoutWrapper"]:has(> .st-key-kopf),
  .st-key-kopf { position: static; }
  .st-key-kopf h1 { font-size: 1.15rem; }
}
</style>
"""


def kopf_css(dunkel: bool) -> str:
    return _KOPF_CSS.replace("__HINTERGRUND__", HINTERGRUND_DUNKEL if dunkel else HINTERGRUND_HELL)
