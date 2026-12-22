"""Plotly-Bilder (Achsen gesperrt, damit Touch-Scrollen nicht am Bild hängen bleibt)."""
import numpy as np
import plotly.graph_objects as go

import vdz_constants as C
import vdz_evaluation as ev

REIHENFOLGE = (("mdp", "vmdp"), ("vstern", "vstern"), ("blind", "vblind"), ("stoch", "vstoch"), ("det", "vdet"))


def build_balken(welt, w):
    """Waagerechte Balken der Erträge. Beim Tiger wird „Zustand bekannt“ (200) bei der Kappe abgeschnitten und beschriftet."""
    kappe = C.ACHSE_KAPPE[welt]
    namen, xs, texte, farben = [], [], [], []
    for key, feld in REIHENFOLGE:
        v = w[feld]
        gekappt = kappe is not None and v > kappe
        namen.append(C.NAMEN[key])
        xs.append(kappe if gekappt else v)
        texte.append(f"{ev.zahl(v, 0)} (Achse gekappt)" if gekappt else ev.zahl(v))
        farben.append(C.FARBEN[key])
    fig = go.Figure(go.Bar(x=xs, y=namen, orientation="h", marker_color=farben, text=texte, textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}: %{text}<extra></extra>"))
    tief = min(0.0, min(xs))
    hoch = max(0.0, max(xs))
    spanne = (hoch - tief) or 1.0
    fig.update_xaxes(title_text="Ertrag (Dauerbetrieb, Abzinsung 0,95)", range=[tief - 0.18 * spanne, hoch + 0.3 * spanne], fixedrange=True, zeroline=True,
                     zerolinecolor="rgba(128,128,128,0.7)")
    fig.update_yaxes(autorange="reversed", fixedrange=True)
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), showlegend=False)
    return fig


def build_kurve(welt, ws, werte, w, w_best, v_best):
    """Ertrag der Würfel-Familie über w mit den Linien blind und Belief-optimal."""
    xs = np.asarray(ws, float)
    ys = np.asarray(werte, float)
    xname = ("Wahrscheinlichkeit w, an der Stirnwand abzuliefern (sonst rechts)" if welt == C.WELT_GANG
             else "Wahrscheinlichkeit w, nach einer Meldung die andere Tür zu öffnen (sonst hören)")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=C.FARBEN["kurve"], width=3), name="reaktiv mit Würfeln",
                             hovertemplate="w = %{x:.3f}: %{y:.1f}<extra></extra>"))
    for key, feld, stil in (("vstern", "vstern", "solid"), ("blind", "vblind", "dash")):
        fig.add_trace(go.Scatter(x=[xs[0], xs[-1]], y=[w[feld], w[feld]], mode="lines", line=dict(color=C.FARBEN[key], dash=stil), name=C.NAMEN[key],
                                 hovertemplate=C.NAMEN[key] + ": %{y:.1f}<extra></extra>"))
    if w_best > 0:
        fig.add_trace(go.Scatter(x=[w_best], y=[v_best], mode="markers", marker=dict(size=11, color=C.FARBEN["kurve"]), name="höchster Ertrag",
                                 hovertemplate="w = %{x:.3f}: %{y:.2f}<extra></extra>"))
        fig.add_annotation(x=w_best, y=v_best, text=f"w = {ev.zahl(w_best, 3)}: {ev.zahl(v_best, 2)}", showarrow=True, arrowhead=2, ax=50, ay=-35,
                           bgcolor="rgba(255,255,255,0.88)", font=dict(color="#222"))
    fig.update_xaxes(title_text=xname, range=[0, float(xs[-1])], fixedrange=True)
    unten, oben = float(min(ys.min(), w["vblind"])), float(max(ys.max(), w["vstern"]))
    rand = 0.08 * ((oben - unten) or 1.0)
    fig.update_yaxes(title_text="Ertrag", range=[unten - rand, oben + rand], fixedrange=True)
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=1.14, x=0))
    return fig
