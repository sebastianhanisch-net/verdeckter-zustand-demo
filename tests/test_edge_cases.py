"""Ränder der Regler und des Permalinks."""
import pytest

import vdz_constants as C
import vdz_evaluation as ev
import vdz_precompute as pre
import vdz_presets as P
import vdz_reaktiv as R


@pytest.mark.parametrize("welt", C.WELTEN)
@pytest.mark.parametrize("q", [50, 100])
def test_raender_der_guete_liefern_werte_und_verdikt(welt, q):
    w = pre.werte(welt, q)
    for feld in ("vstern", "vblind", "vmdp", "vdet", "vstoch"):
        assert w[feld] == w[feld] and abs(w[feld]) < 1e4
    art, text = ev.verdict_reaktiv(welt, q, w)
    assert art in {"info", "warning", "success"} and "nan" not in text
    w_best, v_best = R.bestes_w(welt, q / 100)
    assert 0 <= w_best <= 1 and v_best == v_best


@pytest.mark.parametrize("welt", C.WELTEN)
def test_guete_ein_halb_sagt_nichts(welt):
    w = pre.werte(welt, 50)
    assert w["vstern"] == pytest.approx(w["vblind"], abs=2e-4)
    assert ev.art(w["vstoch"], w["vstern"], w["vblind"]) == "kein_wert"


def test_q_nahe_rastet_ein():
    assert P.q_nahe(85) == 85 and P.q_nahe(87) == 85 and P.q_nahe(88) == 90 and P.q_nahe(0) == 50 and P.q_nahe(500) == 100
    assert P.q_nahe(97) == 95 and P.q_nahe(97.5) == 99 and P.q_nahe(99.6) == 100


def test_kurve_an_den_enden_des_bildbereichs():
    for welt in C.WELTEN:
        v = R.kurve(welt, C.Q_STANDARD[welt] / 100, [0.0, C.KURVE_W_MAX[welt], 1.0])
        assert all(x == x for x in v)
