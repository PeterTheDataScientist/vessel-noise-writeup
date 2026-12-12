"""Vessel template decomposition (the model).

For each minute, the excess power above the slow per-band floor, expressed relative to that floor,
    y_b = max(P_b / F_b - 1, 0),  b = 31.6 Hz ... 5 kHz (23 bands),
is explained by a non-negative combination of fixed spectral templates (also divided by F_b, so each band counts in
units of its own ambient level):
    ship_lo, ship_hi : large-ship received spectra (Wales and Heitmeyer 2002 mean source spectrum, shallow-water
                       cut-off at 30 Hz and at 70 Hz), the vessel templates;
    small            : median HearMyShip small-vessel CPA spectrum (CC0), a vessel template;
    ambient          : the floor spectrum itself (a uniform rise of the ambient, e.g. wind or swell);
    high             : rise confined to 1 to 5 kHz (surf, rain, snapping shrimp);
    low              : rise confined to 31.6 to 50 Hz (flow noise, strumming, swell);
    chorus_k         : one-octave bumps centred at 250 Hz, 500 Hz and 1 kHz (fish and invertebrate choruses).
The vessel estimate is the fitted power of the vessel templates in the 50 to 400 Hz group, reported as a level above
the floor: vSNR = 10 log10(1 + P_vessel / F_ship). Non-vessel templates absorb what they can explain, which is the
point: a broadband rise or a narrow chorus does not count as vessel energy.
"""
import numpy as np
from scipy.optimize import nnls

from common import FREQ, GROUPS

NB = 23                                     # bands used: 31.6 Hz to 5.0 kHz
SHIP = np.array(GROUPS["ship"])


def wh_tol(fc0):
    f = FREQ[:NB]
    sld = 230 - 35.94 * np.log10(f) + 9.17 * np.log10(1 + (f / 340.0) ** 2)
    tol = sld + 10 * np.log10(0.2316 * f) - 10 * np.log10(1 + (fc0 / f) ** 4)
    return 10 ** ((tol - tol.max()) / 10)


def build_templates(hms_pow_median, use_nuisance=True, use_small=True):
    """Returns (names, absolute shapes S (k, NB) or None for floor-relative templates, vessel mask)."""
    names, S, vessel = [], [], []
    for nm, fc in (("ship_lo", 30.0), ("ship_hi", 70.0)):
        names.append(nm); S.append(wh_tol(fc)); vessel.append(True)
    if use_small:
        s = hms_pow_median[:NB] / hms_pow_median[:NB].max()
        names.append("small"); S.append(s); vessel.append(True)
    names.append("ambient"); S.append(None); vessel.append(False)
    if use_nuisance:
        idx = np.arange(NB)
        names.append("high"); S.append(("rel", (FREQ[:NB] >= 1000).astype(float))); vessel.append(False)
        names.append("low"); S.append(("rel", (FREQ[:NB] <= 50.2).astype(float))); vessel.append(False)
        for c in (250.0, 500.0, 1000.0):
            bump = np.exp(-0.5 * ((np.log2(FREQ[:NB] / c)) / 0.5) ** 2)
            names.append(f"chorus_{int(c)}"); S.append(("rel", bump)); vessel.append(False)
    return names, S, np.array(vessel)


def decompose(X, Fb, templates, min_excess_db=3.0):
    """X, Fb: (n, 25) band levels and floors in dB. Returns vSNR (n,) in dB and the fitted coefficients (n, k)."""
    names, S, vessel = templates
    P = 10 ** (X[:, :NB] / 10.0)
    F = 10 ** (Fb[:, :NB] / 10.0)
    y = np.maximum(P / F - 1.0, 0.0)
    n, k = len(X), len(names)
    coef = np.zeros((n, k))
    todo = np.flatnonzero((10 * np.log10(1 + y)).max(axis=1) >= min_excess_db)
    Fship = F[:, SHIP].sum(axis=1)
    vpow = np.zeros(n)
    for i in todo:
        f = F[i]
        A = np.empty((NB, k))
        for j, s in enumerate(S):
            if s is None:
                col = np.ones(NB)
            elif isinstance(s, tuple):
                col = s[1]
            else:
                col = s / f
                col = col / col.max()
            A[:, j] = col / np.linalg.norm(col)
        w, _ = nnls(A, y[i], maxiter=200)
        coef[i] = w
        fit_v = (A[:, vessel] * w[vessel]).sum(axis=1)          # relative units per band
        vpow[i] = (fit_v[SHIP] * f[SHIP]).sum()
    vsnr = 10 * np.log10(1 + vpow / Fship)
    return vsnr, coef
