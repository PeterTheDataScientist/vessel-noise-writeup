"""Passage matched filter (the model's temporal stage).

A vessel passing a hydrophone at closest range r and speed v raises the received power roughly as
    g(t) = 1 / (1 + ((t - t0) / tau)^2),  tau = r / v,
so a passage is a bump of known shape. For every minute and every tau in TAUS we fit z(t) = mu + A g(t - t0) by least
squares to the recorded minutes inside t0 +- 4 tau (missing minutes are simply absent, which handles duty-cycled
recorders exactly) and form the score A sqrt(Var_w(g)) / sigma, the signal-to-noise ratio of the fitted bump, where
sigma is a robust (MAD) local noise scale of z over +-12 h. The score of a minute is the largest over tau (positive
bumps only). z is the 50 to 400 Hz level above its slow floor, in dB.
Shape test (added after the failure gallery showed level steps being scored as bumps): at the chosen tau, the mean of
z within t0 +- tau/2 must exceed the means over both flanks, [t0 - 4 tau, t0 - 2 tau] and [t0 + 2 tau, t0 + 4 tau],
by at least SHAPE_DB. A passage rises and falls back; a step does not.
All sums are computed with FFT correlations on a regular one-minute grid.
"""
import numpy as np
from scipy.signal import fftconvolve

TAUS = (2.0, 5.0, 10.0, 20.0)          # minutes
HALF = 4.0                             # template support +- HALF * tau
MIN_OBS = 5
SHAPE_DB = 2.0                         # bump must stand this far above BOTH flanks (rejects steps), fixed a priori


def _corr(x, k):
    return fftconvolve(x, k[::-1], mode="same")


def local_scale(t, z, half_window_h=12):
    hour = t // 3600
    uh, inv = np.unique(hour, return_inverse=True)
    bounds = np.r_[0, np.flatnonzero(np.diff(inv)) + 1, len(inv)]
    med = np.array([np.median(z[bounds[i]:bounds[i + 1]]) for i in range(len(uh))])
    mad = np.array([np.median(np.abs(z[bounds[i]:bounds[i + 1]] - med[i])) for i in range(len(uh))])
    lo = np.searchsorted(uh, uh - half_window_h, "left"); hi = np.searchsorted(uh, uh + half_window_h, "right")
    s = np.array([np.median(mad[lo[i]:hi[i]]) for i in range(len(uh))]) * 1.4826
    return np.maximum(s[inv], 0.25)


def mf_score(t, rec, z):
    """Returns (score, best_tau_minutes) per minute."""
    score = np.full(len(t), -np.inf)
    btau = np.zeros(len(t))
    for r in np.unique(rec):
        m = np.flatnonzero(rec == r)
        tm = t[m]
        idx = np.round((tm - tm[0]) / 60.0).astype(np.int64)
        L = int(idx.max()) + 1
        W = np.zeros(L); Z = np.zeros(L)
        W[idx] = 1.0; Z[idx] = z[m]
        sig = local_scale(tm, z[m])
        best = np.full(len(m), -np.inf); bt = np.zeros(len(m))
        for tau in TAUS:
            h = int(np.ceil(HALF * tau))
            d = np.arange(-h, h + 1, dtype=np.float64)
            g = 1.0 / (1.0 + (d / tau) ** 2)
            one = np.ones_like(g)
            S1 = _corr(W, one)[idx]; Sg = _corr(W, g)[idx]; Sgg = _corr(W, g * g)[idx]
            Sz = _corr(Z, one)[idx]; Sgz = _corr(Z, g)[idx]
            S1 = np.maximum(S1, 1e-9)
            cov = Sgz - Sg * Sz / S1
            var = np.maximum(Sgg - Sg * Sg / S1, 1e-12)
            s = cov / np.sqrt(var) / sig
            s[S1 < MIN_OBS - 0.5] = -np.inf
            s[var < 0.05] = -np.inf
            if SHAPE_DB is not None:
                core = (np.abs(d) <= max(tau / 2.0, 1.0)).astype(float)
                lfl = ((d >= -HALF * tau) & (d <= -2 * tau)).astype(float)
                rfl = ((d >= 2 * tau) & (d <= HALF * tau)).astype(float)
                def mmean(k):
                    num = _corr(Z, k)[idx]; den = _corr(W, k)[idx]
                    out = np.full(len(idx), np.nan)
                    ok = den > 0.5
                    out[ok] = num[ok] / den[ok]
                    return out
                c_m, l_m, r_m = mmean(core), mmean(lfl), mmean(rfl)
                fl = np.fmax(l_m, r_m)                       # an unrecorded flank does not count against
                bad = ~(c_m - fl >= SHAPE_DB)
                bad &= ~(np.isnan(l_m) & np.isnan(r_m) & ~np.isnan(c_m))
                s[bad] = -np.inf
            upd = s > best
            best[upd] = s[upd]; bt[upd] = tau
        score[m] = best; btau[m] = bt
    return score, btau
