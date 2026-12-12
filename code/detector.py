"""Event logic shared by the model and every baseline, ablation and control.

A minute is a candidate when its score reaches `a` dB. Scores:
    vpi_mf         : passage matched-filter SNR on the 50 to 400 Hz rise (mf.py), THE MODEL
    abl_mf_broad   : same matched filter on the broadband 31.6 Hz to 5 kHz rise
    ctrl_mf_high   : same matched filter on the 2 to 5 kHz rise (control)
    vpi            : vessel level above floor from the spectral template decomposition (templates.py)
    abl_nonuisance : same, decomposition with only the vessel and ambient templates
    abl_nopersist  : vpi score, single minutes accepted (no persistence or duration rule)
    abl_shipband   : plain 50 to 400 Hz rise above floor (no spectral model)
    base_energy    : broadband 31.6 Hz to 5 kHz rise above floor (received-energy baseline)
    ctrl_high      : 2 to 5 kHz rise above floor (a control that should not track vessels)
Candidates of one recorder are chained into an event when at most GAP_S apart; an event is kept when it has at least
`m` candidate minutes and lasts between `dmin` and `dmax` seconds. Every recorded minute inside a kept event is active.
"""
import numpy as np

GAP_S = 25 * 60
KINDS = ["vpi_mf", "abl_mf_broad", "ctrl_mf_high", "vpi", "abl_nonuisance", "abl_nopersist", "abl_shipband",
         "base_energy", "ctrl_high"]


def score_of(kind, E, vsnr, vsnr_nn, mfs=None):
    if kind in ("vpi_mf", "abl_mf_broad", "ctrl_mf_high"):
        return mfs[kind]
    if kind in ("vpi", "abl_nopersist"):
        return vsnr
    if kind == "abl_nonuisance":
        return vsnr_nn
    if kind == "abl_shipband":
        return E[:, 1]
    if kind == "base_energy":
        return E[:, 4]
    if kind == "ctrl_high":
        return E[:, 3]
    raise ValueError(kind)


def events(t, rec, cand, m, dmin_s, dmax_s=np.inf, gap_s=GAP_S):
    idx = np.flatnonzero(cand)
    if len(idx) == 0:
        z = np.zeros(0, np.int64)
        return {"start": z, "end": z, "rec": z, "n": z}
    tt, rr = t[idx], rec[idx]
    new = np.ones(len(idx), bool)
    new[1:] = (np.diff(tt) > gap_s) | (np.diff(rr) != 0)
    first = np.flatnonzero(new)
    last = np.r_[first[1:] - 1, len(idx) - 1]
    starts, ends, recs = tt[first], tt[last], rr[first]
    n = last - first + 1
    span = ends - starts + 60
    keep = (n >= m) & (span >= dmin_s) & (span <= dmax_s)
    return {"start": starts[keep], "end": ends[keep], "rec": recs[keep].astype(np.int64), "n": n[keep]}


def active_minutes(t, rec, ev):
    act = np.zeros(len(t), bool)
    for r in np.unique(rec):
        m = rec == r
        e = ev["rec"] == r
        if not e.any():
            continue
        s, en = ev["start"][e], ev["end"][e]
        j = np.searchsorted(s, t[m], "right") - 1
        ok = j >= 0
        a = np.zeros(m.sum(), bool)
        a[ok] = t[m][ok] <= en[j[ok]]
        act[m] = a
    return act


def detect(t, rec, score, params, kind):
    a, m, dmin, dmax = params
    if kind == "abl_nopersist":
        m, dmin, dmax = 1, 60, np.inf
    ev = events(t, rec, score >= a, m, dmin, dmax)
    return ev, active_minutes(t, rec, ev)


def overlaps(ev, rec0, t_lo, t_hi):
    hit = np.zeros(len(t_lo), bool)
    for r in np.unique(rec0):
        q = rec0 == r
        e = ev["rec"] == r
        if not e.any():
            continue
        s, en = ev["start"][e], ev["end"][e]
        j = np.searchsorted(s, t_hi[q], "right") - 1
        ok = j >= 0
        h = np.zeros(q.sum(), bool)
        h[ok] = en[j[ok]] >= t_lo[q][ok]
        hit[q] = h
    return hit
