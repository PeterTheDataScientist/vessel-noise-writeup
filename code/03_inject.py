"""Step 3. Controlled passage injections into the real minutes of each station, then a sweep of the model and every
baseline, ablation and control over its parameter grid. Truth is known only for injected passages. Un-injected
minutes may hold real vessels, so they are never scored as negatives; their flag rate is reported as a background
trigger rate (an upper bound on false alarms).

Injected passages: (a) large ships, Wales and Heitmeyer (2002) mean source spectrum with a random shallow-water
cut-off (25 to 80 Hz) and smooth +-3 dB band jitter; (b) small vessels, a random HearMyShip CPA spectrum (CC0).
Straight-line pass at speed v and closest range r: power ~ r^2 / (r^2 + v^2 (t - t0)^2) with Thorp absorption over
the extra range. Peak 50 to 400 Hz power is set SNR dB above the station's ship-band floor at t0.
Floors are kept from the un-injected data (a 30 minute passage hardly moves a 24 hour 10th percentile).
Hit rule: a passage counts as detected when a kept event of the same recorder overlaps t0 +- max(tau, 3 min).
Sham check: the same windows scored on the un-injected data give the chance rate of a hit from real events alone.

Usage: python 03_inject.py <work_dir> <hms_bands.npz> [station ...]
Writes work/inj_<station>.npz
"""
import os
import sys

import numpy as np

from common import FREQ, GROUPS, STATION_FILES, db_to_pow, group_level, pow_to_db, rec_bounds, tsearch
from detector import KINDS, detect, overlaps, score_of
from mf import mf_score
from templates import build_templates, decompose

A_GRID = (2, 3, 4, 6, 8, 10, 12, 15, 18, 21, 25)
PERSIST = ((2, 180), (3, 300), (5, 600))
DMAX = (7200, 14400, np.inf)
MF_A = (2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40)
GRID = {
    "vpi_mf": [(a, 1, 60, x) for a in MF_A for x in DMAX],
    "abl_mf_broad": [(a, 1, 60, x) for a in MF_A for x in DMAX],
    "ctrl_mf_high": [(a, 1, 60, x) for a in MF_A for x in DMAX],
    "vpi": [(a, m, d, x) for a in A_GRID for (m, d) in PERSIST for x in DMAX],
    "abl_nonuisance": [(a, m, d, x) for a in A_GRID for (m, d) in PERSIST for x in DMAX],
    "abl_nopersist": [(a, 1, 60, np.inf) for a in A_GRID],
    "abl_shipband": [(a, m, d, x) for a in A_GRID for (m, d) in PERSIST for x in DMAX],
    "base_energy": [(a, m, d, np.inf) for a in A_GRID for (m, d) in PERSIST],
    "ctrl_high": [(a, m, d, np.inf) for a in A_GRID for (m, d) in PERSIST],
}
SNRS = np.array([-3, 0, 3, 6, 9, 12, 15, 20])
SPACING_S = 6 * 3600
BACKGROUND_S = 150 * 60
NAMES = ["low", "ship", "mid", "high", "broad"]


def thorp_db_per_km(f_hz):
    f2 = (f_hz / 1000.0) ** 2
    return 0.11 * f2 / (1 + f2) + 44 * f2 / (4100 + f2) + 2.75e-4 * f2 + 0.003


def smooth_jitter(rng, sd=3.0):
    z = rng.normal(0, 1, len(FREQ) + 8)
    k = np.exp(-0.5 * (np.arange(-4, 5) / 1.5) ** 2)
    j = np.convolve(z, k / k.sum(), "valid")[: len(FREQ)]
    return sd * (j - j.mean()) / (j.std() + 1e-9)


def large_ship_db(rng):
    f = FREQ
    sld = 230 - 35.94 * np.log10(f) + 9.17 * np.log10(1 + (f / 340.0) ** 2)
    tol = sld + 10 * np.log10(0.2316 * f)
    fc0 = rng.uniform(25, 80)
    return tol - 10 * np.log10(1 + (fc0 / f) ** 4) + smooth_jitter(rng)


def place_centres(t, rng, max_n):
    order = rng.permutation(len(t))
    chosen, taken = [], np.zeros(0, np.int64)
    for i in order:
        c = t[i]
        k = np.searchsorted(taken, c)
        if (k > 0 and c - taken[k - 1] < SPACING_S) or (k < len(taken) and taken[k] - c < SPACING_S):
            continue
        taken = np.insert(taken, k, c)
        chosen.append(i)
        if len(chosen) >= max_n:
            break
    return np.array(sorted(chosen, key=lambda i: t[i]), np.int64)


def run_station(name, work, hms_db, T_full, T_nn, seed=20261212, max_n=400):
    d = np.load(os.path.join(work, f"prep_{name}.npz"), allow_pickle=True)
    mdl = np.load(os.path.join(work, f"model_{name}.npz"))
    t, rec = d["t"], d["rec"].astype(np.int64)
    X, Fg, Fb = d["X"].astype(np.float64), d["Fg"].astype(np.float64), d["Fb"].astype(np.float64)
    E = d["Lg"].astype(np.float64) - Fg
    vsnr, vsnr_nn = mdl["vsnr"].astype(np.float64), mdl["vsnr_nn"].astype(np.float64)
    E0, vsnr0, vsnr_nn0 = E.copy(), vsnr.copy(), vsnr_nn.copy()      # un-injected copies for the sham (chance) check
    bounds = rec_bounds(rec)
    rng = np.random.default_rng(seed + STATION_FILES.index(name))
    ci = place_centres(t, rng, max_n)
    k = len(ci)
    kind = rng.integers(0, 2, k)
    r_cpa = np.exp(rng.uniform(np.log(500), np.log(5000), k))
    v = rng.uniform(3, 7, k)
    tau = r_cpa / v
    snr = rng.choice(SNRS, k)
    t0 = t[ci] + rng.uniform(-30, 30, k)
    rec0 = rec[ci]
    alpha = thorp_db_per_km(FREQ)
    ship_idx = GROUPS["ship"]
    touched = []
    P = db_to_pow(X)
    for i in range(k):
        shape = large_ship_db(rng) if kind[i] == 0 else hms_db[rng.integers(len(hms_db))]
        p = db_to_pow(shape - shape.max())
        p = p / p[ship_idx].sum()
        peak = db_to_pow(Fg[ci[i], 1]) * 10 ** (snr[i] / 10.0)
        lo = tsearch(t, bounds, rec0[i], t0[i] - 4 * tau[i] - 180, "left")
        hi = tsearch(t, bounds, rec0[i], t0[i] + 4 * tau[i] + 180, "right")
        sl = np.arange(lo, hi)
        if len(sl) == 0:
            continue
        dt = (t[sl] - t0[i]).astype(np.float64)
        rr = np.sqrt(r_cpa[i] ** 2 + (v[i] * dt) ** 2)
        g = (r_cpa[i] / rr) ** 2
        absorb = 10 ** (-(alpha[None, :] * (rr[:, None] - r_cpa[i]) / 1000.0) / 10.0)
        P[sl] += peak * g[:, None] * p[None, :] * absorb
        touched.append(sl)
    tch = np.unique(np.concatenate(touched)) if touched else np.zeros(0, np.int64)
    Xi = pow_to_db(P[tch])
    Lg = np.stack([group_level(Xi, GROUPS[g]) for g in NAMES], axis=1)
    E[tch] = Lg - Fg[tch]
    vsnr[tch], _ = decompose(Xi, Fb[tch], T_full)
    vsnr_nn[tch], _ = decompose(Xi, Fb[tch], T_nn)
    half = np.maximum(tau, 180.0)
    obs = np.zeros(k, bool)
    for i in range(k):
        lo = tsearch(t, bounds, rec0[i], t0[i] - half[i]); hi = tsearch(t, bounds, rec0[i], t0[i] + half[i], "right")
        obs[i] = (hi - lo) >= 3
    ts = np.sort(t0)
    j = np.searchsorted(ts, t)
    dl = np.abs(t - ts[np.clip(j - 1, 0, k - 1)]); dr = np.abs(ts[np.clip(j, 0, k - 1)] - t)
    bg = np.minimum(dl, dr) > BACKGROUND_S
    out = {"t0": t0, "tau": tau, "snr": snr, "kind": kind, "rec0": rec0, "obs": obs, "n_bg": int(bg.sum())}
    mfs = {"vpi_mf": mf_score(t, rec, E[:, 1])[0], "abl_mf_broad": mf_score(t, rec, E[:, 4])[0],
           "ctrl_mf_high": mf_score(t, rec, E[:, 3])[0]}
    mfs0 = {"vpi_mf": mf_score(t, rec, E0[:, 1])[0], "abl_mf_broad": mf_score(t, rec, E0[:, 4])[0],
            "ctrl_mf_high": mf_score(t, rec, E0[:, 3])[0]}
    for kd in KINDS:
        sc = score_of(kd, E, vsnr, vsnr_nn, mfs)
        sc0 = score_of(kd, E0, vsnr0, vsnr_nn0, mfs0)
        grid = GRID[kd]
        hit = np.zeros((len(grid), k), bool)
        sham = np.zeros((len(grid), k), bool)
        bgr = np.zeros(len(grid))
        for gi, prm in enumerate(grid):
            ev, act = detect(t, rec, sc, prm, kd)
            hit[gi] = overlaps(ev, rec0, t0 - half, t0 + half)
            bgr[gi] = act[bg].mean() if bg.any() else np.nan
            ev0, _ = detect(t, rec, sc0, prm, kd)                   # same windows, nothing injected: chance hits
            sham[gi] = overlaps(ev0, rec0, t0 - half, t0 + half)
        out[f"hit_{kd}"] = hit
        out[f"sham_{kd}"] = sham
        out[f"bg_{kd}"] = bgr
    np.savez_compressed(os.path.join(work, f"inj_{name}.npz"), **out)
    print(name, "injections", k, "observable", int(obs.sum()), "background minutes", int(bg.sum()), flush=True)


def main():
    work, hms_path = sys.argv[1], sys.argv[2]
    h = np.load(hms_path, allow_pickle=True)
    hms_db = pow_to_db(h["mean"])
    hm = np.median(h["mean"], axis=0)
    T_full, T_nn = build_templates(hm), build_templates(hm, use_nuisance=False)
    only = sys.argv[3:]
    for name in STATION_FILES:
        if only and name not in only:
            continue
        if os.path.exists(os.path.join(work, f"model_{name}.npz")):
            run_station(name, work, hms_db, T_full, T_nn)


if __name__ == "__main__":
    main()
