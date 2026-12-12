"""Shared constants and helpers for the South African vessel-noise write-up.

All inputs are the released station files (one Parquet per station). Levels are third-octave band levels in the
source-export dB convention; they are converted to linear power before any summation or averaging.
"""
import glob
import os

import numpy as np
import pandas as pd

BANDS = ["TOL_31.6", "TOL_39.8", "TOL_50.1", "TOL_63.1", "TOL_79.4", "TOL_100", "TOL_125.9", "TOL_158.5",
         "TOL_199.5", "TOL_251.2", "TOL_316.2", "TOL_398.1", "TOL_501.2", "TOL_631", "TOL_794.3", "TOL_1000",
         "TOL_1258.9", "TOL_1584.9", "TOL_1995.3", "TOL_2511.9", "TOL_3162.3", "TOL_3981.1", "TOL_5011.9",
         "TOL_6309.6", "TOL_7943.3"]
FREQ = np.array([float(b[4:]) for b in BANDS])

# Band groups (indices into BANDS). The 6.3 and 7.9 kHz bands are left out of every group because one recorder
# has a nominal 12 kHz sample rate (README of the release), so those two bands are not trusted everywhere.
GROUPS = {
    "low": [0, 1],                      # 31.6 to 39.8 Hz: swell, flow and strumming
    "ship": list(range(2, 12)),         # 50.1 to 398.1 Hz: where distant ship noise concentrates
    "mid": list(range(12, 18)),         # 501 to 1585 Hz: wind and wave hump, fish choruses
    "high": list(range(18, 23)),        # 1995 to 5012 Hz: breaking waves, rain, snapping shrimp
}
GROUPS["broad"] = GROUPS["low"] + GROUPS["ship"] + GROUPS["mid"] + GROUPS["high"]

STATION_FILES = ["01_Richards_Bay", "02_Durban", "03_Cape_Recife", "04_Bird_Island", "05_St_Croix_Island",
                 "06_Riy_Banks", "07_St_Francis", "09_Fish_Hoek", "10_Sea_Point", "13_Saldhana_Bay"]
STATION_LABEL = {"01_Richards_Bay": "Richards Bay", "02_Durban": "Durban", "03_Cape_Recife": "Cape Recife",
                 "04_Bird_Island": "Bird Island", "05_St_Croix_Island": "St Croix Island", "06_Riy_Banks": "Riy Banks",
                 "07_St_Francis": "St Francis", "09_Fish_Hoek": "Fish Hoek", "10_Sea_Point": "Sea Point",
                 "13_Saldhana_Bay": "Saldanha Bay"}

GAP_S = 90          # a gap longer than this starts a new recording block
DROP_FIRST = 1      # minutes dropped at the start of every block (start-up transient, see 01_prepare.py)
DEPLOY_GAP_S = 7 * 86400   # a gap longer than this (or a recorder change) starts a new deployment segment
TRIM_S = 3 * 3600          # trimmed at both ends of every deployment segment (deployment and recovery noise)


def db_to_pow(L):
    return np.power(10.0, np.asarray(L, dtype=np.float64) / 10.0)


def pow_to_db(P):
    return 10.0 * np.log10(np.maximum(P, 1e-30))


def group_level(Ldb, idx):
    """Energy sum of the bands in idx, returned in dB."""
    return pow_to_db(db_to_pow(Ldb[:, idx]).sum(axis=1))


def load_station(path):
    """Read one station file. Returns a dict of numpy arrays sorted by recorder then time, duplicates removed.
    Keeps every row; validity flags are returned rather than applied."""
    cols = ["site", "recorder", "t", "dur"] + BANDS
    d = pd.read_parquet(path, columns=cols)
    d["t"] = pd.to_datetime(d["t"])
    d = d.sort_values(["recorder", "t"]).drop_duplicates(["recorder", "t"], keep="first").reset_index(drop=True)
    X = d[BANDS].to_numpy(np.float32)
    t = d["t"].to_numpy("datetime64[s]").astype(np.int64)
    rec_names, rec = np.unique(d["recorder"].astype(str).to_numpy(), return_inverse=True)
    valid = (d["dur"].to_numpy() >= 55) & np.isfinite(X).all(axis=1)
    return {"t": t, "X": X, "rec": rec.astype(np.int16), "rec_names": rec_names, "valid": valid,
            "dur": d["dur"].to_numpy(np.float32), "site": str(d["site"].iloc[0])}


def block_position(t, rec):
    """Index of each minute within its recording block (blocks split by recorder change or a gap > GAP_S)."""
    new = np.ones(len(t), bool)
    new[1:] = (np.diff(t) > GAP_S) | (np.diff(rec) != 0)
    blk = np.cumsum(new) - 1
    start = np.flatnonzero(new)
    pos = np.arange(len(t)) - start[blk]
    return blk, pos


def deployment_trim(t, rec):
    """True for minutes within TRIM_S of the start or end of their deployment segment."""
    new = np.ones(len(t), bool)
    new[1:] = (np.diff(t) > DEPLOY_GAP_S) | (np.diff(rec) != 0)
    seg = np.cumsum(new) - 1
    first = np.flatnonzero(new)
    last = np.r_[first[1:] - 1, len(t) - 1]
    s0, e0 = t[first][seg], t[last][seg]
    return (t - s0 < TRIM_S) | (e0 - t < TRIM_S)


def rolling_floor(t, L, q=10.0, half_window_h=12, min_hours=4):
    """Slow ambient floor for one recorder: hourly q-th percentile, then the median of those hourly values within
    +-half_window_h hours. t must be sorted. L is (n, k) in dB. Returns (n, k) floor in dB (NaN where too few hours)."""
    L = np.asarray(L, np.float64)
    if L.ndim == 1:
        L = L[:, None]
    hour = t // 3600
    uh, inv = np.unique(hour, return_inverse=True)
    bounds = np.r_[0, np.flatnonzero(np.diff(inv)) + 1, len(inv)]
    P = np.empty((len(uh), L.shape[1]))
    for i in range(len(uh)):
        P[i] = np.percentile(L[bounds[i]:bounds[i + 1]], q, axis=0)
    lo = np.searchsorted(uh, uh - half_window_h, "left")
    hi = np.searchsorted(uh, uh + half_window_h, "right")
    F = np.full_like(P, np.nan)
    for i in range(len(uh)):
        if hi[i] - lo[i] >= min_hours:
            F[i] = np.median(P[lo[i]:hi[i]], axis=0)
    return F[inv]


def rec_bounds(rec):
    """Arrays are grouped by recorder (sorted by recorder, then time). Returns {recorder: (first index, end index)}
    so that time searches run inside one recorder, where t is monotonic."""
    out = {}
    for r in np.unique(rec):
        idx = np.flatnonzero(rec == r)
        out[int(r)] = (int(idx[0]), int(idx[-1]) + 1)
    return out


def tsearch(t, bounds, r, x, side="left"):
    """searchsorted of x within recorder r's slice of t; returns global indices."""
    a, b = bounds[int(r)]
    return a + np.searchsorted(t[a:b], x, side)


def station_paths(data_dir):
    out = {}
    for s in STATION_FILES:
        p = os.path.join(data_dir, s + ".parquet")
        if os.path.exists(p):
            out[s] = p
    return out
