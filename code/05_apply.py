"""Step 5. Apply the model, the baseline and the controls to the real (un-injected) minutes of every station with the
leave-one-station-out parameters from 04_tune.py, and summarise with day-block bootstrap intervals.

Outputs: work/apply_<station>.npz (per-minute flags and scores for figures) and work/apply_summary.json.
Usage: python 05_apply.py <work_dir>
"""
import json
import os
import sys

import numpy as np

from common import STATION_FILES, STATION_LABEL
from detector import detect
from mf import mf_score

KINDS_APPLY = ["vpi_mf", "base_energy", "abl_mf_broad", "abl_shipband", "ctrl_mf_high"]
N_BOOT = 1000
RNG = np.random.default_rng(7)


def boot_ci(values_by_unit, weights_by_unit=None):
    """Ratio estimator over resampled units (days or weeks): sum(values)/sum(weights)."""
    v = np.asarray(values_by_unit, float)
    w = np.ones_like(v) if weights_by_unit is None else np.asarray(weights_by_unit, float)
    n = len(v)
    if n < 2:
        return [float("nan"), float("nan")]
    idx = RNG.integers(0, n, (N_BOOT, n))
    est = v[idx].sum(1) / np.maximum(w[idx].sum(1), 1e-12)
    return [float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))]


def summarise(t, rec, act, score_ev, E, Fg_ship, Lship):
    day = t // 86400
    ud, dinv = np.unique(day, return_inverse=True)
    n_day = np.bincount(dinv)
    a_day = np.bincount(dinv, weights=act.astype(float))
    share = float(act.mean())
    ci = boot_ci(a_day, n_day)
    # inferred vessel contribution: ship-band energy above floor inside active minutes, over all ship-band energy,
    # per day; the median over days is reported (a few very loud days dominate a pooled ratio)
    P = 10 ** (Lship / 10.0); F = 10 ** (Fg_ship / 10.0)
    excess = np.maximum(P - F, 0)
    ev_e = np.bincount(dinv, weights=excess * act)
    tot_e = np.bincount(dinv, weights=P)
    contrib_pooled = float(ev_e.sum() / tot_e.sum())
    ratio = ev_e / np.maximum(tot_e, 1e-30)
    contrib = float(np.median(ratio))
    bs = [np.median(RNG.choice(ratio, len(ratio))) for _ in range(N_BOOT)]
    contrib_ci = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    # weekly contrast (weekend minus weekday share), week-block bootstrap
    dow = ((day + 3) % 7)                       # 1970-01-01 was a Thursday: Monday = 0
    week = (day + 3) // 7
    uw, winv = np.unique(week, return_inverse=True)
    we = dow >= 5
    a_we = np.bincount(winv, weights=(act & we).astype(float)); n_we = np.bincount(winv, weights=we.astype(float))
    a_wd = np.bincount(winv, weights=(act & ~we).astype(float)); n_wd = np.bincount(winv, weights=(~we).astype(float))
    diff = float(a_we.sum() / max(n_we.sum(), 1) - a_wd.sum() / max(n_wd.sum(), 1))
    if len(uw) >= 3:
        idx = RNG.integers(0, len(uw), (N_BOOT, len(uw)))
        bd = a_we[idx].sum(1) / np.maximum(n_we[idx].sum(1), 1) - a_wd[idx].sum(1) / np.maximum(n_wd[idx].sum(1), 1)
        diff_ci = [float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5))]
    else:
        diff_ci = [float("nan"), float("nan")]
    by_dow = [float(act[dow == k].mean()) if (dow == k).any() else None for k in range(7)]
    hour = (t % 86400) // 3600
    by_hour = [float(act[hour == h].mean()) if (hour == h).any() else None for h in range(24)]
    return {"share": share, "share_ci": ci, "contrib": contrib, "contrib_ci": contrib_ci,
            "contrib_pooled": contrib_pooled, "contrib_mean_daily": float(np.mean(ratio)),
            "weekend_minus_weekday": diff, "weekend_minus_weekday_ci": diff_ci, "n_weeks": int(len(uw)),
            "by_dow": by_dow, "by_hour": by_hour, "n_events": int(score_ev)}


def main():
    work = sys.argv[1]
    tune = json.load(open(os.path.join(work, "tune.json")))
    out = {}
    for name in STATION_FILES:
        p = os.path.join(work, f"prep_{name}.npz")
        if not os.path.exists(p) or name not in tune["kinds"]["vpi_mf"]["per_station"]:
            continue
        d = np.load(p, allow_pickle=True)
        t, rec = d["t"], d["rec"].astype(np.int64)
        Lg, Fg = d["Lg"].astype(np.float64), d["Fg"].astype(np.float64)
        E = Lg - Fg
        scores = {"vpi_mf": mf_score(t, rec, E[:, 1])[0], "abl_mf_broad": mf_score(t, rec, E[:, 4])[0],
                  "ctrl_mf_high": mf_score(t, rec, E[:, 3])[0], "abl_shipband": E[:, 1], "base_energy": E[:, 4]}
        day = t // 86400
        span_days = (t.max() - t.min()) / 86400.0
        info = {"label": STATION_LABEL[name], "minutes": int(len(t)), "days_with_data": int(len(np.unique(day))),
                "first": str(np.datetime64(int(t.min()), "s")), "last": str(np.datetime64(int(t.max()), "s")),
                "recorders": [str(x) for x in d["rec_names"]],
                "coverage_share_of_span": float(len(t) / max(span_days * 1440, 1)), "kinds": {}}
        flags = {}
        for kd in KINDS_APPLY:
            prm = tune["kinds"][kd]["per_station"][name]["params"]
            prm = (prm[0], int(prm[1]), prm[2], prm[3])
            ev, act = detect(t, rec, scores[kd], prm, kd)
            s = summarise(t, rec, act, len(ev["start"]), E, Fg[:, 1], Lg[:, 1])
            s["params"] = list(prm)
            s["events_per_day"] = float(len(ev["start"]) / max(info["days_with_data"], 1))
            dur = (ev["end"] - ev["start"] + 60) / 60.0
            s["event_minutes_median"] = float(np.median(dur)) if len(dur) else None
            info["kinds"][kd] = s
            flags[kd] = act
            if kd == "vpi_mf":
                np.savez_compressed(os.path.join(work, f"events_{name}.npz"), **{k: v for k, v in ev.items()})
        np.savez_compressed(os.path.join(work, f"apply_{name}.npz"), t=t, rec=rec, E=E.astype(np.float32),
                            score_vpi=scores["vpi_mf"].astype(np.float32),
                            **{f"act_{k}": v for k, v in flags.items()})
        out[name] = info
        k = info["kinds"]
        print(f"{name:20s} share vpi {k['vpi_mf']['share']:.3f} {np.round(k['vpi_mf']['share_ci'],3)} "
              f"base {k['base_energy']['share']:.3f} high {k['ctrl_mf_high']['share']:.3f} | we-wd vpi "
              f"{k['vpi_mf']['weekend_minus_weekday']:+.3f} {np.round(k['vpi_mf']['weekend_minus_weekday_ci'],3)} "
              f"base {k['base_energy']['weekend_minus_weekday']:+.3f} high {k['ctrl_mf_high']['weekend_minus_weekday']:+.3f}"
              f" weeks {k['vpi_mf']['n_weeks']}", flush=True)
    json.dump(out, open(os.path.join(work, "apply_summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
