"""Step 10. Collects the numbers quoted in the write-up into work/numbers.json (one place to check every figure),
computes the per-unit total levels, the full-sample summary of model events, per-site held-out recall against the
sham (chance) rate, a common-threshold version of the site shares, and exports the injected passage windows.
Usage: python 10_tables.py <work_dir>
Writes work/numbers.json, work/total_sound.json, work/injection_windows.csv
"""
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from common import STATION_FILES, rec_bounds, tsearch  # noqa: E402
from detector import detect  # noqa: E402
from mf import mf_score  # noqa: E402


def iqr(x):
    x = np.asarray(x, float)
    return [float(np.percentile(x, 25)), float(np.median(x)), float(np.percentile(x, 75))] if len(x) else None


def main():
    work = sys.argv[1]
    J = lambda f: json.load(open(os.path.join(work, f)))
    P, T5, T10, A, C, S = J("prep_summary.json"), J("tune_bg05.json"), J("tune_bg10.json"), J("apply_summary.json"), \
        J("controls.json"), J("stcroix.json")
    out = {"prep": P, "heldout": {}, "apply": {}, "controls": C, "stcroix": S["cases"]}
    for cap, T in (("cap05", T5), ("cap10", T10)):
        out["heldout"][cap] = {}
        for kd, v in T["kinds"].items():
            ps = v["per_station"]
            out["heldout"][cap][kd] = {
                "large": v["pooled_heldout"]["large"], "small": v["pooled_heldout"]["small"],
                "sham_large": v["pooled_sham"]["large"], "sham_small": v["pooled_sham"]["small"],
                "snrs": v["snrs"], "median_heldout_bg": float(np.median([x["heldout_bg"] for x in ps.values()])),
                "per_site": {k: {"params": x["params"], "heldout_bg": x["heldout_bg"], "large_6_12": x["large_6_12"],
                                 "large_6_12_sham": x["large_6_12_sham"], "all_sham": x["all_sham"]}
                             for k, x in ps.items()}}
    # per-unit total levels and the same-period unit offset at St Croix
    tot = {}
    for st in A:
        d = np.load(os.path.join(work, f"prep_{st}.npz"), allow_pickle=True)
        rec, names, Lg, t = d["rec"], d["rec_names"], d["Lg"], d["t"]
        tot[st] = [{"unit": str(names[r]), "minutes": int((rec == r).sum()),
                    "median_broadband_db": float(np.median(Lg[rec == r, 4])),
                    "median_vessel_band_db": float(np.median(Lg[rec == r, 1]))} for r in np.unique(rec)]
        if st == "05_St_Croix_Island":
            ri = {str(n): i for i, n in enumerate(names)}
            a = ri.get("URN.StCroix.2022_6509.1.24000"); b = ri.get("URN_8321_8321.1.12000")
            if a is not None and b is not None:
                ta, tb = t[rec == a], t[rec == b]
                lo, hi = max(ta.min(), tb.min()), min(ta.max(), tb.max())
                ma = (rec == a) & (t >= lo) & (t <= hi); mb = (rec == b) & (t >= lo) & (t <= hi)
                out["stcroix_unit_offset_same_period"] = {
                    "from": str(np.datetime64(int(lo), "s")), "to": str(np.datetime64(int(hi), "s")),
                    "minutes_StCroix_unit": int(ma.sum()), "minutes_8321": int(mb.sum()),
                    "median_broadband_StCroix_unit": float(np.median(Lg[ma, 4])),
                    "median_broadband_8321": float(np.median(Lg[mb, 4]))}
    json.dump(tot, open(os.path.join(work, "total_sound.json"), "w"), indent=1)
    out["total_sound"] = tot
    # full-sample summary of model events and common-threshold shares
    ev_rows = []
    common = {}
    for st in A:
        a = np.load(os.path.join(work, f"apply_{st}.npz"))
        ev = np.load(os.path.join(work, f"events_{st}.npz"))
        t, rec, E = a["t"], a["rec"], a["E"].astype(float)
        bnd = rec_bounds(rec)
        sc, bt = mf_score(t, rec, E[:, 1])
        for s0, e0, r in zip(ev["start"], ev["end"], ev["rec"]):
            i0 = tsearch(t, bnd, r, s0); i1 = tsearch(t, bnd, r, e0, "right")
            m = np.arange(i0, i1)
            if len(m) == 0:
                continue
            j = m[np.argmax(E[m, 1])]
            js = m[np.argmax(sc[m])]
            ev_rows.append((st, float(E[j, 1]), float(E[j, 3]), float((e0 - s0 + 60) / 60.0), float(bt[js])))
        prm = A[st]["kinds"]["vpi_mf"]["params"]
        common[st] = {}
        for thr in (12.0, 15.0):
            _, act = detect(t, rec, sc, (thr, 1, 60, prm[3]), "vpi_mf")
            common[st][str(int(thr))] = float(act.mean())
    rise = np.array([r[1] for r in ev_rows]); high = np.array([r[2] for r in ev_rows])
    dur = np.array([r[3] for r in ev_rows]); tau = np.array([r[4] for r in ev_rows])
    out["events_full_sample"] = {
        "n": int(len(ev_rows)), "per_site": {st: int(sum(1 for r in ev_rows if r[0] == st)) for st in A},
        "peak_rise_db_q25_med_q75": iqr(rise), "share_peak_below_floor": float((rise < 0).mean()),
        "share_high_rise_ge_vessel_rise": float((high >= rise).mean()),
        "duration_min_q25_med_q75": iqr(dur),
        "best_tau_shares": {str(int(k)): float((tau == k).mean()) for k in (2, 5, 10, 20)}}
    out["common_threshold_share"] = common
    for st, v in A.items():
        k = v["kinds"]
        out["apply"][st] = {"minutes": v["minutes"], "days": v["days_with_data"], "first": v["first"], "last": v["last"],
                            "model": {f: k["vpi_mf"][f] for f in ("share", "share_ci", "events_per_day", "n_events",
                                                                    "contrib", "contrib_ci", "contrib_pooled",
                                                                    "weekend_minus_weekday", "weekend_minus_weekday_ci",
                                                                    "event_minutes_median", "params", "n_weeks")},
                            "baseline": {f: k["base_energy"][f] for f in ("share", "share_ci", "params",
                                                                           "weekend_minus_weekday",
                                                                           "weekend_minus_weekday_ci")},
                            "high_filter": {f: k["ctrl_mf_high"][f] for f in ("share", "share_ci",
                                                                               "weekend_minus_weekday",
                                                                               "weekend_minus_weekday_ci")},
                            "broadband_filter_weekend": [k["abl_mf_broad"]["weekend_minus_weekday"],
                                                         k["abl_mf_broad"]["weekend_minus_weekday_ci"]],
                            "shipband_threshold_weekend": [k["abl_shipband"]["weekend_minus_weekday"],
                                                           k["abl_shipband"]["weekend_minus_weekday_ci"]]}
    json.dump(out, open(os.path.join(work, "numbers.json"), "w"), indent=1)
    # injected passage windows (declared windows of the held-out evaluation)
    with open(os.path.join(work, "injection_windows.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["station", "recorder", "t0_export_clock", "tau_min", "class", "peak_db_above_floor", "observable"])
        for st in STATION_FILES:
            p = os.path.join(work, f"inj_{st}.npz")
            if not os.path.exists(p):
                continue
            d = np.load(p)
            names = np.load(os.path.join(work, f"prep_{st}.npz"), allow_pickle=True)["rec_names"]
            for i in range(len(d["t0"])):
                w.writerow([st, str(names[int(d["rec0"][i])]), str(np.datetime64(int(round(d["t0"][i])), "s")),
                            round(float(d["tau"][i]) / 60.0, 2), "large" if d["kind"][i] == 0 else "small",
                            int(d["snr"][i]), bool(d["obs"][i])])
    print("numbers.json, total_sound.json and injection_windows.csv written")


if __name__ == "__main__":
    main()
