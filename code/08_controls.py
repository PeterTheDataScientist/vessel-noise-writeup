"""Step 8. Two further checks.
(1) Time-shuffle control: the 50-400 Hz rise is shuffled among the recorded minutes of each day (keeping each day's
    values, destroying their order), the passage filter is re-run, and the share of minutes flagged at the station's
    tuned threshold is recorded. This is the flag rate expected from level fluctuations without passage-shaped order.
(2) Interpolation check: each station's model share is predicted from the other stations by inverse-distance
    weighting (power 2); the absolute errors show whether a gridded map between sites would be supported.
Usage: python 08_controls.py <work_dir> <stations.csv>
Writes work/controls.json
"""
import json
import os
import sys

import numpy as np
import pandas as pd

from detector import detect
from mf import mf_score

KEY = {"1 Richards Bay": "01_Richards_Bay", "2 Durban": "02_Durban", "3 Cape_Recife": "03_Cape_Recife",
       "4 Bird Island": "04_Bird_Island", "5 St Croix Island": "05_St_Croix_Island", "6 Riy_Banks": "06_Riy_Banks",
       "7 St_Francis": "07_St_Francis", "9 Fish Hoek": "09_Fish_Hoek", "10 Sea Point": "10_Sea_Point",
       "13 Saldhana Bay": "13_Saldhana_Bay"}


def haversine(a, b):
    la1, lo1, la2, lo2 = map(np.radians, (a[0], a[1], b[0], b[1]))
    h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(h))


def main():
    work, stations_csv = sys.argv[1], sys.argv[2]
    tune = json.load(open(os.path.join(work, "tune.json")))
    summ = json.load(open(os.path.join(work, "apply_summary.json")))
    rng = np.random.default_rng(5)
    out = {"shuffle": {}, "idw": {}}
    for st in summ:
        a = np.load(os.path.join(work, f"apply_{st}.npz"))
        t, rec, E = a["t"], a["rec"], a["E"].astype(np.float64)
        z = E[:, 1].copy()
        day = t // 86400
        order = np.lexsort((rng.random(len(t)), day, rec))
        # shuffle within (recorder, day): permute values among that day's recorded minutes
        zs = z.copy()
        grp = rec.astype(np.int64) * 100000 + (day - day.min())
        for g in np.unique(grp):
            m = np.flatnonzero(grp == g)
            zs[m] = z[rng.permutation(m)]
        sc, _ = mf_score(t, rec, zs)
        prm = tune["kinds"]["vpi_mf"]["per_station"][st]["params"]
        prm = (prm[0], int(prm[1]), prm[2], prm[3])
        ev, act = detect(t, rec, sc, prm, "vpi_mf")
        out["shuffle"][st] = {"share_shuffled": float(act.mean()), "share_real": summ[st]["kinds"]["vpi_mf"]["share"],
                              "events_shuffled": int(len(ev["start"]))}
        print(st, "real %.3f shuffled %.3f" % (summ[st]["kinds"]["vpi_mf"]["share"], act.mean()), flush=True)
    st = pd.read_csv(stations_csv)
    pos = {KEY[r["site"]]: (r["latitude_candidate"], r["longitude_candidate"]) for _, r in st.iterrows()
           if KEY.get(r["site"]) in summ}
    names = list(pos)
    vals = {k: summ[k]["kinds"]["vpi_mf"]["share"] for k in names}
    errs = []
    for k in names:
        others = [u for u in names if u != k]
        d = np.array([haversine(pos[k], pos[u]) for u in others])
        w = 1 / np.maximum(d, 1.0) ** 2
        pred = float((w * np.array([vals[u] for u in others])).sum() / w.sum())
        out["idw"][k] = {"observed": vals[k], "predicted": pred, "abs_error": abs(pred - vals[k]),
                         "nearest_km": float(d.min())}
        errs.append(abs(pred - vals[k]))
    out["idw_summary"] = {"mean_abs_error": float(np.mean(errs)), "mean_observed": float(np.mean(list(vals.values()))),
                          "relative_error": float(np.mean(errs) / np.mean(list(vals.values())))}
    print("IDW", out["idw_summary"])
    json.dump(out, open(os.path.join(work, "controls.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
