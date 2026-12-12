"""Step 4. Leave-one-station-out tuning and held-out evaluation on the injected passages.

For every held-out station, each detector variant picks the parameter set (from its grid in 03_inject.py) that gives
the highest recall of large-ship injections at 6 to 12 dB SNR on the OTHER stations, subject to the median background
trigger rate of those other stations being at most BG_CAP. The chosen set is then scored on the held-out station.

Usage: BG_CAP=0.05 TUNE_OUT=tune.json python 04_tune.py <work_dir>
Writes work/tune.json
"""
import importlib
import json
import os
import sys

import numpy as np

inj = importlib.import_module("03_inject")
from detector import KINDS
BG_CAP = float(os.environ.get("BG_CAP", "0.05"))
TUNE_SNR = (6, 9, 12)


def main():
    work = sys.argv[1]
    st = [s for s in inj.STATION_FILES if os.path.exists(os.path.join(work, f"inj_{s}.npz"))]
    D = {s: dict(np.load(os.path.join(work, f"inj_{s}.npz"))) for s in st}
    out = {"bg_cap": BG_CAP, "tune_snr": TUNE_SNR, "stations": st, "kinds": {}}
    for kd in KINDS:
        grid = inj.GRID[kd]
        per = {}
        pooled = {c: {"hit": np.zeros(len(inj.SNRS)), "n": np.zeros(len(inj.SNRS))} for c in (0, 1)}
        pooled_sham = {c: {"hit": np.zeros(len(inj.SNRS)), "n": np.zeros(len(inj.SNRS))} for c in (0, 1)}
        for s in st:
            train = [u for u in st if u != s]
            hits = np.zeros(len(grid)); n = 0
            bgs = []
            for u in train:
                d = D[u]
                sel = d["obs"] & (d["kind"] == 0) & np.isin(d["snr"], TUNE_SNR)
                hits += d[f"hit_{kd}"][:, sel].sum(axis=1); n += sel.sum()
                bgs.append(d[f"bg_{kd}"])
            rec = hits / max(n, 1)
            bgm = np.nanmedian(np.array(bgs), axis=0)
            okb = bgm <= BG_CAP
            g = int(np.argmax(np.where(okb, rec, -1))) if okb.any() else int(np.argmin(bgm))
            d = D[s]
            curve, shamc = {}, {}
            for c in (0, 1):
                row, rows = [], []
                for k, snr in enumerate(inj.SNRS):
                    sel = d["obs"] & (d["kind"] == c) & (d["snr"] == snr)
                    h = d[f"hit_{kd}"][g, sel].sum()
                    hs = d[f"sham_{kd}"][g, sel].sum()
                    row.append([int(h), int(sel.sum())]); rows.append([int(hs), int(sel.sum())])
                    pooled[c]["hit"][k] += h; pooled[c]["n"][k] += sel.sum()
                    pooled_sham[c]["hit"][k] += hs; pooled_sham[c]["n"][k] += sel.sum()
                curve["large" if c == 0 else "small"] = row
                shamc["large" if c == 0 else "small"] = rows
            sel = d["obs"] & (d["kind"] == 0) & np.isin(d["snr"], TUNE_SNR)
            sel_all = d["obs"]
            per[s] = {"params": [float(x) for x in grid[g]], "train_recall": float(rec[g]),
                      "train_bg_median": float(bgm[g]), "heldout_bg": float(d[f"bg_{kd}"][g]), "curve": curve,
                      "sham_curve": shamc,
                      "large_6_12": [int(d[f"hit_{kd}"][g, sel].sum()), int(sel.sum())],
                      "large_6_12_sham": [int(d[f"sham_{kd}"][g, sel].sum()), int(sel.sum())],
                      "all_sham": [int(d[f"sham_{kd}"][g, sel_all].sum()), int(sel_all.sum())]}
        out["kinds"][kd] = {"per_station": per,
                            "pooled_heldout": {("large" if c == 0 else "small"):
                                               [[int(a), int(b)] for a, b in zip(pooled[c]["hit"], pooled[c]["n"])]
                                               for c in (0, 1)},
                            "pooled_sham": {("large" if c == 0 else "small"):
                                            [[int(a), int(b)] for a, b in zip(pooled_sham[c]["hit"], pooled_sham[c]["n"])]
                                            for c in (0, 1)},
                            "snrs": [int(x) for x in inj.SNRS]}
        pl = out["kinds"][kd]["pooled_heldout"]
        print(kd, "large", [round(a / b, 2) if b else None for a, b in pl["large"]],
              "small", [round(a / b, 2) if b else None for a, b in pl["small"]],
              "bg", {s[:6]: round(per[s]["heldout_bg"], 3) for s in st}, flush=True)
    json.dump(out, open(os.path.join(work, os.environ.get("TUNE_OUT", "tune.json")), "w"), indent=1)


if __name__ == "__main__":
    main()
