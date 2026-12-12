"""Step 6. St Croix Island case: did vessel-band levels or detected activity fall while Algoa Bay ship-to-ship
bunkering was suspended (reported from late 2023 to February 2025, irregular resumption during 2025)?

Same-recorder, same-season comparisons only (recorder gain and position are unknown across recorders):
    URN.StCroix   : Aug to Sep 2022 (before) vs Aug to Sep 2024 (during the suspension)
    URN.BirdIsland unit at St Croix: May and Aug 2023 (before) vs Jun and Jul 2024 (during; winter months both)
    URN_8321 unit: May to Jun 2024 (during) vs May to Jun 2025 (after the reported resumption)
    Placebo, URN.StCroix: Jun 2022 vs Jun 2023 (both before), the size of a year-to-year change with no halt
Level differences are medians of daily medians (dB); detector differences are means of daily flagged shares;
day-block bootstrap 95% intervals.
Usage: python 06_stcroix.py <work_dir>
Writes work/stcroix.json
"""
import json
import os
import sys

import numpy as np
import pandas as pd

RNG = np.random.default_rng(11)
CASES = [
    # (unit, months A, months B, label)
    ("URN.StCroix.2022_6509.1.24000", ["2022-08", "2022-09"], ["2024-08", "2024-09"], "before vs during"),
    ("URN.BirdIsland.2022_6509.1.24000", ["2023-05", "2023-08"], ["2024-06", "2024-07"], "before vs during"),
    ("URN_8321_8321.1.12000", ["2024-05", "2024-06"], ["2025-05", "2025-06"], "during vs after resumption"),
    ("URN.StCroix.2022_6509.1.24000", ["2022-06"], ["2023-06"], "placebo: before vs before"),
]


def daily(df, col):
    if col in ("vpi", "base"):
        return df.groupby("day")[col].mean()          # share of the day's minutes flagged
    return df.groupby("day")[col].median()


def diff_ci(a, b, n=2000, stat=np.median):
    a, b = np.asarray(a), np.asarray(b)
    est = stat(b) - stat(a)
    bs = [stat(RNG.choice(b, len(b))) - stat(RNG.choice(a, len(a))) for _ in range(n)]
    return float(est), [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def main():
    work = sys.argv[1]
    d = np.load(os.path.join(work, "prep_05_St_Croix_Island.npz"), allow_pickle=True)
    ap = np.load(os.path.join(work, "apply_05_St_Croix_Island.npz"))
    names = d["rec_names"]
    df = pd.DataFrame({"t": pd.to_datetime(d["t"], unit="s"), "rec": names[d["rec"]],
                       "ship": d["Lg"][:, 1], "mid": d["Lg"][:, 2], "high": d["Lg"][:, 3], "low": d["Lg"][:, 0],
                       "vpi": ap["act_vpi_mf"].astype(float), "base": ap["act_base_energy"].astype(float)})
    df["month"] = df.t.dt.strftime("%Y-%m")
    df["day"] = df.t.dt.floor("D")
    monthly = df.groupby(["rec", "month"]).agg(minutes=("ship", "size"), ship=("ship", "median"),
                                               mid=("mid", "median"), high=("high", "median"),
                                               low=("low", "median"), vpi=("vpi", "mean"), base=("base", "mean"))
    out = {"monthly": {f"{r}|{m}": {k: float(v) for k, v in row.items()} for (r, m), row in monthly.iterrows()},
           "cases": []}
    for rec, before, during, label in CASES:
        a = df[(df.rec == rec) & df.month.isin(before)]
        b = df[(df.rec == rec) & df.month.isin(during)]
        if len(a) == 0 or len(b) == 0:
            continue
        case = {"recorder": rec, "label": label, "before": before, "during": during, "days_before": int(a.day.nunique()),
                "days_during": int(b.day.nunique()), "minutes_before": int(len(a)), "minutes_during": int(len(b))}
        for col in ("low", "ship", "mid", "high", "vpi", "base"):
            est, ci = diff_ci(daily(a, col).values, daily(b, col).values,
                              stat=np.mean if col in ("vpi", "base") else np.median)
            case[f"d_{col}"] = est; case[f"d_{col}_ci"] = ci
        out["cases"].append(case)
        print(rec[:16], before, during, {k: (round(case[f"d_{k}"], 2), np.round(case[f"d_{k}_ci"], 2).tolist())
                                         for k in ("low", "ship", "mid", "high", "vpi")}, flush=True)
    json.dump(out, open(os.path.join(work, "stcroix.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
