"""Step 1. Per station: keep valid minutes, drop block-start transients and the first and last 3 hours of every
deployment segment (deployment and recovery noise), compute band-group levels, slow floors and excess levels. Writes work/prep_<station>.npz and work/prep_summary.json.

Usage: python 01_prepare.py <data_dir> <work_dir> [station ...]
"""
import json
import os
import sys

import numpy as np

from common import (BANDS, GROUPS, DROP_FIRST, block_position, deployment_trim, group_level, load_station,
                    rolling_floor, station_paths)


def prepare(path, name, work):
    d = load_station(path)
    t, X, rec, valid = d["t"], d["X"], d["rec"], d["valid"]
    n_rows = len(t)
    t, X, rec = t[valid], X[valid], rec[valid]
    blk, pos = block_position(t, rec)

    # Transient diagnostic: broadband excess by position in block, floors from minutes at position >= 2
    Lb = group_level(X, GROUPS["broad"])
    diag = {}
    keep2 = pos >= 2
    Fb = np.full(len(t), np.nan)
    for r in np.unique(rec):
        m = rec == r
        mm = m & keep2
        if mm.sum() < 300:
            continue
        f = rolling_floor(t[mm], Lb[mm])[:, 0]
        # map each minute to the floor of the nearest kept minute in time
        idx = np.searchsorted(t[mm], t[m]).clip(0, mm.sum() - 1)
        Fb[m] = f[idx]
    for p in range(5):
        sel = (pos == p) & np.isfinite(Fb)
        diag[f"pos{p}"] = float(np.median(Lb[sel] - Fb[sel])) if sel.sum() > 20 else None
    sel = (pos >= 5) & np.isfinite(Fb)
    diag["pos5plus"] = float(np.median(Lb[sel] - Fb[sel])) if sel.sum() > 20 else None
    diag["n_blocks"] = int(blk.max() + 1) if len(blk) else 0

    trim = deployment_trim(t, rec)
    keep = (pos >= DROP_FIRST) & ~trim
    diag["trimmed_deployment_ends"] = int(trim.sum())
    t, X, rec, pos, blk = t[keep], X[keep], rec[keep], pos[keep], blk[keep]

    names = ["low", "ship", "mid", "high", "broad"]
    Lg = np.stack([group_level(X, GROUPS[g]) for g in names], axis=1)
    Fg = np.full_like(Lg, np.nan)
    Fbands = np.full(X.shape, np.nan, np.float32)
    for r in np.unique(rec):
        m = rec == r
        if m.sum() < 300:
            continue
        Fg[m] = rolling_floor(t[m], Lg[m])
        Fbands[m] = rolling_floor(t[m], X[m])
    ok = np.isfinite(Fg).all(axis=1)
    out = os.path.join(work, f"prep_{name}.npz")
    np.savez_compressed(out, t=t[ok], X=X[ok], rec=rec[ok], pos=pos[ok], blk=blk[ok], Lg=Lg[ok].astype(np.float32),
                        Fg=Fg[ok].astype(np.float32), Fb=Fbands[ok], rec_names=d["rec_names"], groups=np.array(names),
                        site=d["site"])
    info = {"rows": n_rows, "valid": int(valid.sum()), "kept": int(ok.sum()), "transient": diag,
            "recorders": {str(d["rec_names"][r]): int((rec[ok] == r).sum()) for r in np.unique(rec[ok])},
            "first": str(np.datetime64(int(t[ok].min()), "s")) if ok.any() else None,
            "last": str(np.datetime64(int(t[ok].max()), "s")) if ok.any() else None}
    print(name, json.dumps(info), flush=True)
    return info


def main():
    data_dir, work = sys.argv[1], sys.argv[2]
    os.makedirs(work, exist_ok=True)
    paths = station_paths(data_dir)
    only = sys.argv[3:]
    summ_path = os.path.join(work, "prep_summary.json")
    summ = json.load(open(summ_path)) if os.path.exists(summ_path) else {}
    for name, p in paths.items():
        if only and name not in only:
            continue
        summ[name] = prepare(p, name, work)
        json.dump(summ, open(summ_path, "w"), indent=1)


if __name__ == "__main__":
    main()
