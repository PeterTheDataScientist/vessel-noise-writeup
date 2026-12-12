"""Step 9. Operating curves: for every parameter set of every detector, the share of 9 dB injected passages detected
(pooled over all stations, in-sample) against the median background trigger rate across stations. Only the
upper-left frontier is kept. Illustrates the trade-off behind the declared 5% operating cap.
Usage: python 09_operating.py <work_dir>
Writes work/operating.json
"""
import importlib
import json
import os
import sys

import numpy as np

inj = importlib.import_module("03_inject")


def main():
    work = sys.argv[1]
    st = [s for s in inj.STATION_FILES if os.path.exists(os.path.join(work, f"inj_{s}.npz"))]
    D = {s: dict(np.load(os.path.join(work, f"inj_{s}.npz"))) for s in st}
    out = {}
    for kd in ["vpi_mf", "abl_mf_broad", "base_energy", "abl_shipband", "vpi", "ctrl_mf_high"]:
        grid = inj.GRID[kd]
        pts = []
        for g in range(len(grid)):
            h = n = hs = ns = 0
            bgs = []
            for s in st:
                d = D[s]
                sel = d["obs"] & (d["kind"] == 0) & (d["snr"] == 9)
                h += d[f"hit_{kd}"][g, sel].sum(); n += sel.sum()
                sel2 = d["obs"] & (d["kind"] == 1) & (d["snr"] == 9)
                hs += d[f"hit_{kd}"][g, sel2].sum(); ns += sel2.sum()
                bgs.append(d[f"bg_{kd}"][g])
            pts.append((float(np.median(bgs)), float(h / n), float(hs / ns), [float(x) for x in grid[g]]))
        pts.sort(key=lambda p: (p[0], -p[1]))
        front, best = [], -1.0
        for p in pts:
            if p[1] > best:
                front.append(p); best = p[1]
        out[kd] = front
        print(kd, [(round(p[0], 3), round(p[1], 2)) for p in front[:8]], flush=True)
    json.dump(out, open(os.path.join(work, "operating.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
