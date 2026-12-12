"""Step 2. Run the vessel template decomposition on every real minute of each station (no injections).
Writes work/model_<station>.npz with vsnr (full template set) and vsnr_nn (vessel and ambient templates only).

Usage: python 02_model.py <work_dir> <hms_bands.npz> [station ...]
"""
import os
import sys
import time

import numpy as np

from common import STATION_FILES
from templates import build_templates, decompose


def hms_median(path):
    h = np.load(path, allow_pickle=True)
    return np.median(h["mean"], axis=0)


def main():
    work, hms_path = sys.argv[1], sys.argv[2]
    only = sys.argv[3:]
    hm = hms_median(hms_path)
    T_full = build_templates(hm)
    T_nn = build_templates(hm, use_nuisance=False)
    for name in STATION_FILES:
        if only and name not in only:
            continue
        p = os.path.join(work, f"prep_{name}.npz")
        if not os.path.exists(p):
            continue
        d = np.load(p, allow_pickle=True)
        t0 = time.time()
        X = d["X"].astype(np.float64); Fb = d["Fb"].astype(np.float64)
        vsnr, coef = decompose(X, Fb, T_full)
        vsnr_nn, _ = decompose(X, Fb, T_nn)
        np.savez_compressed(os.path.join(work, f"model_{name}.npz"), vsnr=vsnr.astype(np.float32),
                            vsnr_nn=vsnr_nn.astype(np.float32), coef=coef.astype(np.float32),
                            names=np.array(T_full[0]))
        print(name, "minutes", len(X), "share vSNR>=6 dB %.3f" % (vsnr >= 6).mean(), "%.0fs" % (time.time() - t0),
              flush=True)


if __name__ == "__main__":
    main()
