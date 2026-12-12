"""Step 7. Figures and tables for the write-up. Every number is read from the outputs of steps 1 to 6.
Usage: python 07_figures.py <work_dir> <fig_dir> <stations.csv> <coast_sa.json>
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize

sys.path.insert(0, os.path.dirname(__file__))
from common import FREQ, STATION_LABEL, rec_bounds, tsearch  # noqa: E402

plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "DejaVu Serif"], "font.size": 8.5,
                     "axes.titlesize": 9, "axes.labelsize": 8.5, "legend.fontsize": 7.5, "xtick.labelsize": 7.5,
                     "ytick.labelsize": 7.5, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 300, "figure.dpi": 150})
W = 5.9                     # text width in inches (A4, 3 cm margins)
OI = {"vpi_mf": "#0072B2", "abl_mf_broad": "#56B4E9", "base_energy": "#D55E00", "abl_shipband": "#E69F00",
      "vpi": "#009E73", "ctrl_mf_high": "#999999", "ctrl_high": "#CC79A7"}
LABEL = {"vpi_mf": "Model: passage filter, 50-400 Hz", "abl_mf_broad": "Passage filter, broadband",
         "base_energy": "Baseline: received energy", "abl_shipband": "50-400 Hz threshold, no time model",
         "vpi": "Spectral templates (no time model)", "ctrl_mf_high": "Passage filter, 2-5 kHz (alternative band)"}


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan, np.nan
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, c - h, c + h


def km_per_deg_lon(lat):
    return 111.32 * np.cos(np.radians(lat))


def _draw_panel(ax, coast, st, s, key, norm, cmap, extent, label_mode, offs=None, scale_km=100, title=None,
                scale_pos=(0.62, 0.07), recall=None, skip_ids=()):
    for seg in coast:
        a = np.array(seg)
        ax.plot(a[:, 0], a[:, 1], color="#444444", lw=0.6)
    for _, r in st.iterrows():
        k = key.get(r["site"])
        if k is None:
            continue
        lon, lat = r["longitude_candidate"], r["latitude_candidate"]
        if not (extent[0] <= lon <= extent[1] and extent[2] <= lat <= extent[3]):
            continue
        sid = r["site"].split()[0]
        if k not in s:
            ax.plot(lon, lat, marker="x", color="k", ms=5)
            ax.annotate(f"{sid} {STATION_LABEL[k]}:\nnot processed", (lon, lat), xytext=(-62, -26),
                        textcoords="offset points", fontsize=6.3)
            continue
        kv = s[k]["kinds"]["vpi_mf"]
        v = kv["share"] * 100
        lo, hi = [x * 100 for x in kv["share_ci"]]
        size = 14 + 4 * np.sqrt(s[k]["days_with_data"])
        if not np.isnan(r.get("latitude_alternative", np.nan)):
            la2, lo2 = r["latitude_alternative"], r["longitude_alternative"]
            ax.plot([lon, lo2], [lat, la2], color="k", lw=0.6, ls=":")
            ax.scatter([lo2], [la2], s=size, facecolor="none", edgecolor="k", lw=0.8, zorder=3)
        ax.scatter([lon], [lat], s=size, color=cmap(norm(v)), edgecolor="k", lw=0.6, zorder=4)
        if label_mode == "id":
            if k not in skip_ids:
                ax.annotate(f"{sid} {STATION_LABEL[k]}", (lon, lat), xytext=(5, 3), textcoords="offset points",
                            fontsize=6.5)
        else:
            o = (offs or {}).get(k, (6, 4))
            rc = ""
            if recall and k in recall:
                h, n = recall[k]
                rc = f"\nrecall {h}/{n}"
            if len(o) == 3:
                xy_t, tc = (o[1], o[2]), "data"
            else:
                xy_t, tc = (o[0], o[1]), "offset points"
            ax.annotate(f"{sid} {STATION_LABEL[k]}: {v:.1f}%{rc}", (lon, lat), xytext=xy_t,
                        textcoords=tc, fontsize=6.3,
                        arrowprops=dict(arrowstyle="-", lw=0.4, color="#666666"))
    ax.set_xlim(extent[0], extent[1]); ax.set_ylim(extent[2], extent[3])
    lat_mid = (extent[2] + extent[3]) / 2
    ax.set_aspect(1 / np.cos(np.radians(lat_mid)))
    x0 = extent[0] + scale_pos[0] * (extent[1] - extent[0]); y0 = extent[2] + scale_pos[1] * (extent[3] - extent[2])
    dlon = scale_km / km_per_deg_lon(y0)
    ax.plot([x0, x0 + dlon], [y0, y0], color="k", lw=2)
    ax.text(x0 + dlon / 2, y0 + 0.025 * (extent[3] - extent[2]), f"{scale_km} km", ha="center", fontsize=6.5)
    ax.set_xlabel("Longitude (degrees E)"); ax.set_ylabel("Latitude (degrees)")
    if title:
        ax.set_title(title, loc="left", fontsize=8)


def fig_map(work, fig, stations_csv, coast_json):
    import pandas as pd
    st = pd.read_csv(stations_csv)
    s = json.load(open(os.path.join(work, "apply_summary.json")))
    coast = json.load(open(coast_json))["segments"]
    key = {"1 Richards Bay": "01_Richards_Bay", "2 Durban": "02_Durban", "3 Cape_Recife": "03_Cape_Recife",
           "4 Bird Island": "04_Bird_Island", "5 St Croix Island": "05_St_Croix_Island", "6 Riy_Banks": "06_Riy_Banks",
           "7 St_Francis": "07_St_Francis", "9 Fish Hoek": "09_Fish_Hoek", "10 Sea Point": "10_Sea_Point",
           "13 Saldhana Bay": "13_Saldhana_Bay"}
    vals = [v["kinds"]["vpi_mf"]["share"] * 100 for v in s.values()]
    norm = Normalize(0, max(vals)); cmap = plt.get_cmap("viridis")
    tune = json.load(open(os.path.join(work, "tune.json")))
    recall = {k: tuple(x["large_6_12"]) for k, x in tune["kinds"]["vpi_mf"]["per_station"].items()}
    f = plt.figure(figsize=(W, 5.6))
    gs = f.add_gridspec(2, 2, height_ratios=[1.0, 1], width_ratios=[1, 1.55], hspace=0.34, wspace=0.28)
    ax = f.add_subplot(gs[0, :])
    _draw_panel(ax, coast, st, s, key, norm, cmap, (16.6, 33.6, -35.3, -27.6), "id", scale_km=200,
                title="(a) Passage-like activity: share of recorded minutes inside model events (%)",
                skip_ids=("03_Cape_Recife", "04_Bird_Island", "05_St_Croix_Island", "06_Riy_Banks", "07_St_Francis",
                          "09_Fish_Hoek", "10_Sea_Point", "13_Saldhana_Bay"))
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = f.colorbar(sm, ax=ax, fraction=0.025, pad=0.01); cb.ax.tick_params(labelsize=7)
    cb.set_label("% of recorded minutes", fontsize=7)
    ax.text(16.8, -27.75, "Marker area grows with days of data; dotted pair = the two unresolved candidate\n"
            "positions of station 13. Relative, uncalibrated, site-level (no interpolation). Recall: held-out\n"
            "large-ship passages at 6 to 12 dB found at that site (detected/observable).", fontsize=6.2, va="top")
    ax.add_patch(plt.Rectangle((17.6, -34.45), 1.3, 1.65, fill=False, lw=0.6, ls="--"))
    ax.add_patch(plt.Rectangle((24.6, -34.35), 2.0, 0.8, fill=False, lw=0.6, ls="--"))
    ax2 = f.add_subplot(gs[1, 0])
    _draw_panel(ax2, coast, st, s, key, norm, cmap, (17.6, 18.9, -34.45, -32.8), "full",
                offs={"13_Saldhana_Bay": (8, 2), "10_Sea_Point": (8, 0), "09_Fish_Hoek": (-64, -30)}, scale_km=25,
                title="(b) West coast and Cape Peninsula", scale_pos=(0.08, 0.55), recall=recall)
    ax3 = f.add_subplot(gs[1, 1])
    _draw_panel(ax3, coast, st, s, key, norm, cmap, (24.6, 26.6, -34.42, -33.45), "full",
                offs={"07_St_Francis": ("data", 24.63, -33.66), "05_St_Croix_Island": ("data", 25.28, -33.56),
                      "06_Riy_Banks": ("data", 26.02, -33.62), "04_Bird_Island": ("data", 26.12, -34.24),
                      "03_Cape_Recife": ("data", 25.12, -34.36)}, scale_km=25,
                title="(c) Cape St Francis and Algoa Bay", scale_pos=(0.02, 0.05), recall=recall)
    f.savefig(os.path.join(fig, "fig4_map.png"), bbox_inches="tight"); plt.close(f)


def fig_injection(work, fig):
    tune = json.load(open(os.path.join(work, "tune.json")))
    oper = json.load(open(os.path.join(work, "operating.json")))
    snrs = np.array(tune["kinds"]["vpi_mf"]["snrs"])
    f = plt.figure(figsize=(W, 3.75))
    gs = f.add_gridspec(2, 2, height_ratios=[1, 1.0], hspace=0.66, wspace=0.12)
    axes = [f.add_subplot(gs[0, 0])]
    axes.append(f.add_subplot(gs[0, 1], sharey=axes[0]))
    kinds = ["vpi_mf", "abl_mf_broad", "base_energy", "abl_shipband", "vpi", "ctrl_mf_high"]
    for ax, cls, ttl in zip(axes, ("large", "small"), ("(a) Large ships, held-out stations",
                                                       "(b) Small vessels, held-out stations")):
        for j, kd in enumerate(kinds):
            rows = tune["kinds"][kd]["pooled_heldout"][cls]
            p = np.array([wilson(a, b) for a, b in rows])
            x = snrs + (j - 2.5) * 0.25
            ls = "--" if kd.startswith("ctrl") else "-"
            ax.errorbar(x, p[:, 0], yerr=[np.clip(p[:, 0] - p[:, 1], 0, 1), np.clip(p[:, 2] - p[:, 0], 0, 1)],
                        color=OI[kd], lw=1.1, ls=ls,
                        marker="o", ms=2.5, capsize=1.5, elinewidth=0.6, label=LABEL[kd])
        ax.set_title(ttl, loc="left", fontsize=8)
        ax.set_xlabel("Injected peak above 50-400 Hz floor (dB)")
        ax.set_xticks(snrs); ax.set_ylim(0, 1.02); ax.grid(alpha=0.25, lw=0.4)
    plt.setp(axes[1].get_yticklabels(), visible=False)
    axes[0].set_ylabel("Share detected")
    ax = f.add_subplot(gs[1, 0])
    for kd in kinds:
        fr = np.array([[p[0], p[1]] for p in oper[kd]])
        ls = "--" if kd.startswith("ctrl") else "-"
        ax.plot(fr[:, 0] * 100, fr[:, 1], ls, color=OI[kd], lw=1.1, marker="o", ms=2)
    ax.axvline(5, color="k", lw=0.5, ls=":")
    ax.text(5.4, 0.9, "declared cap", fontsize=6.2)
    ax.set_xlim(0, 30); ax.set_ylim(0, 1.0); ax.grid(alpha=0.25, lw=0.4)
    ax.set_xlabel("Median background trigger rate (% of un-injected minutes)")
    ax.set_ylabel("Share detected at 9 dB")
    ax.set_title("(c) Trade-off, large ships at 9 dB, all stations", loc="left", fontsize=8)
    lax = f.add_subplot(gs[1, 1]); lax.axis("off")
    h, l = axes[0].get_legend_handles_labels()
    lax.legend(h, l, loc="center left", frameon=False, fontsize=6.8)
    f.savefig(os.path.join(fig, "fig1_injections.png"), bbox_inches="tight"); plt.close(f)


def pick_examples(work):
    """Rule-based gallery over all sites, ranked by the peak 50-400 Hz rise (dB) inside each model event: the
    strongest, the median and the weakest event, plus the event whose peak minute has the largest 2-5 kHz rise
    relative to its 50-400 Hz rise (the most likely non-vessel detection)."""
    rows = []
    s = json.load(open(os.path.join(work, "apply_summary.json")))
    for st in s:
        a = np.load(os.path.join(work, f"apply_{st}.npz"))
        ev = np.load(os.path.join(work, f"events_{st}.npz"))
        t, rec, sc, E = a["t"], a["rec"], a["score_vpi"], a["E"]
        bnd = rec_bounds(rec)
        for s0, e0, r in zip(ev["start"], ev["end"], ev["rec"]):
            i0 = tsearch(t, bnd, r, s0); i1 = tsearch(t, bnd, r, e0, "right")
            m = np.arange(i0, i1)
            if len(m) == 0:
                continue
            j = m[np.argmax(E[m, 1])]
            rows.append((st, int(r), int(s0), int(e0), float(sc[m].max()), float(E[j, 1]), float(E[j, 3]), int(t[j])))
    rows = np.array(rows, dtype=object)
    rise = rows[:, 5].astype(float)
    order = np.argsort(rise)
    strongest = rows[order[-1]]; weakest = rows[order[0]]; median = rows[order[len(order) // 2]]
    hl = rows[:, 6].astype(float) - rows[:, 5].astype(float)
    nonv = rows[np.argmax(hl)]
    return [("Largest 50-400 Hz rise", strongest), ("Median rise", median),
            ("Smallest rise", weakest), ("Largest 2-5 kHz rise relative to 50-400 Hz", nonv)], len(rows)


def fig_gallery(work, fig):
    ex, n_ev = pick_examples(work)
    f = plt.figure(figsize=(W, 6.6))
    gs = f.add_gridspec(8, 1, height_ratios=[1.15, 0.85] * 4, hspace=0.6)
    meta = []
    for k, (title, r) in enumerate(ex):
        st, rc, s0, e0, pk, eship, ehigh, tpk = r
        a = np.load(os.path.join(work, f"apply_{st}.npz"))
        d = np.load(os.path.join(work, f"prep_{st}.npz"), allow_pickle=True)
        t, rec = a["t"], a["rec"]
        half = 3 * 3600
        m = (rec == rc) & (t >= tpk - half) & (t <= tpk + half)
        tt = (t[m] - tpk) / 60.0
        X = d["X"][m]
        ax0 = f.add_subplot(gs[2 * k]); ax1 = f.add_subplot(gs[2 * k + 1], sharex=ax0)
        # spectrogram on a regular grid with gaps left blank
        grid = np.arange(-180, 181)
        img = np.full((len(FREQ), len(grid)), np.nan)
        gi = np.round(tt).astype(int) + 180
        ok = (gi >= 0) & (gi < len(grid))
        img[:, gi[ok]] = X[ok].T
        vmin, vmax = np.nanpercentile(img, 2), np.nanpercentile(img, 99.5)
        pc = ax0.pcolormesh(grid, np.arange(len(FREQ)), img, shading="nearest", cmap="magma", vmin=vmin, vmax=vmax)
        ax0.set_yticks([0, 5, 10, 15, 20, 24]); ax0.set_yticklabels(["32", "100", "316", "1000", "3162", "7943"])
        ax0.set_ylabel("Band (Hz)", fontsize=7)
        cb = f.colorbar(pc, ax=ax0, fraction=0.02, pad=0.01); cb.ax.tick_params(labelsize=6)
        cb.set_label("dB (export)", fontsize=6)
        lab = STATION_LABEL[st]
        when = str(np.datetime64(int(tpk), "s")).replace("T", " ")[:16]
        ax0.set_title(f"({'abcd'[k]}) {title}: {lab}, {when} (export clock), peak rise {eship:.1f} dB, "
                      f"score {pk:.0f}", loc="left", fontsize=7.3)
        plt.setp(ax0.get_xticklabels(), visible=False)
        E = a["E"][m]
        act = a["act_vpi_mf"][m]; base = a["act_base_energy"][m]
        ax1.plot(tt, E[:, 1], ".", ms=1.6, color=OI["vpi_mf"], label="50-400 Hz rise (dB)")
        ax1.plot(tt, E[:, 3], ".", ms=1.2, color="#999999", label="2-5 kHz rise (dB)")
        ax1.plot(tt, a["score_vpi"][m], "-", lw=0.6, color="k", label="passage score")
        y0, y1 = ax1.get_ylim()
        ax1.fill_between(tt, y0, y1, where=act, color=OI["vpi_mf"], alpha=0.15, step="mid", lw=0,
                         label="model passage")
        ax1.fill_between(tt, y0, y0 + 0.08 * (y1 - y0), where=base, color=OI["base_energy"], alpha=0.6,
                         step="mid", lw=0, label="baseline flag")
        ax1.set_ylim(y0, y1)
        ax1.set_xlim(-180, 180)
        ax1.set_ylabel("dB / score", fontsize=7)
        if k == 3:
            ax1.set_xlabel("Minutes from the event peak (blank = not recorded)")
        else:
            plt.setp(ax1.get_xticklabels(), visible=False)
        if k == 0:
            ax1.legend(ncol=5, fontsize=6, frameon=False, loc="upper left", bbox_to_anchor=(0, 1.35),
                       markerscale=3)
        meta.append({"panel": "abcd"[k], "rule": title, "station": st, "peak_time_export": when,
                     "peak_score": pk, "ship_rise_db": eship, "high_rise_db": ehigh})
    f.savefig(os.path.join(fig, "fig2_gallery.png"), bbox_inches="tight"); plt.close(f)
    json.dump({"n_model_events": n_ev, "panels": meta}, open(os.path.join(work, "gallery.json"), "w"), indent=1)


def fig_stcroix(work, fig):
    sc = json.load(open(os.path.join(work, "stcroix.json")))
    f, axes = plt.subplots(1, 2, figsize=(W, 3.0), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    cols = {"URN.StCroix.2022_6509.1.24000": "#0072B2", "URN.BirdIsland.2022_6509.1.24000": "#D55E00",
            "URN_8321_8321.1.12000": "#009E73"}
    labs = {"URN.StCroix.2022_6509.1.24000": "unit StCroix", "URN.BirdIsland.2022_6509.1.24000": "unit BirdIsland",
            "URN_8321_8321.1.12000": "unit 8321 (12 kHz)"}
    import datetime as dt
    for rec, c in cols.items():
        xs, ys = [], []
        for key, v in sc["monthly"].items():
            r, mth = key.split("|")
            if r == rec and v["minutes"] >= 1000:
                xs.append(dt.datetime.strptime(mth, "%Y-%m") + dt.timedelta(days=14)); ys.append(v["ship"])
        o = np.argsort(xs)
        ax.plot(np.array(xs)[o], np.array(ys)[o], "o-", color=c, ms=3, lw=0.8, label=labs[rec])
    ax.axvspan(dt.datetime(2023, 10, 1), dt.datetime(2025, 2, 28), color="#cccccc", alpha=0.5, lw=0)
    ax.text(dt.datetime(2023, 10, 20), ax.get_ylim()[1] - 0.5, "bunkering suspended\n(reported)", fontsize=6.5,
            va="top")
    ax.set_ylabel("Monthly median 50-400 Hz\nlevel (export dB)")
    ax.set_title("(a) St Croix Island, three recorder units", loc="left", fontsize=8)
    ax.legend(fontsize=6.5, frameon=False, loc="lower left")
    ax.tick_params(axis="x", labelrotation=30)
    ax = axes[1]
    names = [("d_ship", "50-400 Hz"), ("d_mid", "0.5-1.6 kHz"), ("d_high", "2-5 kHz")]
    y = 0
    yt, yl = [], []
    short = {"before vs during": "before/during", "during vs after resumption": "during/after",
             "placebo: before vs before": "placebo 2022/23"}
    for case in sc["cases"]:
        c = cols[case["recorder"]]
        for k, nm in names:
            v = case[k]; lo, hi = case[k + "_ci"]
            mk = "s" if case["label"].startswith("placebo") else "o"
            ax.errorbar([v], [y], xerr=[[v - lo], [hi - v]], fmt=mk, color=c, ms=3, capsize=2, lw=0.8,
                        mfc="white" if mk == "s" else c)
            yt.append(y); yl.append(f"{labs[case['recorder']].replace(' (12 kHz)', '')}, {short[case['label']]}: {nm}")
            y += 1
        y += 0.6
    ax.axvline(0, color="k", lw=0.5)
    ax.set_title("(b) Same-unit comparisons", loc="left", fontsize=8)
    ax.set_yticks(yt); ax.set_yticklabels(yl, fontsize=6.0)
    ax.set_xlabel("During minus before\n(dB, 95% interval)")
    ax.invert_yaxis()
    f.tight_layout()
    f.savefig(os.path.join(fig, "fig6_stcroix.png")); plt.close(f)


def fig_spectra_diel(work, fig, hms_median_db=None):
    s = json.load(open(os.path.join(work, "apply_summary.json")))
    f, axes = plt.subplots(1, 2, figsize=(W, 2.6), gridspec_kw={"wspace": 0.3})
    ax = axes[0]
    cm = plt.get_cmap("tab10")
    for i, st in enumerate(s):
        a = np.load(os.path.join(work, f"apply_{st}.npz"))
        d = np.load(os.path.join(work, f"prep_{st}.npz"), allow_pickle=True)
        ev = np.load(os.path.join(work, f"events_{st}.npz"))
        t, rec, sc = a["t"], a["rec"], a["score_vpi"]
        E1 = a["E"][:, 1]
        X, Fb = d["X"].astype(float), d["Fb"].astype(float)
        bnd = rec_bounds(rec)
        peaks = []
        for s0, e0, r in zip(ev["start"], ev["end"], ev["rec"]):
            i0 = tsearch(t, bnd, r, s0); i1 = tsearch(t, bnd, r, e0, "right")
            m = np.arange(i0, i1)
            if len(m):
                peaks.append(m[np.argmax(E1[m])])
        if len(peaks) < 10:
            continue
        ex = 10 * np.log10(np.maximum(10 ** ((X[peaks] - Fb[peaks]) / 10) - 1, 1e-3) + 1)
        ax.plot(np.arange(len(FREQ)), np.median(ex, 0), color=cm(i % 10), lw=0.9,
                label=f"{STATION_LABEL[st]} (n={len(peaks)})")
    ax.set_xticks([0, 5, 10, 15, 20, 24]); ax.set_xticklabels(["32", "100", "316", "1k", "3.2k", "7.9k"])
    ax.set_xlabel("Third-octave band (Hz)"); ax.set_ylabel("Median rise above floor\nat event peak (dB)")
    ax.axvspan(2, 11, color="#0072B2", alpha=0.07, lw=0)
    ax.legend(fontsize=6.0, frameon=False, ncol=1, loc="upper right", handlelength=1.2, labelspacing=0.2)
    ax.set_title("(a) Spectrum at model event peaks", loc="left", fontsize=8)
    ax = axes[1]
    for st, c in (("13_Saldhana_Bay", "#0072B2"), ("09_Fish_Hoek", "#D55E00"), ("05_St_Croix_Island", "#009E73")):
        if st not in s:
            continue
        k = s[st]["kinds"]
        v = np.array([np.nan if x is None else x for x in k["vpi_mf"]["by_hour"]]) * 100
        h = np.array([np.nan if x is None else x for x in k["ctrl_mf_high"]["by_hour"]]) * 100
        v3 = np.nanmean(v.reshape(8, 3), 1); h3 = np.nanmean(h.reshape(8, 3), 1)
        xs = np.arange(8) * 3 + 1
        ax.plot(xs, v3, "-o", color=c, lw=1.1, ms=2.5, label=f"{STATION_LABEL[st]}: model")
        ax.plot(xs, h3, ":", color=c, lw=1.0, label=f"{STATION_LABEL[st]}: 2-5 kHz filter")
    ax.set_xlabel("Hour of day, 3 h bins (export clock)"); ax.set_ylabel("Minutes flagged (%)")
    ax.set_xticks(range(0, 25, 3)); ax.legend(fontsize=6.0, frameon=False, ncol=2, loc="upper center",
                                               bbox_to_anchor=(0.5, 1.0), handlelength=1.6, columnspacing=0.8)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.35)
    ax.set_title("(b) Daily cycle of flagged minutes", loc="left", fontsize=8)
    f.savefig(os.path.join(fig, "fig3_spectra_diel.png"), bbox_inches="tight"); plt.close(f)


def fig_timeline(work, fig):
    """Site by month: share of recorded minutes inside model passages (colour) and recording coverage (size)."""
    import datetime as dt
    s = json.load(open(os.path.join(work, "apply_summary.json")))
    order = sorted(s, key=lambda k: -s[k]["kinds"]["vpi_mf"]["share"])
    vals = [v["kinds"]["vpi_mf"]["share"] * 100 for v in s.values()]
    norm = Normalize(0, max(vals)); cmap = plt.get_cmap("viridis")
    f, ax = plt.subplots(figsize=(W, 2.5))
    for yi, st in enumerate(order):
        a = np.load(os.path.join(work, f"apply_{st}.npz"))
        t = a["t"]; act = a["act_vpi_mf"]
        mon = (t.astype("datetime64[s]").astype("datetime64[M]"))
        um, inv = np.unique(mon, return_inverse=True)
        n = np.bincount(inv); k = np.bincount(inv, weights=act.astype(float))
        xs = [dt.datetime.fromtimestamp(int(m.astype("datetime64[s]").astype(np.int64)), dt.timezone.utc).replace(tzinfo=None) + dt.timedelta(days=14)
              for m in um]
        ax.scatter(xs, np.full(len(xs), yi), s=4 + 30 * np.sqrt(n / 44640.0), c=cmap(norm(100 * k / n)),
                   edgecolor="k", lw=0.25, zorder=3)
    ax.set_yticks(range(len(order))); ax.set_yticklabels([STATION_LABEL[k] for k in order], fontsize=6.8)
    ax.invert_yaxis()
    ax.set_xlabel("Month (export clock)"); ax.grid(axis="x", alpha=0.25, lw=0.4)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = f.colorbar(sm, ax=ax, fraction=0.03, pad=0.01); cb.ax.tick_params(labelsize=6.5)
    cb.set_label("% of recorded minutes", fontsize=6.8)
    f.savefig(os.path.join(fig, "fig5_timeline.png"), bbox_inches="tight"); plt.close(f)


def main():
    work, fig, stations_csv, coast_json = sys.argv[1:5]
    os.makedirs(fig, exist_ok=True)
    fig_map(work, fig, stations_csv, coast_json)
    fig_injection(work, fig)
    fig_gallery(work, fig)
    fig_stcroix(work, fig)
    fig_spectra_diel(work, fig)
    fig_timeline(work, fig)
    print("figures written to", fig)


if __name__ == "__main__":
    main()
