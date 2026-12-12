# Passage-shaped vessel signatures in South African third-octave records: code

Research write-up for the French Embassy Underwater Vessel Noise Challenge (Zindi), by Peter Tinashe Mundowa
(Zindi: PeterTheAnalyst). This repository reproduces every number, table and figure in the write-up, which is
included as `paper/Mundowa_vessel_writeup_2026-12-12.pdf`. Challenge page:
https://zindi.africa/competitions/french-embassy-underwater-vessel-noise-challenge

## What it does

| Step | Script | Output (in `work/`) | Used for |
|---|---|---|---|
| 1 | `01_prepare.py` | `prep_<site>.npz`, `prep_summary.json` | Data audit (Table 1): valid minutes, start-up transients, deployment trimming, floors and rises |
| 2 | `02_model.py` | `model_<site>.npz` | Spectral-template score (an ablation) |
| 3 | `03_inject.py` | `inj_<site>.npz` | Controlled passages in real minutes; hits and sham (nothing injected) hits for every setting of every detector |
| 4 | `04_tune.py` | `tune_bg05.json`, `tune_bg10.json` | Leave-one-station-out tuning; held-out and sham scores, pooled and per site (Figure 1, Tables 2 and 3) |
| 5 | `05_apply.py` | `apply_<site>.npz`, `events_<site>.npz`, `apply_summary.json` | Real-record summaries with day-bootstrap intervals (Figures 4 and 5, Table 3) |
| 6 | `06_stcroix.py` | `stcroix.json` | St Croix same-unit comparisons and placebo (Figure 6) |
| 7 | `07_figures.py` | `fig/*.png`, `gallery.json` | All figures; the rule-based gallery (Figure 2) |
| 8 | `08_controls.py` | `controls.json` | Time-shuffle control and interpolation check (Section 4.5) |
| 9 | `09_operating.py` | `operating.json` | Detection against background trigger rate (Figure 1c) |
| 10 | `10_tables.py` | `numbers.json`, `total_sound.json`, `injection_windows.csv` | Every number quoted in the text; per-unit levels; full-sample event summary; the injected windows (station, unit, time, tau, class, level) |

Modules: `common.py` (bands, loading, floors, deployment trimming), `mf.py` (the passage filter, the model),
`detector.py` (event logic shared by the model, baseline, ablations and controls), `templates.py` (spectral
templates).

## Requirements

Python 3.13 (3.10 or later should work) and the packages in `requirements.txt`:

    pip install -r requirements.txt

No GPU is needed. The full run takes about three minutes on two CPU cores for the nine processed sites.

## Data

1. South African measurements (not redistributed here). Unzip `South_African_Real_Acoustics.zip` from the challenge
   Data tab and put the station files and `stations.csv` in one folder, for example:

        data/02_Durban.parquet ... data/13_Saldhana_Bay.parquet, data/stations.csv

   The run processes every station file it finds. `01_Richards_Bay.parquet` was not processed for the PDF; adding
   it to the folder includes it with no code change (it has about one million rows and roughly doubles the run time).
2. HearMyShip small-vessel spectra: `hearmyship/hms_bands_1146.npz` is included. It holds, for each of the 1,146
   closest-point-of-approach recordings, the mean band power in the 25 challenge bands (31.6 Hz to 7.9 kHz), computed
   with 2 s Hann periodogram segments averaged in linear units. Source: A Database of Underwater Radiated Noise from
   Small Vessels in the Coastal Area (Shipton et al. 2025, Scientific Data 12, 289), ScienceDB doi
   10.57760/sciencedb.13099, version 1, licence CC0. Recordings from the public mirror
   https://hearmyship.fer.hr/api/vessels-download?page=all (listing of 22 October 2026). Declared on the challenge
   forum on 4 November 2026. `hms_meta_1146.csv` lists category, speed, length and SHA-256 per recording.
3. Coastline: `code/coast_sa.json` is a clip of the Natural Earth 1:10m coastline (public domain).

No AIS data are used.

## Run

    bash code/run_all.sh <data folder> hearmyship/hms_bands_1146.npz

Outputs go to `work/` and `fig/` next to `code/` (set `WORK` and `FIG` to change). The JSON files in `outputs/`
are the outputs of the run reported in the PDF; compare `work/numbers.json` with `outputs/numbers.json`.

## Determinism

Injection placement, passage parameters and bootstrap resamples use fixed seeds (`03_inject.py`: 20261212 plus the
site index; `05_apply.py`: 7; `06_stcroix.py`: 11; `08_controls.py`: 5). Re-running gives identical outputs.

## Key settings (all in the code)

* Floor: hourly 10th percentile per band and unit, median over +-12 h (at least 4 h).
* Dropped: first minute of every recording block; first and last 3 h of every deployment segment (gap over 7 days or
  unit change); 6.3 and 7.9 kHz bands everywhere.
* Model: passage filter on the 50 to 400 Hz rise, tau in {2, 5, 10, 20} min, support +-4 tau (at least 5 recorded
  minutes), noise scale 1.4826 x MAD over +-12 h, shape test (bump at least 2 dB above both flanks; one flank if the
  other is unrecorded), flags joined across gaps up to 25 min, events longer than the tuned duration limit dropped.
* Tuning: threshold and duration limit (2 h, 4 h or none) chosen per held-out site on the other sites, maximising
  recall of large-ship passages at 6 to 12 dB subject to a median background trigger rate of at most 5% (declared
  before comparisons; 10% reported as a sensitivity check).
* Hit rule: an injected passage counts as detected when an event of the same unit overlaps t0 +- max(tau, 3 min).
  Sham: the same windows scored on the un-injected data (chance rate).

## Licence

Code: MIT (see LICENSE). Data keep their own terms: the South African data are not redistributed; HearMyShip is CC0;
Natural Earth is public domain.
