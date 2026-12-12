#!/bin/bash
# Reproduces every number and figure in the write-up.
# Usage: bash run_all.sh <dir with the released station .parquet files and stations.csv> <hms_bands_1146.npz>
set -euo pipefail
DATA=$(cd "${1:?data dir}" && pwd)
HMS=$(cd "$(dirname "${2:?HearMyShip band file}")" && pwd)/$(basename "$2")
HERE=$(cd "$(dirname "$0")" && pwd)
WORK=${WORK:-$HERE/../work}
FIG=${FIG:-$HERE/../fig}
mkdir -p "$WORK" "$FIG"
cd "$HERE"
python3 01_prepare.py "$DATA" "$WORK"
python3 02_model.py "$WORK" "$HMS"
python3 03_inject.py "$WORK" "$HMS"
BG_CAP=0.05 TUNE_OUT=tune_bg05.json python3 04_tune.py "$WORK"
BG_CAP=0.10 TUNE_OUT=tune_bg10.json python3 04_tune.py "$WORK"
cp "$WORK/tune_bg05.json" "$WORK/tune.json"          # declared operating point
python3 05_apply.py "$WORK"
python3 06_stcroix.py "$WORK"
python3 08_controls.py "$WORK" "$DATA/stations.csv"
python3 09_operating.py "$WORK"
python3 10_tables.py "$WORK"
python3 07_figures.py "$WORK" "$FIG" "$DATA/stations.csv" "$HERE/coast_sa.json"
echo "done: outputs in $WORK, figures in $FIG"
