#!/usr/bin/env bash
# Copy the v5 aggregate results from the data server into results/*_v5 (run from code/). Job-level JSONL records and
# aggregate summaries only: image-level files (/out/private/, nfiq2_v230.csv, native_meta.csv, embeddings) stay
# on the server.
set -euo pipefail
cd "$(dirname "$0")/../.."
# ATTRLEAK_SERVER: user@host of the data server; ATTRLEAK_SSH: ssh command with options (default: ssh)
SSH="${ATTRLEAK_SSH:-ssh}"
SRV="${ATTRLEAK_SERVER:?set ATTRLEAK_SERVER=user@host of the data server}"
RS=(rsync -az -e "$SSH" --exclude private/ --exclude '*.npy' --exclude '*.csv')
for d in grid_v5 rev_v5 rev2_v5 inlp_v5 budget_v5 mlpg_v5 geo_v5 dporig_v5 c2a_v5 x2_v5 format_v5; do
  mkdir -p "results/$d"
  "${RS[@]}" "$SRV:attrleak/runs/$d/" "results/$d/"
done
mkdir -p results/dp_v5 results/geo2_v5
"${RS[@]}" "$SRV:attrleak/runs/dp_select/dp_selection.json" "$SRV:attrleak/data/d2_dp/dp_extract_summary.json" results/dp_v5/
"${RS[@]}" "$SRV:attrleak/data/d2_geo2/geo2_*summary.json" "$SRV:attrleak/data/sizes/model_sizes.json" results/geo2_v5/
# the geometry aggregation reads all extraction summaries next to the geometry grid
cp results/geo_v1/geo_summary.json results/geo_v5/
cp results/geo2_v5/geo2_geo_summary.json results/geo2_v5/geo2_geo_deepprint_summary.json results/geo_v5/ 2>/dev/null || true
ls results/*_v5 | head -100 >/dev/null
for d in grid_v5 rev_v5 rev2_v5 inlp_v5 budget_v5 mlpg_v5 geo_v5 dporig_v5 c2a_v5 x2_v5; do
  printf '%-10s %4d files\n' "$d" "$(ls results/$d/*.jsonl 2>/dev/null | wc -l)"
done
