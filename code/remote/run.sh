#!/usr/bin/env bash
# Run a script inside the network-less CPU container on the data server, data mounted read-only, only <out> writable.
# v5: DeepPrint from /data/dp and NFIQ 2 v2.3.0 scores (ATTRLEAK_NFIQ_CSV) for every run.
# Usage (on the data server, from ~/attrleak/code): remote/run.sh <out_dir> <cpus> <mem> python scripts/<x>.py [args]
set -euo pipefail
OUT="$1"; CPUS="$2"; MEM="$3"; shift 3
mkdir -p "$OUT"
exec docker run --rm --network none --user "$(id -u):$(id -g)" --cpus "$CPUS" --memory "$MEM" --memory-swap "$MEM" \
  -e HOME=/tmp -e PYTHONPATH=/work -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e MKL_NUM_THREADS=1 \
  -v "$HOME/canvec-runs/grip-d2-20261114-170444:/data/grip:ro" \
  -v "$HOME/canvec-runs/ctrlvit-d2-20261115-115345:/data/ctrl:ro" \
  -v "$HOME/attrleak/data/d2_vit:/data/vit:ro" \
  -v "$HOME/attrleak/data/d2_geo:/data/geo:ro" \
  -v "$HOME/attrleak/data/d2_geo2:/data/geo2:ro" \
  -v "$HOME/attrleak/data/d2_dp:/data/dp:ro" \
  -v "$HOME/attrleak/data/d2_r2:/data/r2:ro" \
  -v "$HOME/attrleak/data/nfiq2_v230/nfiq2_v230.csv:/data/nfiq/nfiq2_v230.csv:ro" \
  -e ATTRLEAK_NFIQ_CSV=/data/nfiq/nfiq2_v230.csv \
  -v "$HOME/Datasets/gazi/GRIP-1.0/real/MANIFEST.csv:/data/gripman/MANIFEST.csv:ro" \
  -v "$HOME/Datasets/gazi/GRIP-1.0/real/images:/data/grip_real/images:ro" \
  -v "$PWD:/work:ro" -v "$OUT:/out" -w /work canvec/exp:core "$@"
