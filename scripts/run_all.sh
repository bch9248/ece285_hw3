#!/usr/bin/env bash
# Full pipeline: (download + preprocess if needed) -> train -> plot -> evaluate (DDIM-100, then optionally DDPM-1000).
# Usage:  nohup bash scripts/run_all.sh > logs/run_all.log 2>&1 &
# Settings (env vars): PY, RUN, STEPS, MAX_HOURS, TRAIN_ARGS, DDPM_EVAL=1 (also run the slow 1000-step eval)
# Resumable: re-running continues training from $RUN/last.pt and skips finished sampling chunks.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
PY=${PY:-python}
RUN=${RUN:-runs/ddpm64}
STEPS=${STEPS:-60000}
DATA=data/histo_64.npy
mkdir -p logs

if [ ! -f "$DATA" ]; then
  RAW=${RAW:-/tmp/$USER/histo}
  bash scripts/download_data.sh "$RAW"
  $PY prepare_data.py --src "$RAW/data/Histopathology" --size 64
fi

if [ -f "$RUN/last.pt" ]; then
  $PY train.py --resume "$RUN/last.pt" --steps "$STEPS" ${MAX_HOURS:+--max_hours $MAX_HOURS}
else
  $PY train.py --data "$DATA" --out "$RUN" --steps "$STEPS" ${MAX_HOURS:+--max_hours $MAX_HOURS} ${TRAIN_ARGS:-}
fi

$PY evaluate.py --ckpt "$RUN/last.pt" --sampler ddim --steps 100 --real_is --real_baseline
if [ -n "${DDPM_EVAL:-}" ]; then
  $PY evaluate.py --ckpt "$RUN/last.pt" --sampler ddpm --real_is
fi
echo "=== done $(date)"
