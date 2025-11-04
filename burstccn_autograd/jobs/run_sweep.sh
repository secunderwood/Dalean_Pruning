#!/usr/bin/env bash
set -euo pipefail

# Resolve this script's directory (works no matter where you run it from)
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SB="$DIR/burstccn_train.sbatch"

EPOCHS=(0 5 10 15 20 25 30 35 40 45 50 55 60 65 70 75 80 85 90 95)

# Common knobs (edit if you like)
PROP=0.1
PW=false
PY=true
PQ=false

for e in "${EPOCHS[@]}"; do
  echo "Submitting PRUNE_EPOCH=$e"
  sbatch --export=ALL,PRUNE_EPOCH="$e",PRUNE_PROP="$PROP",PRUNE_W="$PW",PRUNE_Y="$PY",PRUNE_Q="$PQ",RUN_NAME="epoch$e" "$SB"
done
