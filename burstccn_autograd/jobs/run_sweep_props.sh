#!/usr/bin/env bash
set -euo pipefail

SB="/exafs1/well/costa/users/yoz757/burstccn/burstccn_autograd/jobs/burstccn_train.sbatch"
PROPS=(0.0 0.002 0.004 0.006 0.008 0.01 0.012 0.014 0.016 0.018)
EPOCH="${1:-15}"  # optional arg to choose prune epoch

for p in "${PROPS[@]}"; do
  echo "Submitting PRUNE_PROP=$p at PRUNE_EPOCH=$EPOCH"
  sbatch --export=NONE,PRUNE_PROP="$p",PRUNE_EPOCH="$EPOCH",RUN_NAME="prop_$p" "$SB"
done

