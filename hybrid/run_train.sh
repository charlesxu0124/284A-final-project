#!/bin/bash
# run_train.sh <run name> <extra train.py arguments...>: one dynamics training run on the fold data (GPU from $CUDA_VISIBLE_DEVICES).
export PATH=/home/jimmy/robopil/jimmy/miniconda3/envs/pointworld-data/bin:/usr/bin:/bin
export WS_ROOT=/home/jimmy/robopil/jimmy/3dws_final
W=/home/jimmy/robopil/jimmy/sim_distill; H=$W/hybrid; R=$W/runs/fold_yam
cd "$(dirname "$0")"
name=$1; shift
mkdir -p $H/runs/$name
python train.py --latent-dir $R/latents/train --val-latent-dir $R/latents/val --grid $W/data/simcloth_fold_yam/grid.json \
  --out-dir $H/runs/$name "$@" > $H/runs/$name/train.log 2>&1
echo "DONE $name $(date +%H:%M)" >> $H/logs/done.log
