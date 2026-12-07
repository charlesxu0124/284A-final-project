#!/bin/bash
# Second part of the queue: starts when queue.sh has finished. Still one job at a time.
export PATH=/home/jimmy/robopil/jimmy/miniconda3/envs/pointworld-data/bin:/usr/bin:/bin
export WS_ROOT=/home/jimmy/robopil/jimmy/3dws_final CUDA_VISIBLE_DEVICES=${GPU:-1} MALLOC_ARENA_MAX=2 SIM_ARM=yam SIM_SELFCOLLIDE=auto MUJOCO_GL=egl
W=/home/jimmy/robopil/jimmy/sim_distill; H=$W/hybrid
cd "$(dirname "$0")"
until grep -q "QUEUE DONE" $H/logs/done.log 2>/dev/null; do read -t 60 < <(tail -f /dev/null); done
BASE=$W/runs/fold_yam/dynamics/checkpoints/latest.pth
FT="--init $BASE --ar-schedule 8 --ar-schedule-epochs 20 --num-workers 2"
note() { echo "$1 $(date +%H:%M)" >> $H/logs/done.log; }
train() { n=$1; shift; grep -q "DONE $n " $H/logs/done.log 2>/dev/null || ./run_train.sh $n "$@"; }
score() { n=$1; shift; [ -f $H/eval/$n/summary.json ] || { python evaluate.py --name $n "$@" > $H/logs/eval_$n.log 2>&1; note "EVAL $n"; }; }
python make_videos.py --out $H/videos --tag main --panels sim "3DWS=wm:ft_plain" "3DWS + physics prior=wm:ft_solver" "PGRD-style particles=pt:pgrd" "spring-mass particles=pt:spring" > $H/logs/videos_main.log 2>&1; note "VIDEOS main"
train ft_solver_grip $FT --prior-dir $H/prior/solver --channels occ vel uv four grip
score ft_solver_grip --run $H/runs/ft_solver_grip
train ft_oracle_grip $FT --prior-dir $H/prior/oracle --channels occ vel uv four grip
score ft_oracle_grip --run $H/runs/ft_oracle_grip
note "QUEUE2 DONE"
