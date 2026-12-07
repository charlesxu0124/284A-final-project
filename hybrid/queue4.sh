#!/bin/bash
# After the comparison videos: best combination (PGRD-style cloth hint + gripper hint), then the interrupted deep-injection run.
export PATH=/home/jimmy/robopil/jimmy/miniconda3/envs/pointworld-data/bin:/usr/bin:/bin
export WS_ROOT=/home/jimmy/robopil/jimmy/3dws_final CUDA_VISIBLE_DEVICES=${GPU:-1} MALLOC_ARENA_MAX=2 SIM_ARM=yam SIM_SELFCOLLIDE=auto MUJOCO_GL=egl
W=/home/jimmy/robopil/jimmy/sim_distill; H=$W/hybrid
cd "$(dirname "$0")"
BASE=$W/runs/fold_yam/dynamics/checkpoints/latest.pth
FT="--init $BASE --ar-schedule 8 --ar-schedule-epochs 20 --num-workers 2"
note() { echo "$1 $(date +%H:%M)" >> $H/logs/done.log; }
train() { n=$1; shift; grep -q "DONE $n " $H/logs/done.log 2>/dev/null || ./run_train.sh $n "$@"; }
score() { n=$1; shift; [ -f $H/eval/$n/summary.json ] || { python evaluate.py --name $n "$@" > $H/logs/eval_$n.log 2>&1; note "EVAL $n"; }; }
[ -f $H/videos/all_ep198.mp4 ] || { python make_videos.py --out $H/videos --tag all --width 320 --panels sim "3DWS=wmt:ft_plain" "+ solver cloth hint=wmt:ft_solver" "+ PGRD cloth hint=wmt:ft_pgrd" "+ solver + gripper hint=wmt:ft_solver_grip" "PGRD-style particles=pt:pgrd" "spring-mass particles=pt:spring" "learned-only particles=pt:learned" > $H/logs/videos_all.log 2>&1; note "VIDEOS all"; }
train ft_pgrd_grip $FT --prior-dir $H/prior/pgrd --channels occ vel uv four grip
score ft_pgrd_grip --run $H/runs/ft_pgrd_grip
python shadow_eval.py --names true ft_plain ft_solver ft_pgrd ft_solver_grip ft_pgrd_grip ft_oracle > $H/logs/shadow_eval3.log 2>&1; note "SHADOW eval3"
python make_videos.py --out $H/videos --tag best --panels sim "3DWS=wmt:ft_plain" "3DWS + PGRD cloth + gripper hint=wmt:ft_pgrd_grip" "PGRD-style particles=pt:pgrd" "spring-mass particles=pt:spring" > $H/logs/videos_best.log 2>&1; note "VIDEOS best"
train ft_solver_deep $FT --prior-dir $H/prior/solver --inject deep
score ft_solver_deep --run $H/runs/ft_solver_deep
note "QUEUE4 DONE"
