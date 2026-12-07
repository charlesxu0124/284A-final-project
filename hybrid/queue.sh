#!/bin/bash
# The experiment queue: strictly ONE job at a time on one GPU (running several at once froze the workstation on 12-06).
# Each step is skipped when its output exists, so the queue can be restarted after an interruption.
export PATH=/home/jimmy/robopil/jimmy/miniconda3/envs/pointworld-data/bin:/usr/bin:/bin
export WS_ROOT=/home/jimmy/robopil/jimmy/3dws_final CUDA_VISIBLE_DEVICES=${GPU:-1} MALLOC_ARENA_MAX=2 SIM_ARM=yam SIM_SELFCOLLIDE=auto MUJOCO_GL=egl
W=/home/jimmy/robopil/jimmy/sim_distill; H=$W/hybrid
cd "$(dirname "$0")"
BASE=$W/runs/fold_yam/dynamics/checkpoints/latest.pth
FT="--init $BASE --ar-schedule 8 --ar-schedule-epochs 20 --num-workers 2"
note() { echo "$1 $(date +%H:%M)" >> $H/logs/done.log; }
train() { n=$1; shift; grep -q "DONE $n " $H/logs/done.log 2>/dev/null || ./run_train.sh $n "$@"; }
score() { n=$1; shift; [ -f $H/eval/$n/summary.json ] || { python evaluate.py --name $n "$@" > $H/logs/eval_$n.log 2>&1; note "EVAL $n"; }; }
particles() { m=$1; shift; [ -f $H/particles/$m/summary.json ] || { python particles.py --mode $m --out $H/particles/$m "$@" > $H/logs/particles_$m.log 2>&1; note "PARTICLES $m"; }
                [ -f $H/eval/particles_$m/summary.json ] || { python evaluate_particles.py --rollout $H/particles/$m --name particles_$m > $H/logs/eval_particles_$m.log 2>&1; note "EVAL particles_$m"; }; }
score plain_80 --ckpt $BASE
score ft_oracle --run $H/runs/ft_oracle
train ft_plain $FT
score ft_plain --run $H/runs/ft_plain
train ft_solver $FT --prior-dir $H/prior/solver
score ft_solver --run $H/runs/ft_solver
particles spring
[ -f $H/videos/hybrid_ep198.mp4 ] || { python make_videos.py --out $H/videos --tag hybrid --panels sim "3DWS=wm:ft_plain" "3DWS + physics prior=wm:ft_solver" "spring-mass particles=pt:spring" > $H/logs/videos_hybrid.log 2>&1; note "VIDEOS hybrid"; }
particles pgrd --passes 60
train ft_solver_deep $FT --prior-dir $H/prior/solver --inject deep
score ft_solver_deep --run $H/runs/ft_solver_deep
train ft_solver_occvel $FT --prior-dir $H/prior/solver --channels occ vel
score ft_solver_occvel --run $H/runs/ft_solver_occvel
particles learned --passes 60
train ft_solver_untuned $FT --prior-dir $H/prior/solver_untuned
score ft_solver_untuned --run $H/runs/ft_solver_untuned
train ft_solver_n7 $FT --prior-dir $H/prior/solver_n7
score ft_solver_n7 --run $H/runs/ft_solver_n7
note "QUEUE DONE"
