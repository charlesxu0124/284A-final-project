#!/bin/bash
# The remaining experiments, reordered (replaces queue.sh + queue2.sh): strictly ONE job at a time on one GPU.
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
[ -f $H/prior/pgrd/meta.json ] || python make_prior_pgrd.py --run $H/particles/pgrd --out $H/prior/pgrd > $H/logs/prior_pgrd.log 2>&1
train ft_pgrd $FT --prior-dir $H/prior/pgrd
score ft_pgrd --run $H/runs/ft_pgrd
train ft_solver_occvel $FT --prior-dir $H/prior/solver --channels occ vel
score ft_solver_occvel --run $H/runs/ft_solver_occvel
train ft_pgrd_occvel $FT --prior-dir $H/prior/pgrd --channels occ vel
score ft_pgrd_occvel --run $H/runs/ft_pgrd_occvel
python shadow_eval.py --names true ft_plain ft_solver ft_pgrd ft_oracle > $H/logs/shadow_eval2.log 2>&1; note "SHADOW eval2"
python make_videos.py --out $H/videos --tag final --panels sim "3DWS=wmt:ft_plain" "3DWS + solver prior=wmt:ft_solver" "3DWS + PGRD prior=wmt:ft_pgrd" "PGRD-style particles=pt:pgrd" "spring-mass particles=pt:spring" > $H/logs/videos_final.log 2>&1; note "VIDEOS final"
particles learned --passes 60
train ft_solver_untuned $FT --prior-dir $H/prior/solver_untuned
score ft_solver_untuned --run $H/runs/ft_solver_untuned
train ft_solver_grip $FT --prior-dir $H/prior/solver --channels occ vel uv four grip
score ft_solver_grip --run $H/runs/ft_solver_grip
train ft_solver_n7 $FT --prior-dir $H/prior/solver_n7
score ft_solver_n7 --run $H/runs/ft_solver_n7
train ft_oracle_grip $FT --prior-dir $H/prior/oracle --channels occ vel uv four grip
score ft_oracle_grip --run $H/runs/ft_oracle_grip
train ft_solver_deep $FT --prior-dir $H/prior/solver --inject deep
score ft_solver_deep --run $H/runs/ft_solver_deep
note "QUEUE3 DONE"
