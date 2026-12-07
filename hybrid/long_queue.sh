#!/bin/bash
# Longer episodes (3x the trained length): render, latents, particle rollouts and prior, world-model rollouts, scores, videos.
export PATH=/home/jimmy/robopil/jimmy/miniconda3/envs/pointworld-data/bin:/usr/bin:/bin
export WS_ROOT=/home/jimmy/robopil/jimmy/3dws_final CUDA_VISIBLE_DEVICES=${GPU:-1} MUJOCO_EGL_DEVICE_ID=${GPU:-1} MALLOC_ARENA_MAX=2 SIM_ARM=yam SIM_SELFCOLLIDE=auto MUJOCO_GL=egl
export HYBRID_SET=long
W=/home/jimmy/robopil/jimmy/sim_distill; H=$W/hybrid; L=$H/long; D=$W/data/simcloth_fold_yam_long; R=$W/runs/fold_yam
cd "$(dirname "$0")"
mkdir -p $L/logs
note() { echo "$1 $(date +%H:%M)" >> $L/logs/done.log; }
score() { n=$1; shift; [ -f $L/eval/$n/summary.json ] || { python evaluate.py --name $n --chunk 2 "$@" > $L/logs/eval_$n.log 2>&1; note "EVAL $n"; }; }
python long_episodes.py --out $D --render-workers 1 > $L/logs/render.log 2>&1; note "RENDER"
[ -f $L/latents/.done ] || { (cd $WS_ROOT && python scripts/export_latents.py --vae-ckpt $R/vae/checkpoints/latest.pth --packed-dir $D/packed --out-dir $L/latents) > $L/logs/latents.log 2>&1 && touch $L/latents/.done; note "LATENTS"; }
[ -d $L/gt ] || { python extract_gt.py --states $D/states --out $L/gt > $L/logs/gt.log 2>&1; note "GT"; }
[ -d $L/prior/pgrd ] || { python rollout_particles.py --gt $L/gt --out $L > $L/logs/particles.log 2>&1; note "PARTICLES"; }
score autoencoder --source gt
score ft_plain --run $H/runs/ft_plain
score ft_pgrd_grip --run $H/runs/ft_pgrd_grip --prior-dir $L/prior/pgrd
score plain_80 --ckpt $R/dynamics/checkpoints/latest.pth
score ft_pgrd --run $H/runs/ft_pgrd --prior-dir $L/prior/pgrd
for m in pgrd spring; do [ -f $L/eval/particles_$m/summary.json ] || { python evaluate_particles.py --rollout $L/particles/$m --name particles_$m > $L/logs/eval_particles_$m.log 2>&1; note "EVAL particles_$m"; }; done
python make_videos.py --out $L/videos --tag long --panels sim "3DWS=wmt:ft_plain" "ours (3DWS + physics hint)=wmt:ft_pgrd_grip" "PGRD-style particles=pt:pgrd" > $L/logs/videos.log 2>&1; note "VIDEOS"
note "LONG DONE"
