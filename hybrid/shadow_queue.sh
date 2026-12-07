#!/bin/bash
# Shadow head: train, score, videos. One GPU job at a time; run only while queue.sh is stopped.
export PATH=/home/jimmy/robopil/jimmy/miniconda3/envs/pointworld-data/bin:/usr/bin:/bin
export WS_ROOT=/home/jimmy/robopil/jimmy/3dws_final CUDA_VISIBLE_DEVICES=${GPU:-1} MALLOC_ARENA_MAX=2 SIM_ARM=yam SIM_SELFCOLLIDE=auto MUJOCO_GL=egl
W=/home/jimmy/robopil/jimmy/sim_distill; H=$W/hybrid
cd "$(dirname "$0")"
note() { echo "$1 $(date +%H:%M)" >> $H/logs/done.log; }
[ -f $H/shadow_head/val_maps.jpg ] || { python shadow_head.py --out $H/shadow_head > $H/logs/shadow_head.log 2>&1; note "SHADOW head"; }
python shadow_eval.py --names true ft_plain ft_solver ft_oracle > $H/logs/shadow_eval.log 2>&1; note "SHADOW eval"
python make_videos.py --out $H/videos --tag shadow --panels sim "3DWS=wm:ft_plain" "3DWS + physics prior=wm:ft_solver" "+ shadow head=wms:ft_solver" "spring-mass particles=pt:spring" > $H/logs/videos_shadow.log 2>&1; note "VIDEOS shadow"
