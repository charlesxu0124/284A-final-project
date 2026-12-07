"""Longer fold episodes than the world models were trained on, to see which model drifts.

    SIM_ARM=yam SIM_SELFCOLLIDE=auto MUJOCO_GL=egl python hybrid/long_episodes.py --out <data>/simcloth_fold_yam_long

The dataset's episodes are 200 frames (20 s). These use the same scripted moves (folds, lifts, carries, drags, see
sim/cloth_arms.py) for --frames frames, with random seeds no training episode used (episode E has seed 1000 + E, and the
dataset is episodes 0-199). They are rendered with the dataset's workspace box and cameras.
"""
import argparse, json, os, shutil, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

sys.path.insert(0, os.environ.get("WS_ROOT", "/home/jimmy/robopil/jimmy/3dws_final"))
from sim import cloth_arms as ca

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--grid", default="/home/jimmy/robopil/jimmy/sim_distill/data/simcloth_fold_yam/grid.json")
    p.add_argument("--first", type=int, default=300)
    p.add_argument("--episodes", type=int, default=16)
    p.add_argument("--frames", type=int, default=600)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--render-workers", type=int, default=1, help="writing one 600-frame episode peaks near 15 GB")
    p.add_argument("--no-render", action="store_true")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(a.grid, out / "grid.json")
    b = json.load(open(a.grid))["bbox"]
    eps = list(range(a.first, a.first + a.episodes))
    with ProcessPoolExecutor(a.workers) as ex:
        ext = list(ex.map(ca.sim_job, [("fold", e, str(out), a.frames) for e in eps]))
    for e, x in zip(eps, ext):  # how far the cloth and the grippers went, against the box the models cover
        inside = bool((x[0, :2] > [b[0], b[2]]).all() and (x[1] < [b[1], b[3], b[5]]).all())
        print(f"episode {e}: reach x {x[0, 0]:.3f}..{x[1, 0]:.3f}  y {x[0, 1]:.3f}..{x[1, 1]:.3f}  z up to {x[1, 2]:.3f}  {'inside the box' if inside else 'LEAVES THE BOX'}", flush=True)
    if not a.no_render:
        with ProcessPoolExecutor(a.render_workers) as ex:
            for e, msg in ex.map(ca.render_job, [("fold", e, str(out), b) for e in eps]):
                print(f"episode {e}: {msg}", flush=True)
