"""True cloth vertices of every simulated episode, from the saved simulator states.

    SIM_ARM=yam SIM_SELFCOLLIDE=auto python hybrid/extract_gt.py --states <data>/states --out <work>/gt

Writes gt/episode_<E>.npz: verts (T, 625, 3), pinch (T, 2, 3) true fingertip points, action (T, 14) and held (T, 2), the
vertex tied to each gripper (-1 when none), recovered from the vertex that coincides with the pinch point.
"""
import argparse, os, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np

sys.path.insert(0, os.environ.get("WS_ROOT", "/home/jimmy/robopil/jimmy/3dws_final"))


def job(a):
    src, dst = a
    import mujoco
    from sim import cloth_arms as ca
    s = np.load(src)
    m, arms = ca.build("fold", x=float(s["x"]), y=float(s["y"]), yaw=float(s["yaw"]))
    d = mujoco.MjData(m)
    verts = []
    for q in s["qpos"]:
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        mujoco.mj_flex(m, d)
        verts.append(d.flexvert_xpos.copy())
    verts = np.stack(verts).astype(np.float32)
    pinch = s["pinch"].astype(np.float32)
    dist = np.linalg.norm(verts[:, None] - pinch[:, :, None], axis=-1)  # (T, 2, V)
    near, dmin = dist.argmin(-1), dist.min(-1)
    held = np.where((dmin < 0.003) & (s["action"][:, [6, 13]] > 0.5), near, -1).astype(np.int32)
    np.savez(dst, verts=verts, pinch=pinch, action=s["action"].astype(np.float32), held=held)
    return Path(src).stem, float(dmin[held >= 0].max()) if (held >= 0).any() else -1.0, int((held >= 0).sum())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--states", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    jobs = [(str(f), str(Path(a.out) / f.name)) for f in sorted(Path(a.states).glob("episode_*.npz"))]
    with Pool(16) as pool:
        for name, dm, n in pool.imap_unordered(job, jobs):
            print(name, f"max held dist {dm * 1000:.2f} mm, held frames {n}", flush=True)
