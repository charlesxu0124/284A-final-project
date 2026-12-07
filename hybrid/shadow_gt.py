"""True table shadow maps of every simulated episode, computed on the CPU from the saved simulator states.

    SIM_ARM=yam SIM_SELFCOLLIDE=auto python hybrid/shadow_gt.py --states <data>/states --out <work>/shadow

The scene has one shadow-casting light. Dense points on every visible robot mesh and on the cloth are projected from the
light onto the table plane (z = 0) and splatted into a top-down map, giving the fraction of each table cell that the light
does not reach. Writes shadow/episode_<E>.npz: s (T, N, N) uint8 (255 = fully shadowed), and shadow/meta.json with the
map's extent (it covers AREA times the side of the world model's workspace box, around the same centre).
"""
import argparse, json, os, sys
from multiprocessing import Pool
from pathlib import Path
import cv2
import numpy as np

sys.path.insert(0, os.environ.get("WS_ROOT", "/home/jimmy/robopil/jimmy/3dws_final"))
N, FINE, DENSITY = 256, 768, 1.5e6  # map size, splat size, surface points per square metre


def extent(grid, area):
    b = grid["bbox"]  # x0, x1, y0, y1, z0, z1
    cx, cy, half = (b[0] + b[1]) / 2, (b[2] + b[3]) / 2, area * max(b[1] - b[0], b[3] - b[2]) / 2
    return [cx - half, cx + half, cy - half, cy + half]


def surface_points(m, rng):
    """Points on the visible meshes in each geom's frame: (geom index per point, local xyz)."""
    import mujoco
    ids, pts = [], []
    for g in range(m.ngeom):
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or m.geom_group[g] >= 3 or m.geom_rgba[g, 3] == 0:
            continue
        i = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[i]:m.mesh_vertadr[i] + m.mesh_vertnum[i]]
        f = m.mesh_face[m.mesh_faceadr[i]:m.mesh_faceadr[i] + m.mesh_facenum[i]]
        a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
        area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
        n = max(int(area.sum() * DENSITY), 200)
        tri = rng.choice(len(f), n, p=area / area.sum())
        u, w = rng.random(n), rng.random(n)
        flip = u + w > 1
        u[flip], w[flip] = 1 - u[flip], 1 - w[flip]
        pts.append(a[tri] + u[:, None] * (b[tri] - a[tri]) + w[:, None] * (c[tri] - a[tri]))
        ids.append(np.full(n, g))
    return np.concatenate(ids), np.concatenate(pts)


def splat(p, light, ext):
    """World points -> (N, N) shadow fraction on the table plane, as seen from the light."""
    p = p[p[:, 2] > 1e-4]
    k = light[2] / (light[2] - p[:, 2])
    q = light[None, :2] + (p[:, :2] - light[None, :2]) * k[:, None]
    ix = ((q[:, 0] - ext[0]) / (ext[1] - ext[0]) * FINE).astype(np.int64)
    iy = ((q[:, 1] - ext[2]) / (ext[3] - ext[2]) * FINE).astype(np.int64)
    ok = (ix >= 0) & (ix < FINE) & (iy >= 0) & (iy < FINE)
    im = np.zeros((FINE, FINE), np.uint8)
    im[iy[ok], ix[ok]] = 255
    im = cv2.morphologyEx(im, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    return cv2.resize(im, (N, N), interpolation=cv2.INTER_AREA)  # row = y, column = x


def job(a):
    src, dst, ext = a
    if Path(dst).exists():
        return Path(src).stem
    import mujoco
    from sim import cloth_arms as ca
    cv2.setNumThreads(1)
    s = np.load(src)
    m, arms = ca.build("fold", x=float(s["x"]), y=float(s["y"]), yaw=float(s["yaw"]))
    d = mujoco.MjData(m)
    rng = np.random.default_rng(0)
    gid, loc = surface_points(m, rng)
    tri = m.flex_elem.reshape(-1, 3)
    bary = rng.dirichlet(np.ones(3), size=(len(tri), 60))  # 60 points on each cloth triangle
    light = m.light_pos[0].astype(np.float64)
    out = []
    for q in s["qpos"]:
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        mujoco.mj_flex(m, d)
        R = d.geom_xmat.reshape(-1, 3, 3)[gid]
        robot = np.einsum("nij,nj->ni", R, loc) + d.geom_xpos[gid]
        cloth = np.einsum("tkc,tcj->tkj", bary, d.flexvert_xpos[tri]).reshape(-1, 3)
        out.append(splat(np.concatenate((robot, cloth)), light, ext))
    np.savez_compressed(dst, s=np.stack(out))
    return Path(src).stem


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--states", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--grid", default="/home/jimmy/robopil/jimmy/sim_distill/data/simcloth_fold_yam/grid.json")
    p.add_argument("--area", type=float, default=2.0, help="side of the map, in workspace-box sides")
    p.add_argument("--episodes", type=int, nargs="*")
    p.add_argument("--procs", type=int, default=12)
    a = p.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    ext = extent(json.load(open(a.grid)), a.area)
    json.dump(dict(extent=ext, n=N, light=[0.3, -0.3, 1.5]), open(Path(a.out) / "meta.json", "w"))
    files = sorted(Path(a.states).glob("episode_*.npz"))
    if a.episodes:
        files = [f for f in files if int(f.stem.split("_")[1]) in a.episodes]
    with Pool(a.procs) as pool:
        for name in pool.imap_unordered(job, [(str(f), str(Path(a.out) / f.name), ext) for f in files]):
            print(name, flush=True)
