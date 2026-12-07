"""Like-for-like scores of the final pictures: our method and the particle baselines, each drawn as in the comparison video.

    python hybrid/fair_eval.py --ours ft_pgrd_grip_all --particles pgrd learned spring

evaluate.py scores only the pixels inside the world model's workspace box, and its shape error is measured from different
things for a world model (decoded Gaussians) and a particle model (the particle sheet). Here every method is measured the
same way, on whole 640x480 frames of the four cameras:
    cloth IoU     the rendered cloth alone (coverage > 0.5) against the simulator's cloth mask
    PSNR, LPIPS   the finished picture against the simulator's image
        ours        the world model's cloth + the kinematic arm model posed by the joint head from the predicted latent
                    + the table shaded by the shadow head
        particles   the first frame's cloth Gaussians riding on the particles + the true robot inside the workspace box
                    + the image of the empty table (how PGRD draws its particles; no shadows)
The simulator's cloth mask leaves out cloth hidden behind an arm and the rendered cloth does not, the same for every method.
"""
import argparse, json, os, sys
from pathlib import Path
import h5py
import numpy as np
import torch
from evaluate import W, DATA, RUN0, LAT, GT, EVAL, PART, VAL, Scene, WorldModel, render_gaussians, read_dense_z
from make_videos import over
from particle_render import BoundCloth, robot_of, empty_table_plates
from shadow_head import load_head, table_shadow, dark_plates

sys.path.insert(0, os.path.join(os.environ.get("WS_ROOT", "/home/jimmy/robopil/jimmy/3dws_final"), "sim"))
KEYS = ("xyz", "scale", "opacity", "rgb01", "quat")


def join(x, y):
    return {k: torch.cat((x[k], y[k].reshape(-1, *x[k].shape[1:]))) for k in KEYS}


def coverage(g, V, K, H=480, Wd=640):
    if g["xyz"].shape[0] == 0:
        return torch.zeros(H, Wd, device=V.device)
    return render_gaussians(g["xyz"], g["scale"], g["opacity"], g["rgb01"], V[None], K[None], Wd, H, quats=g["quat"])[1][0, ..., 0]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ours", default="ft_pgrd_grip_all", help="evaluation name with saved latents of every episode scored")
    p.add_argument("--particles", nargs="*", default=["pgrd", "learned", "spring"])
    p.add_argument("--episodes", type=int, nargs="*", default=VAL)
    p.add_argument("--every", type=int, default=4)
    p.add_argument("--start", type=int, default=4)
    p.add_argument("--shadow", default=f"{W}/hybrid/shadow_head/head.pth")
    p.add_argument("--rig", default=f"{W}/rig/yam.pt")
    p.add_argument("--joint-head", default=f"{RUN0}/joint_head.pt")
    a = p.parse_args()
    device = "cuda"
    import lpips, mujoco
    import cloth_arms as ca
    from fit_rig import arm_bodies, body_poses, posed
    from joint_head import JointHead
    lp = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
    wm = WorldModel(f"{RUN0}/task_198", background=False)
    grid = json.load(open(f"{DATA}/grid.json"))
    head = load_head(a.shadow, device)
    ext = torch.load(a.shadow, map_location="cpu")["extent"]
    lit = torch.from_numpy(empty_table_plates(f"{W}/hybrid/plates.npy")).to(device).float() / 255
    dark = torch.from_numpy(dark_plates(f"{W}/hybrid/plates_dark.npy")).to(device).float() / 255
    jh = JointHead(a.joint_head, device)
    rig = torch.load(a.rig, map_location=device, weights_only=False)["rig"]
    mj, arms = ca.build("fold")
    dj = mujoco.MjData(mj)
    bodies = arm_bodies(mj)
    mirror = np.array([arm["fingers"][1] for arm in arms])
    rolls = {n: np.load(f"{PART}/{n}/rollout.npz") for n in a.particles}
    names = ["ours"] + list(a.particles)
    frames = list(range(a.start, 200, a.every)) + [199]
    rows = {n: {k: np.full((len(a.episodes), 200), np.nan, np.float32) for k in ("iou", "psnr", "lpips")} for n in names}
    for i, e in enumerate(a.episodes):
        scene = Scene(e, grid["bbox"], device)
        with h5py.File(f"{LAT}/episode_{e}_latents.h5", "r") as f:
            z_true = read_dense_z(f)
        verts = torch.from_numpy(np.load(f"{GT}/episode_{e}.npz")["verts"]).to(device)
        bound = BoundCloth(wm.decode(z_true[0]), verts[0])
        zs = np.load(f"{EVAL}/{a.ours}/latents_ep{e}.npy", mmap_mode="r")
        xs = {n: torch.from_numpy(r["x"][list(r["episodes"]).index(e)]).to(device) for n, r in rolls.items()}
        for t in frames:
            with torch.no_grad():
                z = torch.from_numpy(np.array(zs[t - a.start])).float().to(device)
                g = wm.decode(z)
                cloth = {"ours": {k: v[g["cls"] == 0] for k, v in g.items() if k in KEYS}}
                q = jh(z)
                dj.qpos[jh.qadr], dj.qpos[mirror] = q, -q[[6, 13]]
                mujoco.mj_kinematics(mj, dj)
                robot = {"ours": posed(rig, *body_poses(mj, dj, bodies, device))}
                s = torch.sigmoid(head(z[None])[0])
                given = robot_of(wm.decode(z_true[t]))
                for n in a.particles:
                    cloth[n], robot[n] = {k: v for k, v in bound.at(xs[n][t]).items() if k in KEYS}, given
                acc = {n: {k: [] for k in ("iou", "psnr", "lpips")} for n in names}
                for c in range(4):
                    V, K = scene.cam(c, t)
                    real = scene.image(c, t)
                    mask = scene.cloth_mask(c, t)[0]
                    m = table_shadow(s, V, K, ext)[..., None]
                    for n in names:
                        plate = lit[c] * (1 - m) + dark[c] * m if n == "ours" else lit[c]
                        im = over(join(cloth[n], robot[n]), plate, V, K)
                        pm = coverage(cloth[n], V, K) > 0.5
                        acc[n]["iou"].append(((pm & mask).sum() / (pm | mask).sum().clamp(min=1)).item())
                        acc[n]["psnr"].append((-10 * torch.log10(((im - real) ** 2).mean())).item())
                        acc[n]["lpips"].append(float(lp(im.permute(2, 0, 1)[None] * 2 - 1, real.permute(2, 0, 1)[None] * 2 - 1)))
                for n in names:
                    for k, v in acc[n].items():
                        rows[n][k][i, t] = np.mean(v)
        print("episode", e, "  ".join(f"{n} iou {np.nanmean(rows[n]['iou'][i]):.3f}" for n in names), flush=True)
    out = Path(EVAL) / "_fair"
    out.mkdir(parents=True, exist_ok=True)
    seg = dict(all=slice(a.start, 200), first_half=slice(a.start, 104), second_half=slice(104, 200), last=slice(199, 200))
    res = {n: {k: {s_: float(np.nanmean(v[:, sl])) for s_, sl in seg.items()} for k, v in rows[n].items()} for n in names}
    json.dump(dict(episodes=list(a.episodes), ours=a.ours, scores=res), open(out / "summary.json", "w"), indent=1)
    np.savez(out / "metrics.npz", episodes=np.array(a.episodes), **{f"{n}_{k}": v for n in names for k, v in rows[n].items()})
    for n in names:
        print(n, "  ".join(f"{k} " + "/".join(f"{x:.3g}" for x in v.values()) for k, v in res[n].items()))


if __name__ == "__main__":
    main()
