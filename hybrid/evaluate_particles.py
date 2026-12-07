"""Score a particle rollout (hybrid/particles.py) with the metrics of evaluate.py, drawn the way PGRD draws its particles.

    python hybrid/evaluate_particles.py --rollout <work>/particles/pgrd --name pgrd
"""
import argparse, json
from pathlib import Path
import numpy as np
import torch
from evaluate import W, DATA, RUN0, LAT, GT, EVAL, segments, Scene, ImageScore, chamfer, fine_surface, WorldModel, render_gaussians, read_dense_z
from particle_render import BoundCloth, robot_of, empty_table_plates
import h5py


def draw(cloth, robot, plate, V, K, H=480, Wd=640):
    g = {k: torch.cat((cloth[k], robot[k])) for k in cloth}
    fg, alpha = render_gaussians(g["xyz"], g["scale"], g["opacity"], g["rgb01"], V[None], K[None], Wd, H, quats=g["quat"])
    return (fg[0] + (1.0 - alpha[0]) * plate).clamp(0, 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rollout", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--out", default=EVAL)
    p.add_argument("--decode-every", type=int, default=4)
    p.add_argument("--start", type=int, default=4)
    a = p.parse_args()
    device = "cuda"
    out = Path(a.out) / a.name
    out.mkdir(parents=True, exist_ok=True)
    r = np.load(Path(a.rollout) / "rollout.npz")
    eps, xs = [int(e) for e in r["episodes"]], torch.from_numpy(r["x"]).to(device)
    wm = WorldModel(f"{RUN0}/task_198", background=False)
    grid = json.load(open(f"{DATA}/grid.json"))
    score = ImageScore(device)
    plates = torch.from_numpy(empty_table_plates(f"{W}/hybrid/plates.npy")).to(device).float() / 255
    T = xs.shape[1]
    rows = {k: np.full((len(eps), T), np.nan, np.float32) for k in ("mde", "cd_pred2gt", "cd_gt2pred", "psnr", "psnr_cloth", "psnr_ring", "lpips")}
    for i, e in enumerate(eps):
        verts = torch.from_numpy(np.load(f"{GT}/episode_{e}.npz")["verts"]).to(device)
        surf = fine_surface(verts.cpu()).to(device)
        pred_surf = fine_surface(xs[i].cpu()).to(device)
        rows["mde"][i] = (torch.linalg.vector_norm(xs[i] - verts, dim=-1).mean(-1) * 1000).cpu().numpy()
        scene = Scene(e, grid["bbox"], device)
        with h5py.File(f"{LAT}/episode_{e}_latents.h5", "r") as f:
            z = read_dense_z(f)
        bound = BoundCloth(wm.decode(z[0]), verts[0])
        for t in range(a.start, T):
            if (t - a.start) % a.decode_every and t != T - 1:
                continue
            a2b, b2a = chamfer(pred_surf[t], surf[t])
            rows["cd_pred2gt"][i, t], rows["cd_gt2pred"][i, t] = a2b * 1000, b2a * 1000
            cloth, robot = bound.at(xs[i, t]), robot_of(wm.decode(z[t]))
            im = [score(draw(cloth, robot, plates[c], *scene.cam(c, t)), scene, c, t) for c in range(4)]
            for k in im[0]:
                rows[k][i, t] = float(np.nanmean([m[k] for m in im]))
        print("episode", e, flush=True)
    np.savez(out / "metrics.npz", episodes=np.array(eps), **rows)
    seg = segments(a.start, T)
    summary = {k: {s: float(np.nanmean(v[:, sl])) for s, sl in seg.items()} for k, v in rows.items()}
    json.dump(summary, open(out / "summary.json", "w"), indent=1)
    print(a.name)
    for k, v in summary.items():
        print(f"  {k:13s}" + "  ".join(f"{s} {x:.4g}" for s, x in v.items()))


if __name__ == "__main__":
    main()
