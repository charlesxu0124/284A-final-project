"""Scores the shadow head on rollouts: shadow-map error, and full-frame image PSNR with and without the shaded table.

    python hybrid/shadow_eval.py --names ft_plain ft_solver ft_oracle

For each evaluation name (latents saved by evaluate.py for a few held-out episodes) the head reads the predicted latents.
    map     mean absolute error and IoU of the predicted shadow map against the true one (shadow_gt.py), over the whole
            map and over the part outside the world model's workspace box
    psnr    whole 640x480 frames of the four cameras against the simulator: world model over the plain empty table,
            and over the table shaded by the head; again over the table pixels outside the box only
"true" as a name uses the autoencoder's latents of the real frames (the head's ceiling).
"""
import argparse, json
from pathlib import Path
import h5py
import numpy as np
import torch
from evaluate import W, DATA, RUN0, Scene, WorldModel, read_dense_z
from make_videos import over
from particle_render import empty_table_plates
from shadow_head import load_head, table_shadow, dark_plates


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--names", nargs="+", required=True)
    p.add_argument("--episodes", type=int, nargs="+", default=[183, 189, 195, 198])
    p.add_argument("--shadow", default=f"{W}/hybrid/shadow_head/head.pth")
    p.add_argument("--every", type=int, default=4)
    p.add_argument("--start", type=int, default=4)
    a = p.parse_args()
    device = "cuda"
    wm = WorldModel(f"{RUN0}/task_198", background=False)
    grid = json.load(open(f"{DATA}/grid.json"))
    head = load_head(a.shadow, device)
    ext = torch.load(a.shadow, map_location="cpu")["extent"]
    lit = torch.from_numpy(empty_table_plates(f"{W}/hybrid/plates.npy")).to(device).float() / 255
    dark = torch.from_numpy(dark_plates(f"{W}/hybrid/plates_dark.npy")).to(device).float() / 255
    b = grid["bbox"]
    N = 256
    xs = ext[0] + (torch.arange(N, device=device) + 0.5) / N * (ext[1] - ext[0])
    ys = ext[2] + (torch.arange(N, device=device) + 0.5) / N * (ext[3] - ext[2])
    outside_map = ~((ys[:, None] > b[2]) & (ys[:, None] < b[3]) & (xs[None] > b[0]) & (xs[None] < b[1]))
    inbox = torch.zeros(N, N, device=device)
    inbox[~outside_map] = 1.0
    res = {}
    for name in a.names:
        acc = {k: [] for k in ("mae", "iou", "mae_out", "iou_out", "psnr_plain", "psnr_shaded", "psnr_out_plain", "psnr_out_shaded")}
        for e in a.episodes:
            scene = Scene(e, b, device)
            true = torch.from_numpy(np.load(f"{W}/hybrid/shadow/episode_{e}.npz")["s"]).to(device).float() / 255
            if name == "true":
                with h5py.File(f"{RUN0}/latents/val/episode_{e}_latents.h5", "r") as f:
                    zs = read_dense_z(f)[a.start:]
            else:
                zs = np.load(f"{W}/hybrid/eval/{name}/latents_ep{e}.npy")
            for t in range(a.start, 200, a.every):
                z = torch.from_numpy(zs[t - a.start]).float().to(device)
                with torch.no_grad():
                    s = torch.sigmoid(head(z[None])[0])
                for tag, sel in (("", torch.ones_like(outside_map)), ("_out", outside_map)):
                    acc["mae" + tag].append((s - true[t]).abs()[sel].mean().item())
                    x, y = (s > 0.5) & sel, (true[t] > 0.5) & sel
                    acc["iou" + tag].append(((x & y).sum() / (x | y).sum().clamp(min=1)).item())
                g = wm.decode(z)
                for c in range(4):
                    V, K = scene.cam(c, t)
                    real = scene.image(c, t)
                    m = table_shadow(s, V, K, ext)[..., None]
                    # table pixels outside the box: nothing of the scene in front of them in the real frame is known here,
                    # so use the pixels whose table point lies outside the box and whose real colour is table-like
                    far = (table_shadow(inbox, V, K, ext) < 0.5) & (table_shadow(torch.ones_like(inbox), V, K, ext) > 0.5)
                    tablelike = ((real - lit[c]).abs().max(-1).values < 0.04) | ((real - dark[c]).abs().max(-1).values < 0.04)
                    sel = far & tablelike
                    for tag, plate in (("plain", lit[c]), ("shaded", lit[c] * (1 - m) + dark[c] * m)):
                        im = over(g, plate, V, K)
                        acc["psnr_" + tag].append((-10 * torch.log10(((im - real) ** 2).mean())).item())
                        if sel.sum() > 500:
                            acc["psnr_out_" + tag].append((-10 * torch.log10(((im - real) ** 2)[sel].mean())).item())
        res[name] = {k: float(np.mean(v)) for k, v in acc.items()}
        print(name, "  ".join(f"{k} {v:.4g}" for k, v in res[name].items()), flush=True)
    out = Path(f"{W}/hybrid/eval/_shadow")
    out.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out / "summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
