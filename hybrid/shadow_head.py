"""Shadow head: reads a scene latent of the 3D World Simulator and predicts the table's shadow map over a larger area.

    python hybrid/shadow_head.py --out <work>/shadow_head        # trains on the true latents of the training episodes

The world model's voxel grid covers only its workspace box, so shadows that fall outside it (the arms') were cut off at the
box. The head turns the latent (C, nz, ny, nx) into a top-down map of AREA x the box side: the fraction of light each table
cell loses. The table is then drawn as  lit * (1 - s) + dark * s,  with ``lit`` and ``dark`` the empty table with the light
on and off. Targets come from shadow_gt.py. At test time the head reads the latents the dynamics model predicts.
"""
import argparse, json, os, sys, time
from pathlib import Path
import cv2
import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.environ.get("WS_ROOT", "/home/jimmy/robopil/jimmy/3dws_final"))
from datasets.latent_seq import read_dense_z

W = "/home/jimmy/robopil/jimmy/sim_distill"
RUN0 = f"{W}/runs/fold_yam"


def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.GroupNorm(8, o), nn.SiLU(), nn.Conv2d(o, o, 3, padding=1), nn.GroupNorm(8, o), nn.SiLU())


class ShadowHead(nn.Module):
    """Latent (B, C, nz, ny, nx) -> shadow logits (B, 2 * area * ny, 2 * area * nx); the box sits in the middle of the map."""

    def __init__(self, c=8, nz=40, area=2, w=64):
        super().__init__()
        self.area = area
        self.inp = nn.Conv2d(c * nz, w, 3, padding=1)
        self.e0, self.e1, self.e2, self.e3 = block(w + 3, w), block(w, w * 2), block(w * 2, w * 3), block(w * 3, w * 4)
        self.d2, self.d1, self.d0 = block(w * 4 + w * 3, w * 3), block(w * 3 + w * 2, w * 2), block(w * 2 + w, w)
        self.out = nn.Sequential(nn.Conv2d(w, w // 2, 3, padding=1), nn.SiLU(), nn.Conv2d(w // 2, 1, 1))

    def forward(self, z):
        B, C, nz, ny, nx = z.shape
        f = self.inp(z.reshape(B, C * nz, ny, nx))
        py, px = (self.area - 1) * ny // 2, (self.area - 1) * nx // 2
        f = F.pad(f, (px, px, py, py))
        Hh, Ww = f.shape[-2:]
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, Hh, device=z.device), torch.linspace(-1, 1, Ww, device=z.device), indexing="ij")
        inside = F.pad(torch.ones(1, 1, ny, nx, device=z.device), (px, px, py, py))
        f = torch.cat((f, torch.stack((yy, xx))[None].expand(B, -1, -1, -1), inside.expand(B, -1, -1, -1)), 1)
        x0 = self.e0(f)
        x1 = self.e1(F.avg_pool2d(x0, 2))
        x2 = self.e2(F.avg_pool2d(x1, 2))
        x3 = self.e3(F.avg_pool2d(x2, 2))
        up = lambda t: F.interpolate(t, scale_factor=2, mode="bilinear", align_corners=False)
        y = self.d2(torch.cat((up(x3), x2), 1))
        y = self.d1(torch.cat((up(y), x1), 1))
        y = self.d0(torch.cat((up(y), x0), 1))
        return self.out(up(y))[:, 0]


def load_head(path, device="cuda"):
    ck = torch.load(path, map_location=device)
    head = ShadowHead(**ck["cfg"]).to(device).eval()
    head.load_state_dict(ck["model"])
    return head


def table_shadow(s, V, K, extent, H=480, Wd=640):
    """Shadow map s (N, N) seen from a camera: (H, W) in 0..1, zero where the pixel's ray misses the map."""
    dev = s.device
    v, u = torch.meshgrid(torch.arange(H, device=dev) + 0.5, torch.arange(Wd, device=dev) + 0.5, indexing="ij")
    c2w = torch.linalg.inv(V.double())
    d = torch.stack((u, v, torch.ones_like(u)), -1).double() @ torch.linalg.inv(K.double()).T @ c2w[:3, :3].T
    o = c2w[:3, 3]
    t = -o[2] / d[..., 2]
    p = o + d * t[..., None]
    gx = (p[..., 0] - extent[0]) / (extent[1] - extent[0]) * 2 - 1
    gy = (p[..., 1] - extent[2]) / (extent[3] - extent[2]) * 2 - 1
    m = F.grid_sample(s[None, None].float(), torch.stack((gx, gy), -1)[None].float(), mode="bilinear", padding_mode="zeros", align_corners=False)[0, 0]
    return m * (t > 0)


def dark_plates(path):
    """(4, 480, 640, 3) uint8: the empty table per camera with the shadow-casting light off (what a shadowed point looks like)."""
    if Path(path).exists():
        return np.load(path)
    os.environ.setdefault("MUJOCO_GL", "egl")
    import mujoco
    from sim import cloth_arms as ca
    m, arms = ca.build("fold")
    m.geom_rgba[[i for i in range(m.ngeom) if mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) != "table"], 3] = 0.0
    m.light_diffuse[:] = 0
    m.light_specular[:] = 0
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    r = mujoco.Renderer(m, ca.H, ca.W)
    opt = mujoco.MjvOption()
    for flag in (mujoco.mjtVisFlag.mjVIS_FLEXVERT, mujoco.mjtVisFlag.mjVIS_FLEXEDGE, mujoco.mjtVisFlag.mjVIS_FLEXFACE, mujoco.mjtVisFlag.mjVIS_FLEXSKIN):
        opt.flags[flag] = 0
    out = []
    for c in range(len(ca.CAMS)):
        r.update_scene(d, camera=c, scene_option=opt)
        out.append(r.render().copy())
    np.save(path, np.stack(out))
    return np.stack(out)


class Frames(torch.utils.data.Dataset):
    def __init__(self, split, shadow_dir, every=1):
        self.files = sorted(Path(f"{RUN0}/latents/{split}").glob("episode_*_latents.h5"))
        self.shadow_dir, self.cache = shadow_dir, {}
        self.index = [(i, t) for i in range(len(self.files)) for t in range(0, 200, every)]

    def __len__(self):
        return len(self.index)

    def __getitem__(self, k):
        i, t = self.index[k]
        if i not in self.cache:
            if len(self.cache) > 40:
                self.cache.clear()
            ep = int(self.files[i].stem.split("_")[1])
            self.cache[i] = np.load(f"{self.shadow_dir}/episode_{ep}.npz")["s"]
        with h5py.File(self.files[i], "r") as f:
            z = read_dense_z(f, [t])[0]
        return torch.from_numpy(z), torch.from_numpy(self.cache[i][t].astype(np.float32) / 255)


def scores(logit, s):
    p = torch.sigmoid(logit)
    a, b = p > 0.5, s > 0.5
    return (p - s).abs().mean().item(), ((a & b).sum() / (a | b).sum().clamp(min=1)).item()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--shadow-dir", default=f"{W}/hybrid/shadow")
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--noise", type=float, default=0.03, help="latent noise on half the batches, so the head tolerates predicted latents")
    p.add_argument("--num-workers", type=int, default=2)
    a = p.parse_args()
    device = "cuda"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = json.load(open(f"{a.shadow_dir}/meta.json"))
    dark_plates(f"{W}/hybrid/plates_dark.npy")
    tr = torch.utils.data.DataLoader(Frames("train", a.shadow_dir), batch_size=a.batch, shuffle=True, num_workers=a.num_workers, drop_last=True, persistent_workers=True)
    va = torch.utils.data.DataLoader(Frames("val", a.shadow_dir, every=4), batch_size=a.batch, num_workers=a.num_workers)
    cfg = dict(c=8, nz=40, area=2, w=64)
    head = ShadowHead(**cfg).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * len(tr), pct_start=0.05)
    for ep in range(a.epochs):
        head.train()
        t0, run = time.time(), 0.0
        for i, (z, s) in enumerate(tr):
            z, s = z.to(device).float(), s.to(device)
            if i % 2:
                z = z + a.noise * torch.randn_like(z)
            loss = F.binary_cross_entropy_with_logits(head(z), s)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            run += loss.item()
            if i % 200 == 199:
                print(f"  ep {ep} it {i + 1}/{len(tr)} bce {run / 200:.4f} ({time.time() - t0:.0f} s)", flush=True)
                run = 0.0
        head.eval()
        mae, iou, n = 0.0, 0.0, 0
        with torch.no_grad():
            for z, s in va:
                m, j = scores(head(z.to(device).float()), s.to(device))
                mae, iou, n = mae + m, iou + j, n + 1
        print(f"[ep {ep}] val mae {mae / n:.4f} iou {iou / n:.4f} ({time.time() - t0:.0f} s)", flush=True)
        torch.save(dict(model=head.state_dict(), cfg=cfg, extent=meta["extent"]), out / "head.pth")
    z, s = next(iter(va))
    with torch.no_grad():
        pr = torch.sigmoid(head(z[:6].to(device).float())).cpu().numpy()
    cv2.imwrite(str(out / "val_maps.jpg"), (np.concatenate((np.concatenate(list(s[:6].numpy()), 1), np.concatenate(list(pr), 1)), 0)[::-1] * 255).astype(np.uint8))


if __name__ == "__main__":
    main()
