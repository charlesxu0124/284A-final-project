"""Open-loop rollouts of a dynamics checkpoint on the held-out fold episodes, scored against the simulator.

    python hybrid/evaluate.py --run <work>/runs/solver [--prior-dir ...] [--source gt]

The model sees the first n_history latents of an episode, then only the actions (and, for a hybrid, the prior). Per step:
    latent     mean squared latent error, over the grid and over the cells that hold cloth
    chamfer    distance between the decoded cloth Gaussians and the true cloth surface, both directions, mm
    image      PSNR and LPIPS of the four rendered camera views against the simulator's images, over the pixels the world
               model covers; PSNR again on the cloth and a 25-pixel band around it, and on that band alone (the table next to
               the cloth, where its shadow falls)
--source gt scores the autoencoder's reconstruction of the true latents instead (the ceiling of every world model here).
"""
import argparse, json, sys, os, time
from pathlib import Path
import cv2
import h5py
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.environ.get("WS_ROOT", "/home/jimmy/robopil/jimmy/3dws_final"))
from datasets.latent_seq import read_dense_z
from models.world_model import WorldModel
from models.gsplat_render_loss import render_gaussians
from train import build, Cond, predict

W = "/home/jimmy/robopil/jimmy/sim_distill"
DATA, RUN0 = f"{W}/data/simcloth_fold_yam", f"{W}/runs/fold_yam"
SET = os.environ.get("HYBRID_SET", "")  # "" = the dataset's held-out folds; "long" = the longer episodes of long_episodes.py
if SET:
    DATA, ROOT = f"{DATA}_{SET}", f"{W}/hybrid/{SET}"
    LAT = f"{ROOT}/latents"
    VAL = sorted(int(f.stem.split("_")[1]) for f in Path(LAT).glob("episode_*_latents.h5"))
else:
    ROOT, LAT, VAL = f"{W}/hybrid", f"{RUN0}/latents/val", list(range(180, 200))
GT, EVAL, PART = f"{ROOT}/gt", f"{ROOT}/eval", f"{ROOT}/particles"
SIDE_FINE = 73
MASKS = f"{EVAL}/_masks"


def fine_surface(verts):
    """(T, 625, 3) -> (T, 73*73, 3): the cloth sheet filled in between its vertices."""
    v = torch.as_tensor(verts).reshape(-1, 25, 25, 3).permute(0, 3, 1, 2)
    return F.interpolate(v, size=(SIDE_FINE, SIDE_FINE), mode="bilinear", align_corners=True).flatten(2).permute(0, 2, 1)


def chamfer(a, b):
    """Mean nearest distance a -> b and b -> a, metres."""
    if len(a) == 0:
        return float("nan"), float("nan")
    d = torch.cdist(a[None], b[None])[0]
    return float(d.min(1).values.mean()), float(d.min(0).values.mean())


class Scene:
    """Cameras, simulator images and masks of one packed episode."""

    def __init__(self, ep, bbox, device):
        self.f = h5py.File(f"{DATA}/packed/episode_{ep}.hdf5", "r")
        self.device, self.ep = device, ep
        b = bbox
        self.corners = np.array([[x, y, z] for x in b[0:2] for y in b[2:4] for z in b[4:6]], np.float32)
        self.box = {}

    def cam(self, c, t):
        g = self.f[f"render/camera_{c}"]
        return torch.from_numpy(g["viewmat"][t]).to(self.device), torch.from_numpy(g["K"][t]).to(self.device)

    def image(self, c, t):
        im = cv2.imdecode(np.frombuffer(self.f[f"render/camera_{c}/jpg"][t], np.uint8), cv2.IMREAD_COLOR)
        return torch.from_numpy(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)).to(self.device).float() / 255

    def cloth_mask(self, c, t, H=480, Wd=640):
        """The true cloth's pixels, and a band of 25 pixels around them (where its shadow falls)."""
        m = np.unpackbits(self.f[f"render/camera_{c}/obj_mask"][t])[: H * Wd].reshape(H, Wd)
        wide = cv2.dilate(m, np.ones((51, 51), np.uint8))
        return torch.from_numpy(m).to(self.device).bool(), torch.from_numpy(wide).to(self.device).bool()

    def box_mask(self, c, t, H=480, Wd=640):
        """Pixels the world model covers: where the autoencoder's reconstruction of the true latent is opaque (cached by --source gt)."""
        if self.box.get("t") != t:
            z = np.load(f"{MASKS}/episode_{self.ep}.npz")
            self.box = dict(t=t, m=torch.from_numpy(np.unpackbits(z[str(t)]).reshape(4, H, Wd)).to(self.device).bool())
        return self.box["m"][c]


def render(g, V, K, H=480, Wd=640):
    """Gaussians over white -> image (H, W, 3) in [0, 1] and coverage (H, W)."""
    if g is None or g["xyz"].shape[0] == 0:
        return torch.ones(H, Wd, 3, device=V.device), torch.zeros(H, Wd, device=V.device)
    fg, alpha = render_gaussians(g["xyz"], g["scale"], g["opacity"], g["rgb01"], V[None], K[None], Wd, H, quats=g["quat"], sh1=g.get("sh1"))
    return (fg[0] + (1.0 - alpha[0])).clamp(0, 1), alpha[0, ..., 0]


def psnr(a, b, m):
    return float(-10 * torch.log10(((a - b) ** 2)[m].mean().clamp_min(1e-10)))


class ImageScore:
    def __init__(self, device):
        import lpips
        self.lp = lpips.LPIPS(net="alex", verbose=False).to(device).eval()

    @torch.no_grad()
    def __call__(self, pred, scene, c, t, box=None):
        gt = scene.image(c, t)
        box = scene.box_mask(c, t) if box is None else box
        cloth, wide = scene.cloth_mask(c, t)
        near, ring = wide & box, wide & ~cloth & box
        comp = torch.where(box[..., None], pred, gt)  # outside the workspace the model draws nothing: not scored
        lp = float(self.lp(comp.permute(2, 0, 1)[None] * 2 - 1, gt.permute(2, 0, 1)[None] * 2 - 1))
        return dict(psnr=psnr(pred, gt, box), psnr_cloth=psnr(pred, gt, near) if near.any() else float("nan"),
                    psnr_ring=psnr(pred, gt, ring) if ring.any() else float("nan"), lpips=lp)


def segments(start, T):
    """Step ranges the summaries average over: the three of the 200-frame folds, or 100-frame stretches of a longer episode."""
    if T == 200:
        return dict(all=slice(start, T), s1_50=slice(start, 54), s51_100=slice(54, 104), s101_196=slice(104, T), last=slice(T - 1, T))
    seg = dict(all=slice(start, T))
    seg.update({f"f{t0}_{min(t0 + 100, T)}": slice(max(t0, start), min(t0 + 100, T)) for t0 in range(0, T, 100)})
    return dict(seg, last=slice(T - 1, T))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default=None, help="run folder with checkpoints/latest.pth (a hybrid/train.py run)")
    p.add_argument("--ckpt", default=None, help="or a checkpoint of the 3D World Simulator's own trainer")
    p.add_argument("--name", default=None)
    p.add_argument("--out", default=EVAL)
    p.add_argument("--prior-dir", default=None, help="prior to feed at test time (default: the one it was trained with)")
    p.add_argument("--source", default="model", choices=("model", "gt"))
    p.add_argument("--decode-every", type=int, default=4)
    p.add_argument("--save-eps", type=int, nargs="*", default=[183, 189, 195, 198] if not SET else VAL[:6])
    p.add_argument("--episodes", type=int, nargs="*", default=VAL)
    p.add_argument("--chunk", type=int, default=10)
    a = p.parse_args()
    device = "cuda"
    torch.manual_seed(0)
    name = a.name or ("autoencoder" if a.source == "gt" else Path(a.run).name)
    out = Path(a.out) / name
    out.mkdir(parents=True, exist_ok=True)
    wm = WorldModel(f"{RUN0}/task_198", background=False)
    grid = json.load(open(f"{DATA}/grid.json"))
    score = ImageScore(device)
    model = cond_fn = None
    n_hist = 4
    if a.source == "model":
        ck = torch.load(a.ckpt or f"{a.run}/checkpoints/latest.pth", map_location="cpu", weights_only=False)
        args = dict(ck["args"])
        args.setdefault("grid", f"{DATA}/grid.json")
        if a.prior_dir:
            args["prior_dir"] = a.prior_dir
        n_hist = args["n_history"]
        model = build(args, device).eval()
        model.load_state_dict({k.replace("_orig_mod.", ""): v for k, v in ck["model_state_dict"].items()})
        amean, astd = torch.as_tensor(ck["action_mean"], device=device), torch.as_tensor(ck["action_std"], device=device).clamp_min(1e-9)
        if args.get("prior_dir"):
            cond_fn = Cond(args, device)
    eps = a.episodes
    with h5py.File(f"{LAT}/episode_{eps[0]}_latents.h5", "r") as f:
        T = len(f["action"])
    rows = {k: np.full((len(eps), T), np.nan, np.float32) for k in ("latent", "latent_cloth", "cd_pred2gt", "cd_gt2pred", "psnr", "psnr_cloth", "psnr_ring", "lpips")}
    tick = time.time()
    for c0 in range(0, len(eps), a.chunk):
        chunk = eps[c0 : c0 + a.chunk]
        zs, acts, occs = [], [], []
        for e in chunk:
            with h5py.File(f"{LAT}/episode_{e}_latents.h5", "r") as f:
                zs.append(read_dense_z(f)), acts.append(f["action"][:].astype(np.float32)), occs.append(f["obj_occ"][:])
        z = torch.from_numpy(np.stack(zs))  # (B, T, C, nz, ny, nx) on the CPU
        occ = torch.from_numpy(np.stack(occs)).bool()
        surf = [fine_surface(np.load(f"{GT}/episode_{e}.npz")["verts"]).to(device) for e in chunk]
        scenes = [Scene(e, grid["bbox"], device) for e in chunk]
        cond = None
        if model is not None:
            act = (torch.from_numpy(np.stack(acts)).to(device) - amean) / astd
            if cond_fn is not None:
                pr = [np.load(Path(args["prior_dir"]) / f"episode_{e}.npz") for e in chunk]
                px, pv = (torch.from_numpy(np.stack([q[k] for q in pr])) for k in ("x", "v"))
                pg = torch.from_numpy(np.stack([q["grip"] for q in pr])) if "grip" in pr[0] else None
            z_hist = z[:, :n_hist].to(device)
        saved = {e: [] for e in chunk if e in a.save_eps}
        masks = {e: {} for e in chunk}
        for t in range(n_hist, T):
            if model is not None:
                if cond_fn is not None:
                    cond = cond_fn(px[:, t - n_hist : t + 1], pv[:, t - n_hist : t + 1], None if pg is None else pg[:, t - n_hist : t + 1])
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    pred = predict(model, z_hist, act[:, t - n_hist : t], act[:, t : t + 1], cond).float()
                z_hist = torch.cat([z_hist, pred], 1)[:, -n_hist:]
                zt = pred[:, 0]
            else:
                zt = z[:, t].to(device)
            gt = z[:, t].to(device)
            sq = ((zt - gt) ** 2).mean(1)  # (B, nz, ny, nx)
            o = occ[:, t].to(device)
            rows["latent"][c0 : c0 + len(chunk), t] = sq.flatten(1).mean(1).cpu().numpy()
            rows["latent_cloth"][c0 : c0 + len(chunk), t] = ((sq * o).flatten(1).sum(1) / o.flatten(1).sum(1).clamp_min(1)).cpu().numpy()
            for i, e in enumerate(chunk):
                if e in saved:
                    saved[e].append(zt[i].half().cpu().numpy())
            if (t - n_hist) % a.decode_every and t != T - 1:
                continue
            for i, e in enumerate(chunk):
                g = wm.decode(zt[i])
                cloth = g["xyz"][g["cls"] == 0] if g is not None else torch.zeros(0, 3, device=device)
                if len(cloth) > 20000:
                    cloth = cloth[torch.randperm(len(cloth), device=device)[:20000]]
                a2b, b2a = chamfer(cloth, surf[i][t])
                r = dict(cd_pred2gt=a2b * 1000, cd_gt2pred=b2a * 1000)
                rend = [render(g, *scenes[i].cam(c, t)) for c in range(4)]
                box = None
                if a.source == "gt":
                    box = [al > 0.9 for _, al in rend]
                    masks[e][str(t)] = np.packbits(torch.stack(box).cpu().numpy())
                im = [score(rend[c][0], scenes[i], c, t, None if box is None else box[c]) for c in range(4)]
                r.update({k: float(np.nanmean([m[k] for m in im])) for k in im[0]})
                for k, val in r.items():
                    rows[k][c0 + i, t] = val
        for e, zl in saved.items():
            np.save(out / f"latents_ep{e}.npy", np.stack(zl))
        if a.source == "gt":
            Path(MASKS).mkdir(parents=True, exist_ok=True)
            for e, m in masks.items():
                np.savez(f"{MASKS}/episode_{e}.npz", **m)
        print(f"episodes {chunk[0]}..{chunk[-1]} done ({time.time() - tick:.0f} s)", flush=True)
    np.savez(out / "metrics.npz", episodes=np.array(eps), **rows)
    seg = segments(n_hist, T)
    summary = {k: {s: float(np.nanmean(v[:, sl])) for s, sl in seg.items()} for k, v in rows.items()}
    json.dump(summary, open(out / "summary.json", "w"), indent=1)
    print(name)
    for k, v in summary.items():
        print(f"  {k:13s}" + "  ".join(f"{s} {x:.4g}" for s, x in v.items()))


if __name__ == "__main__":
    main()
