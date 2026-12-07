"""Train the 3D World Simulator's dynamics with (or without) the physics prior. Same loop as its scripts/train_dynamics.py.

    python hybrid/train.py --latent-dir $R/latents/train --val-latent-dir $R/latents/val --grid $D/grid.json \
        --prior-dir $W/prior/solver --out-dir $W/runs/solver            # hybrid
    python hybrid/train.py ... --out-dir $W/runs/plain                  # no --prior-dir: the plain world model

--init <plain checkpoint> starts from a trained plain model; the prior's layers start at zero, so training starts at exactly
that model.
"""
import argparse, json, random, sys, os, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.environ.get("WS_ROOT", "/home/jimmy/robopil/jimmy/3dws_final"))
from models.dynamics_coarse3d import CoarseDynamics3D
from data import HybridSeq
from model import HybridDynamics
from particle_sim import ClothPrior, Params
from raster import rasterize, channels, grip_blobs

MAX_HIST_NOISE, INFER_HIST_NOISE, DISCOUNT = 0.4, 0.1, 0.95


def build(args, device):
    kw = dict(latent_channels=8, action_dim=14, n_history=args["n_history"], n_future=1, width=56, action_emb_dim=128, n_levels=3, film=True)
    if args.get("prior_dir"):
        return HybridDynamics(channels(args["channels"]), inject=args.get("inject", "input"), **kw).to(device)
    return CoarseDynamics3D(**kw).to(device)


class Cond:
    """Rasterises a window's prior particles on the GPU: (B, S, V, 3) -> (B, S, P, nz, ny, nx)."""

    def __init__(self, args, device):
        g = json.load(open(args["grid"]))
        self.bbox, self.dims, self.names = g["bbox"], g["grid"], tuple(args["channels"])
        self.uv = {}
        self.device = device

    def __call__(self, x, v, g=None):
        B, S, V, _ = x.shape
        if V not in self.uv:
            n = int(round(V**0.5))
            u = torch.linspace(0, 1, n, device=self.device)
            self.uv[V] = torch.stack(torch.meshgrid(u, u, indexing="ij"), -1).reshape(-1, 2)
        c = rasterize(x.flatten(0, 1).to(self.device), v.flatten(0, 1).to(self.device), self.uv[V], self.bbox, self.dims, self.names)
        if "grip" in self.names:
            c = torch.cat((c, grip_blobs(g.flatten(0, 1).to(self.device), self.bbox, self.dims)), 1)
        return c.reshape(B, S, *c.shape[1:])


def run(model, z_hist, z_next, act_hist, act_next, ns_hist, cond):
    B = z_hist.shape[0]
    noise = torch.cat([ns_hist, torch.ones(B, 1, device=z_hist.device)], 1)
    actions = torch.cat([act_hist, act_next], 1).permute(1, 0, 2)
    z = torch.cat([z_hist, z_next], 1)
    if cond is None:
        return model(z, actions, noise_std=noise)[:, -1:]
    return model(z, actions, noise_std=noise, cond=cond)[:, -1:]


def predict_train(model, z_hist, act_hist, act_next, cond):
    B, n = z_hist.shape[:2]
    ns = torch.rand(B, n, device=z_hist.device) * MAX_HIST_NOISE
    noisy = z_hist + torch.randn_like(z_hist) * ns[:, :, None, None, None, None]
    return run(model, noisy, torch.randn_like(z_hist[:, :1]), act_hist, act_next, ns, cond)


@torch.no_grad()
def predict(model, z_hist, act_hist, act_next, cond, hist_noise=INFER_HIST_NOISE):
    B, n = z_hist.shape[:2]
    return run(model, z_hist, torch.randn_like(z_hist[:, :1]), act_hist, act_next, torch.full((B, n), hist_noise, device=z_hist.device), cond)


def weighted_mse(pred, gt, w):
    sq = (pred - gt) ** 2
    return (sq * w).sum() / w.expand_as(sq).sum().clamp(min=1.0)


def validate(model, loader, n_hist, max_ar, val_iters, device, cond_fn):
    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for bi, batch in enumerate(loader):
            if bi >= val_iters:
                break
            z, act = batch["z_seq"].to(device), batch["actions"].to(device)
            cond = cond_fn(batch["prior_x"], batch["prior_v"], batch.get("prior_g")) if cond_fn else None
            z_hist = z[:, :n_hist]
            for step in range(1 + max_ar):
                t = n_hist + step
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    pred = predict(model, z_hist, act[:, t - n_hist : t], act[:, t : t + 1], None if cond is None else cond[:, t - n_hist : t + 1])
                pred = pred.float()
                total += F.mse_loss(pred, z[:, t : t + 1]).item()
                n += 1
                z_hist = torch.cat([z_hist, pred], 1)[:, -n_hist:]
    return total / max(n, 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--latent-dir", required=True)
    p.add_argument("--val-latent-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--grid", required=True)
    p.add_argument("--prior-dir", default=None)
    p.add_argument("--channels", nargs="+", default=["occ", "vel", "uv", "four"])
    p.add_argument("--inject", default="input", choices=("input", "deep"))
    p.add_argument("--n-history", type=int, default=4)
    p.add_argument("--ar-schedule", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6])
    p.add_argument("--ar-schedule-epochs", type=int, nargs="+", default=[10, 20, 30, 40, 50, 80])
    p.add_argument("--object-alpha", type=float, default=20.0)
    p.add_argument("--lr", type=float, default=8e-5)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--iters", type=int, default=300)
    p.add_argument("--val-iters", type=int, default=20)
    p.add_argument("--num-workers", type=int, default=6)
    p.add_argument("--save-interval", type=int, default=5)
    p.add_argument("--resume", default=None)
    p.add_argument("--init", default=None)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    random.seed(a.seed), np.random.seed(a.seed), torch.manual_seed(a.seed)
    device = "cuda"
    out = Path(a.out_dir)
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    n_hist, seq_len = a.n_history, a.n_history + 1 + max(a.ar_schedule)
    if a.init or a.resume:
        ck0 = torch.load(a.init or a.resume, map_location="cpu", weights_only=False)
        amean, astd = np.asarray(ck0["action_mean"], np.float32), np.asarray(ck0["action_std"], np.float32)
    else:
        amean, astd = HybridSeq(a.latent_dir, seq_len).compute_action_norm_params()
    train_ds = HybridSeq(a.latent_dir, seq_len, a.prior_dir, action_mean=amean, action_std=astd)
    val_ds = HybridSeq(a.val_latent_dir, seq_len, a.prior_dir, action_mean=amean, action_std=astd)
    train_loader = DataLoader(train_ds, batch_size=a.batch_size, shuffle=True, num_workers=a.num_workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=a.batch_size, shuffle=True, num_workers=a.num_workers, drop_last=True, generator=torch.Generator().manual_seed(0))
    args = vars(a)
    raw = build(args, device)
    cond_fn = Cond(args, device) if a.prior_dir else None
    model = torch.compile(raw)
    opt = torch.optim.AdamW(raw.parameters(), lr=a.lr, weight_decay=0.0001)
    start, best = 0, float("inf")
    if a.resume:
        raw.load_state_dict(ck0["model_state_dict"])
        opt.load_state_dict(ck0["optimizer_state_dict"])
        start, best = ck0["epoch"] + 1, ck0["best_val"]
    elif a.init:
        missing, unexpected = raw.load_state_dict({k.replace("_orig_mod.", ""): v for k, v in ck0["model_state_dict"].items()}, strict=False)
        print("init from", a.init, "new layers:", missing, "unused:", unexpected, flush=True)
    for epoch in range(start, a.ar_schedule_epochs[-1]):
        model.train()
        tick = time.time()
        max_ar = next((ar for end, ar in zip(a.ar_schedule_epochs, a.ar_schedule) if epoch < end), a.ar_schedule[-1])
        total, it = 0.0, iter(train_loader)
        for _ in range(a.iters):
            try:
                batch = next(it)
            except StopIteration:
                it = iter(train_loader)
                batch = next(it)
            z, act = batch["z_seq"].to(device, non_blocking=True), batch["actions"].to(device, non_blocking=True)
            w = 1.0 + (a.object_alpha - 1.0) * batch["obj_occ"].to(device, non_blocking=True)
            with torch.no_grad():
                cond = cond_fn(batch["prior_x"], batch["prior_v"], batch.get("prior_g")) if cond_fn else None
            opt.zero_grad()
            z_hist = z[:, :n_hist].clone()
            for ar in range(1 + max_ar):
                t = n_hist + ar
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    pred = predict_train(model, z_hist, act[:, t - n_hist : t], act[:, t : t + 1], None if cond is None else cond[:, t - n_hist : t + 1])
                pred = pred.float()
                loss = DISCOUNT**ar * weighted_mse(pred[:, 0], z[:, t], w[:, t].unsqueeze(1))
                loss.backward()
                total += loss.item()
                z_hist = torch.cat([z_hist, pred.detach()], 1)[:, -n_hist:]
            torch.nn.utils.clip_grad_norm_(raw.parameters(), 10.0)
            opt.step()
        val = validate(raw, val_loader, n_hist, max_ar, a.val_iters, device, cond_fn)
        print(f"[ep {epoch}] ar {max_ar} train {total / a.iters:.5f} val {val:.5f}  ({time.time() - tick:.0f} s)", flush=True)
        ck = dict(model_state_dict=raw.state_dict(), optimizer_state_dict=opt.state_dict(), epoch=epoch, best_val=best, action_mean=amean, action_std=astd, args=args)
        torch.save(ck, out / "checkpoints" / "latest.pth")
        if val < best:
            best = ck["best_val"] = val
            torch.save(ck, out / "checkpoints" / "best.pth")
        if (epoch + 1) % a.save_interval == 0:
            torch.save(ck, out / "checkpoints" / f"model_{epoch}.pth")


if __name__ == "__main__":
    main()
