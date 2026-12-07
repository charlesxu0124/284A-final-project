"""Fit the cheap solver to the simulated episodes (true vertices) by random search.   python hybrid/calibrate.py --gt <work>/gt"""
import argparse, json, time
from dataclasses import asdict, replace
from pathlib import Path
import numpy as np
import torch
from particle_sim import ClothPrior, Params, rollout, grid_ids


def load(gt, eps):
    z = [np.load(Path(gt) / f"episode_{e}.npz") for e in eps]
    return np.stack([x["verts"] for x in z]), np.stack([x["action"] for x in z]), np.stack([x["pinch"] for x in z])


def score(params, verts, actions, device="cuda"):
    prior = ClothPrior(params, device)
    x, _ = rollout(prior, verts[:, 0], actions)
    gt = torch.as_tensor(verts, device=device)[:, :, prior.ids]
    err = torch.linalg.vector_norm(x - gt, dim=-1)  # (B, T, V)
    if not torch.isfinite(err).all():
        return 1e9, None
    return float(err.mean()), err.mean((0, 2)).cpu().numpy()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--gt", required=True)
    p.add_argument("--n", type=int, default=25)
    p.add_argument("--trials", type=int, default=150)
    p.add_argument("--episodes", type=int, default=60)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    rng = np.random.default_rng(0)
    verts, actions, pinch = load(a.gt, range(0, 180, 180 // a.episodes))
    base = Params(n=a.n, shear=1.7e-4, bend=7.3e-3, damping=30.0, friction=0.28, lag=0.53, attach_radius=0.041)  # best of an earlier search
    t = time.time()
    best_s, curve = score(base, verts, actions)
    print(f"default {best_s * 1000:.2f} mm  ({time.time() - t:.1f} s per evaluation)", flush=True)
    best = base
    for i in range(a.trials):
        scale = 1.0 if i < a.trials // 2 else 0.35
        cand = replace(best,
                       shear=float(best.shear * np.exp(rng.normal(0, 1.5 * scale))),
                       bend=float(best.bend * np.exp(rng.normal(0, 1.5 * scale))),
                       damping=float(np.clip(best.damping * np.exp(rng.normal(0, 0.7 * scale)), 0.01, 300)),
                       friction=float(np.clip(best.friction * np.exp(rng.normal(0, 0.5 * scale)), 0.02, 3)),
                       lag=float(np.clip(best.lag + rng.normal(0, 0.15 * scale), 0.15, 1.0)),
                       attach_radius=float(np.clip(best.attach_radius * np.exp(rng.normal(0, 0.3 * scale)), 0.01, 0.1)))
        s, c = score(cand, verts, actions)
        if s < best_s:
            best, best_s, curve = cand, s, c
            print(f"[{i}] {s * 1000:.2f} mm  {asdict(cand)}", flush=True)
    vv, va, _ = load(a.gt, range(180, 200))
    vs, vc = score(best, vv, va)
    print(f"validation {vs * 1000:.2f} mm; at frames 10/50/100/199: {[round(float(vc[k]) * 1000, 1) for k in (10, 50, 100, 199)]}")
    json.dump(dict(params=asdict(best), train_mm=best_s * 1000, val_mm=vs * 1000, val_curve_mm=(vc * 1000).tolist()), open(a.out, "w"), indent=1)
