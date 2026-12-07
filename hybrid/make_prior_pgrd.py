"""Cloth particles of every episode from the PGRD-style model (solver + learned correction), as a prior for the hybrid.

    python hybrid/make_prior_pgrd.py --run <work>/particles/pgrd --out <work>/prior/pgrd

Open-loop rollouts from frame 0, saved like make_prior.py (x, v per episode). Episodes 0-179 trained the correction, so
their rollouts are closer to the truth than the held-out ones (both errors are written to meta.json).
"""
import argparse, json
from pathlib import Path
import numpy as np
import torch
from particle_sim import Params, FRAME_DT
from particles import ParticleModel, load, rollout

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--gt", default="/home/jimmy/robopil/jimmy/sim_distill/hybrid/gt")
    p.add_argument("--params", default="/home/jimmy/robopil/jimmy/sim_distill/hybrid/prior_n25.json")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model = ParticleModel("pgrd", Params(**json.load(open(a.params))["params"]), "cuda")
    model.net.load_state_dict(torch.load(Path(a.run) / "net.pt"))
    model.net.eval()
    verts, actions = load(a.gt, range(200))
    xs = torch.cat([rollout(model, verts[i:i + 50].cuda(), actions[i:i + 50].cuda()).cpu() for i in range(0, 200, 50)])
    err = torch.linalg.vector_norm(xs - verts, dim=-1)
    x = xs.numpy().astype(np.float32)
    v = np.zeros_like(x)
    v[:, 1:] = (x[:, 1:] - x[:, :-1]) / FRAME_DT
    for e in range(200):
        np.savez(out / f"episode_{e}.npz", x=x[e], v=v[e])
    meta = dict(source="pgrd", train_mm=float(err[:180].mean() * 1000), val_mm=float(err[180:].mean() * 1000), val_last_mm=float(err[180:, -1].mean() * 1000))
    json.dump(meta, open(out / "meta.json", "w"), indent=1)
    print(meta)
