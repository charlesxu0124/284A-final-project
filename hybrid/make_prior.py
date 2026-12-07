"""Cloth particles of every episode from one source, saved as prior/<name>/episode_<E>.npz with x, v (T, V, 3).

    python hybrid/make_prior.py --gt <work>/gt --out <work>/prior/solver --params <work>/prior_n25.json    # the cheap solver, open loop from frame 0
    python hybrid/make_prior.py --gt <work>/gt --out <work>/prior/oracle --oracle                          # the true cloth (upper bound)

Solver options (ablations): --n 13 (coarser cloth), --scale-bend 10, --no-grasp, --lag 1.0, ...
"""
import argparse, json
from dataclasses import replace
from pathlib import Path
import numpy as np
import torch
from particle_sim import ClothPrior, Params, rollout, FRAME_DT

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--gt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--params", default=None)
    p.add_argument("--oracle", action="store_true")
    p.add_argument("--n", type=int, default=None)
    p.add_argument("--set", nargs="*", default=[], help="override solver parameters, e.g. friction=0.1 attach_radius=0")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    eps = sorted(int(f.stem.split("_")[1]) for f in Path(a.gt).glob("episode_*.npz"))
    z = [np.load(Path(a.gt) / f"episode_{e}.npz") for e in eps]
    verts, actions = np.stack([x["verts"] for x in z]), np.stack([x["action"] for x in z])
    if a.oracle:
        x = verts
        v = np.zeros_like(x)
        v[:, 1:] = (x[:, 1:] - x[:, :-1]) / FRAME_DT
        meta = dict(source="oracle")
    else:
        params = Params(**json.load(open(a.params))["params"]) if a.params else Params()
        over = {k: type(getattr(params, k))(float(val)) for k, val in (s.split("=") for s in a.set)}
        if a.n:
            over["n"] = a.n
        params = replace(params, **over)
        prior = ClothPrior(params, "cuda")
        xs, vs = rollout(prior, verts[:, 0], actions)
        x, v = xs.cpu().numpy(), vs.cpu().numpy()
        gt = verts[:, :, prior.ids.cpu().numpy()]
        err = np.linalg.norm(x - gt, axis=-1)
        val = np.array(eps) >= 180
        meta = dict(source="solver", params=vars(params), train_mm=float(err[~val].mean() * 1000), val_mm=float(err[val].mean() * 1000),
                    val_last_mm=float(err[val][:, -1].mean() * 1000))
        print(meta)
    for i, e in enumerate(eps):
        np.savez(out / f"episode_{e}.npz", x=x[i].astype(np.float32), v=v[i].astype(np.float32))
    json.dump(meta, open(out / "meta.json", "w"), indent=1)
