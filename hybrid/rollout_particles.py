"""Roll the particle models out on a set of episodes: the particle baselines' rollouts, and the hybrid's prior.

    python hybrid/rollout_particles.py --gt <work>/long/gt --out <work>/long

Writes <out>/particles/<mode>/rollout.npz for spring, pgrd and learned (as particles.py does for the held-out folds), and
<out>/prior/pgrd/episode_<E>.npz with the PGRD-style cloth (x, v) and the gripper hint (grip: per gripper the lag-filtered
commanded position and the commanded closed flag). All of it comes from the first frame's cloth and the actions.
"""
import argparse, json
from pathlib import Path
import numpy as np
import torch
from particle_sim import Params, FRAME_DT
from particles import ParticleModel, load

W = "/home/jimmy/robopil/jimmy/sim_distill/hybrid"


@torch.no_grad()
def rollout(model, verts, actions):
    """-> cloth (B, T, V, 3), gripper hint (B, T, 2, 4)."""
    model.start(verts[:, 0], actions[:, 0])
    hint = lambda: torch.cat((model.sim.grip, model.sim.closed[..., None].float()), -1)
    xs, gs = [model.sim.x.clone()], [hint()]
    for t in range(1, actions.shape[1]):
        xs.append(model.step(actions[:, t]).clone())
        gs.append(hint())
    return torch.stack(xs, 1), torch.stack(gs, 1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--gt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--nets", default=f"{W}/particles")
    p.add_argument("--params", default=f"{W}/prior_n25.json")
    p.add_argument("--episodes", type=int, nargs="*")
    a = p.parse_args()
    eps = a.episodes or sorted(int(f.stem.split("_")[1]) for f in Path(a.gt).glob("episode_*.npz"))
    verts, actions = load(a.gt, eps)
    params = Params(**json.load(open(a.params))["params"])
    for mode in ("spring", "pgrd", "learned"):
        model = ParticleModel(mode, params, "cuda")
        if model.net is not None:
            model.net.load_state_dict(torch.load(Path(a.nets) / mode / "net.pt"))
            model.net.eval()
        x, g = rollout(model, verts.cuda(), actions.cuda())
        x, g = x.cpu(), g.cpu().numpy().astype(np.float32)
        mde = torch.linalg.vector_norm(x - verts, dim=-1).mean(-1).numpy() * 1000  # (B, T)
        d = Path(a.out) / "particles" / mode
        d.mkdir(parents=True, exist_ok=True)
        x = x.numpy().astype(np.float32)
        np.savez(d / "rollout.npz", episodes=np.array(eps), x=x, mde_mm=mde)
        print(mode, "mean vertex error, mm, per 100 frames:", " ".join(f"{mde[:, t:t + 100].mean():.1f}" for t in range(0, mde.shape[1], 100)), flush=True)
        if mode == "pgrd":
            v = np.zeros_like(x)
            v[:, 1:] = (x[:, 1:] - x[:, :-1]) / FRAME_DT
            d = Path(a.out) / "prior" / "pgrd"
            d.mkdir(parents=True, exist_ok=True)
            for i, e in enumerate(eps):
                np.savez(d / f"episode_{e}.npz", x=x[i], v=v[i], grip=g[i])
