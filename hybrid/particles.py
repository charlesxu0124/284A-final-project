"""Particle baselines on the simulated folds, trained on the true vertex tracks.

    spring   the calibrated cheap solver alone (particle_sim.py): pure physics on particles
    pgrd     the solver plus a learned velocity correction per particle, as in PGRD (Patel et al. 2026): the network sees the
             current state, the previous state and the solver's prediction, its last layer starts at zero, held particles get
             no correction, and it is trained on rollouts that feed back its own predictions
    learned  the same network on top of plain inertia (no springs): a learned-only particle model

This is our implementation on a fixed 25 x 25 mesh (a convolutional network over the vertex grid), not the authors' code.
All three get the same inputs as the world models: the cloth at the first frame and the commanded actions.

    python hybrid/particles.py --mode pgrd --out <work>/particles/pgrd          # train + roll out the held-out episodes
    python hybrid/particles.py --mode spring --out <work>/particles/spring      # no training
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from particle_sim import ClothPrior, Params, FRAME_DT

N = 25
MAX_DV = 0.3  # largest velocity correction, m/s (3 cm per frame)


class Correction(nn.Module):
    def __init__(self, width=96, cin=30):
        super().__init__()
        self.inp = nn.Conv2d(cin, width, 3, padding=1)
        self.blocks = nn.ModuleList()
        for d in (1, 1, 2, 2, 4, 4, 1, 1):
            self.blocks.append(nn.Sequential(nn.GroupNorm(8, width), nn.SiLU(), nn.Conv2d(width, width, 3, padding=d, dilation=d),
                                             nn.GroupNorm(8, width), nn.SiLU(), nn.Conv2d(width, width, 3, padding=1)))
        self.out = nn.Sequential(nn.GroupNorm(8, width), nn.SiLU(), nn.Conv2d(width, 3, 1))
        nn.init.zeros_(self.out[-1].weight), nn.init.zeros_(self.out[-1].bias)  # start at the solver's prediction

    def forward(self, f):
        h = self.inp(f)
        for b in self.blocks:
            h = h + b(h)
        return self.out(h)


class ParticleModel:
    def __init__(self, mode, params, device="cuda"):
        self.mode, self.device = mode, device
        self.sim = ClothPrior(params, device)
        self.net = Correction().to(device) if mode != "spring" else None

    def start(self, verts0, action0):
        a = torch.as_tensor(action0, dtype=torch.float32, device=self.device)
        self.sim.reset(verts0, torch.stack((a[:, 0:3], a[:, 7:10]), 1))
        self.prev = (self.sim.x.clone(), self.sim.v.clone())

    def detach(self):
        self.sim.x, self.sim.v = self.sim.x.detach(), self.sim.v.detach()
        self.prev = tuple(t.detach() for t in self.prev)

    def step(self, action):
        sim = self.sim
        x, v = sim.x, sim.v
        if self.mode == "learned":  # inertia and the grippers only; the solver still decides which particle is held
            state = sim.state()
            sim.step(action)
            held, grip = sim.held, sim.grip
            x_sim, v_sim = x.detach() + v.detach() * FRAME_DT, v.detach().clone()
            has = held >= 0
            bi = torch.arange(sim.B, device=self.device)[:, None].expand(-1, 2)
            x_sim[bi[has], held[has]] = grip[has]
        else:
            x_sim, v_sim = sim.step(action)
        if self.net is None:
            self.prev = (x, v)
            return x_sim
        B = sim.B
        c = x.detach().mean(1, keepdim=True) * x.new_tensor([1.0, 1.0, 0.0])
        free = torch.ones(B, N * N, device=self.device)
        hmap = torch.zeros(B, 2, N * N, device=self.device)
        for arm in range(2):
            has = sim.held[:, arm] >= 0
            hmap[has, arm, sim.held[has, arm]] = 1.0
            free[has, sim.held[has, arm]] = 0.0
        grip = torch.cat([torch.cat((sim.grip[:, arm, None] - x.detach(), sim.closed[:, arm, None, None].float().expand(-1, N * N, 1)), -1) for arm in range(2)], -1)
        f = torch.cat((x - c, v, self.prev[0] - c, self.prev[1], x_sim - c, v_sim, sim.uv[None].expand(B, -1, -1), grip, hmap.permute(0, 2, 1)), -1)
        dv = self.net(f.reshape(B, N, N, -1).permute(0, 3, 1, 2)).permute(0, 2, 3, 1).reshape(B, N * N, 3)
        dv = MAX_DV * torch.tanh(dv / MAX_DV) * free[..., None]  # a bounded correction keeps long rollouts stable
        x_new = x_sim + FRAME_DT * dv
        x_new = torch.cat((x_new[..., :2], x_new[..., 2:].clamp_min(sim.p.table_z)), -1)
        v_new = v_sim + (x_new - x_sim) / FRAME_DT
        self.prev = (x, v)
        sim.x, sim.v = x_new, v_new
        return x_new


def load(gt, eps):
    z = [np.load(Path(gt) / f"episode_{e}.npz") for e in eps]
    return torch.from_numpy(np.stack([x["verts"] for x in z])), torch.from_numpy(np.stack([x["action"] for x in z]))


@torch.no_grad()
def rollout(model, verts, actions):
    model.start(verts[:, 0], actions[:, 0])
    xs = [model.sim.x.clone()]
    for t in range(1, actions.shape[1]):
        xs.append(model.step(actions[:, t]).clone())
    return torch.stack(xs, 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True, choices=("spring", "pgrd", "learned"))
    p.add_argument("--gt", default="/home/jimmy/robopil/jimmy/sim_distill/hybrid/gt")
    p.add_argument("--params", default="/home/jimmy/robopil/jimmy/sim_distill/hybrid/prior_n25.json")
    p.add_argument("--out", required=True)
    p.add_argument("--passes", type=int, default=300)
    p.add_argument("--window", type=int, default=6)
    p.add_argument("--batch", type=int, default=90)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--reset-prob", type=float, default=0.3)
    a = p.parse_args()
    torch.manual_seed(0)
    dev = "cuda"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    params = Params(**json.load(open(a.params))["params"])
    model = ParticleModel(a.mode, params, dev)
    tv, ta = load(a.gt, range(180))
    vv, va = load(a.gt, range(180, 200))
    tv, ta, vv, va = tv.to(dev), ta.to(dev), vv.to(dev), va.to(dev)
    log = []
    if model.net is not None:
        opt = torch.optim.AdamW(model.net.parameters(), lr=a.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.passes)
        T = ta.shape[1]
        gv = torch.zeros_like(tv)
        gv[:, 1:] = (tv[:, 1:] - tv[:, :-1]) / FRAME_DT
        best = 1e9
        for ep in range(a.passes):
            tick, tot, cnt = time.time(), 0.0, 0
            perm = torch.randperm(len(tv), device=dev)
            for b0 in range(0, len(tv), a.batch):
                idx = perm[b0 : b0 + a.batch]
                v, ac, vel = tv[idx], ta[idx], gv[idx]
                model.start(v[:, 0], ac[:, 0])
                loss = 0.0
                for t in range(1, T):
                    x = model.step(ac[:, t])
                    loss = loss + ((x - v[:, t]) ** 2).sum(-1).mean()
                    if t % a.window == 0 or t == T - 1:
                        opt.zero_grad()
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.net.parameters(), 1.0)
                        opt.step()
                        tot, cnt = tot + float(loss.detach()), cnt + 1
                        loss = 0.0
                        model.detach()
                        r = torch.rand(len(idx), device=dev) < a.reset_prob  # some rollouts restart from the true cloth
                        model.sim.x = torch.where(r[:, None, None], v[:, t], model.sim.x)
                        model.sim.v = torch.where(r[:, None, None], vel[:, t], model.sim.v)
            sched.step()
            if ep % 5 == 0 or ep == a.passes - 1:
                model.net.eval()
                err = torch.linalg.vector_norm(rollout(model, vv, va) - vv, dim=-1).mean().item() * 1000
                model.net.train()
                log.append(dict(pass_=ep, train=tot / cnt, val_mm=err))
                print(f"[{ep}] train {tot / cnt:.6f}  val {err:.2f} mm  ({time.time() - tick:.0f} s per pass)", flush=True)
                if err < best:
                    best = err
                    torch.save(model.net.state_dict(), out / "net.pt")
        model.net.load_state_dict(torch.load(out / "net.pt"))
        model.net.eval()
    x = rollout(model, vv, va)
    err = torch.linalg.vector_norm(x - vv, dim=-1)  # (20, 200, 625)
    np.savez(out / "rollout.npz", episodes=np.arange(180, 200), x=x.cpu().numpy().astype(np.float32), mde_mm=(err.mean(-1) * 1000).cpu().numpy())
    json.dump(dict(mode=a.mode, val_mde_mm=float(err.mean() * 1000), val_last_mm=float(err[:, -1].mean() * 1000), log=log), open(out / "summary.json", "w"), indent=1)
    print(a.mode, f"held-out mean vertex error {err.mean() * 1000:.2f} mm, last frame {err[:, -1].mean() * 1000:.2f} mm")


if __name__ == "__main__":
    main()
