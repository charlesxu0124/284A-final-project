"""A cheap batched cloth solver driven by the world model's actions: the physics prior of the hybrid.

XPBD distance constraints on an n x n grid of particles (stretch, shear, two-hop bending), a table plane with friction and
two grippers. A gripper that closes ties the nearest particle to its (lagged) commanded position until it opens. There is
no self-contact: the cloth passes through itself. One simulated frame is 0.1 s.

    action (14,) = per arm [commanded x y z, 0 0 0, closed]
"""
from dataclasses import dataclass, asdict
import numpy as np
import torch

FULL_N, SPACING, FRAME_DT = 25, 0.0125, 0.1


@dataclass
class Params:
    n: int = 25                # particles per side (25 = the simulated cloth; 13 and 7 subsample it)
    substeps: int = 10
    iters: int = 2
    stretch: float = 0.0       # XPBD compliance of the stretch springs (0 = rigid)
    shear: float = 1e-3
    bend: float = 1.0
    damping: float = 1.0       # velocity damping rate, 1/s
    friction: float = 0.6
    table_z: float = 0.004
    lag: float = 0.6           # the gripper moves this fraction of the way to its command per frame
    attach_radius: float = 0.04
    gravity: float = 9.81


def grid_ids(n):
    """Indices of the n x n subsample in the full 25 x 25 vertex list (flexcomp order: i along x, j along y)."""
    step = (FULL_N - 1) // (n - 1)
    assert step * (n - 1) == FULL_N - 1, "n must be 25, 13, 9, 7, 5 or 4"
    i = np.arange(0, FULL_N, step)
    return (i[:, None] * FULL_N + i[None]).ravel()


def springs(n):
    v = np.arange(n * n).reshape(n, n)
    pairs = lambda a, b: np.column_stack((a.ravel(), b.ravel()))
    stretch = np.concatenate((pairs(v[:, :-1], v[:, 1:]), pairs(v[:-1], v[1:])))
    shear = np.concatenate((pairs(v[:-1, :-1], v[1:, 1:]), pairs(v[:-1, 1:], v[1:, :-1])))
    bend = np.concatenate((pairs(v[:, :-2], v[:, 2:]), pairs(v[:-2], v[2:])))
    return stretch, shear, bend


def colour(edges, n_vert):
    """Greedy edge colouring: groups of edges that share no vertex."""
    used = [set() for _ in range(n_vert)]
    groups = []
    for e, (a, b) in enumerate(edges):
        c = 0
        while c in used[a] or c in used[b]:
            c += 1
        used[a].add(c), used[b].add(c)
        while len(groups) <= c:
            groups.append([])
        groups[c].append(e)
    return [np.array(g) for g in groups]


class ClothPrior:
    def __init__(self, params=None, device="cuda"):
        self.p = p = params or Params()
        self.device = device
        n = p.n
        self.ids = torch.as_tensor(grid_ids(n), device=device)
        step = (FULL_N - 1) // (n - 1)
        u = np.stack(np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n), indexing="ij"), -1).reshape(-1, 2)
        self.uv = torch.as_tensor(u, dtype=torch.float32, device=device)  # material coordinates of each particle
        rest = u * (FULL_N - 1) * SPACING
        self.groups = []
        for kind, edges in zip(("stretch", "shear", "bend"), springs(n)):
            length = np.linalg.norm(rest[edges[:, 0]] - rest[edges[:, 1]], axis=1)
            for g in colour(edges, n * n):
                self.groups.append((torch.as_tensor(edges[g, 0], device=device), torch.as_tensor(edges[g, 1], device=device),
                                    torch.as_tensor(length[g], dtype=torch.float32, device=device), float(getattr(p, kind))))

    def reset(self, verts0, cmd0):
        """verts0 (B, 625, 3) or (B, n*n, 3): the cloth at the first frame; cmd0 (B, 2, 3): the first commanded positions."""
        x = torch.as_tensor(verts0, dtype=torch.float32, device=self.device)
        self.x = (x[:, self.ids] if x.shape[1] == FULL_N**2 else x).clone()
        self.v = torch.zeros_like(self.x)
        self.B = len(self.x)
        self.grip = torch.as_tensor(cmd0, dtype=torch.float32, device=self.device).clone()
        self.held = torch.full((self.B, 2), -1, dtype=torch.long, device=self.device)
        self.closed = torch.zeros((self.B, 2), dtype=torch.bool, device=self.device)

    def state(self):
        return dict(x=self.x.clone(), v=self.v.clone(), grip=self.grip.clone(), held=self.held.clone(), closed=self.closed.clone())

    def load(self, s):
        self.x, self.v, self.grip, self.held, self.closed = (s[k].clone() for k in ("x", "v", "grip", "held", "closed"))
        self.B = len(self.x)

    @torch.no_grad()
    def step(self, action):
        """action (B, 14) raw. Advances one frame. -> positions (B, n*n, 3), velocities (B, n*n, 3)."""
        p = self.p
        a = torch.as_tensor(action, dtype=torch.float32, device=self.device)
        cmd = torch.stack((a[:, 0:3], a[:, 7:10]), 1)
        closed = torch.stack((a[:, 6], a[:, 13]), 1) > 0.5
        grip_prev = self.grip
        self.grip = grip_new = grip_prev + p.lag * (cmd - grip_prev)
        # a gripper that closes takes the nearest particle; one that opens lets go
        rising = closed & ~self.closed
        dist = torch.linalg.vector_norm(self.x[:, None] - grip_prev[:, :, None], dim=-1)  # (B, 2, V)
        dmin, near = dist.min(-1)
        self.held = torch.where(rising, torch.where(dmin < p.attach_radius, near, torch.full_like(near, -1)), self.held)
        self.held = torch.where(closed, self.held, torch.full_like(self.held, -1))
        self.closed = closed
        has = self.held >= 0
        idx = self.held.clamp(min=0)
        bi = torch.arange(self.B, device=self.device)[:, None].expand(-1, 2)
        w = torch.ones(self.B, self.x.shape[1], device=self.device)
        w[bi[has], idx[has]] = 0.0
        start = self.x[bi, idx]  # (B, 2, 3)
        h = FRAME_DT / p.substeps
        x, v = self.x, self.v
        g = x.new_tensor([0.0, 0.0, -p.gravity])
        damp = float(np.exp(-p.damping * h))
        solve = []
        for left, right, rest, compliance in self.groups:
            wl, wr = w[:, left], w[:, right]
            alpha = compliance / h**2
            solve.append((left, right, rest, wl, wr, alpha, 1.0 / (wl + wr + alpha).clamp_min(1e-9)))
        for s in range(1, p.substeps + 1):
            f = s / p.substeps
            target = start + (grip_new - start) * min(1.0, 2 * f) if False else start + (grip_new - start) * f
            prev = x
            xn = x + (v * damp + g * h) * h * w[..., None]
            xn[bi[has], idx[has]] = target[has]
            lam = [None] * len(solve)
            for it in range(p.iters):
                for k, (left, right, rest, wl, wr, alpha, rec) in enumerate(solve):
                    d = xn[:, right] - xn[:, left]
                    length = torch.linalg.vector_norm(d, dim=-1)
                    if lam[k] is None:
                        lam[k] = torch.zeros_like(length)
                    change = (rest - length - alpha * lam[k]) * rec
                    lam[k] = lam[k] + change
                    corr = d * (change / length.clamp_min(1e-9))[..., None]
                    xn = xn.index_add(1, left, -wl[..., None] * corr).index_add(1, right, wr[..., None] * corr)
            # table: no penetration, Coulomb-like friction on the slip of particles in contact
            pen = (p.table_z - xn[..., 2]).clamp_min(0) * w
            slip = xn[..., :2] - prev[..., :2]
            sd = torch.linalg.vector_norm(slip, dim=-1).clamp_min(1e-9)
            keep = 1.0 - (p.friction * pen / sd).clamp_max(1.0) * (pen > 0)
            touching = (xn[..., 2] <= p.table_z + 1e-4) & (w > 0)
            fr = torch.where(touching, (1.0 - p.friction * p.gravity * h * h / sd).clamp_min(0.0), torch.ones_like(sd))
            xy = prev[..., :2] + slip * torch.minimum(keep, fr)[..., None]
            xn = torch.cat((xy, (xn[..., 2] + pen)[..., None]), -1)
            v = (xn - prev) / h
            x = xn
        self.x, self.v = x, v
        return x, v


@torch.no_grad()
def rollout(prior, verts0, actions, start=0):
    """verts0 (B, V, 3), actions (B, T, 14): frame ``start`` is the given cloth; -> positions, velocities (B, T, n*n, 3)."""
    actions = torch.as_tensor(actions, dtype=torch.float32, device=prior.device)
    a0 = actions[:, start]
    prior.reset(verts0, torch.stack((a0[:, 0:3], a0[:, 7:10]), 1))
    xs, vs = [prior.x.clone()], [prior.v.clone()]
    for t in range(start + 1, actions.shape[1]):
        x, v = prior.step(actions[:, t])
        xs.append(x), vs.append(v)
    return torch.stack(xs, 1), torch.stack(vs, 1)
