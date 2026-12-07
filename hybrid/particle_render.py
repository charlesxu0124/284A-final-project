"""Draw a particle rollout the way PGRD does: Gaussians fitted at the first frame ride on the particles with fixed colours.

    cloth    the autoencoder's cloth Gaussians of the first frame, each tied to the nearest point of the particle sheet and
             carried (and rotated) with that point's local frame
    robot    given: the robot Gaussians of the true frame (a particle model of the cloth does not predict the robot)
    scene    a static image of the empty table from each camera, rendered once by the simulator

So the picture has the right robot and a perfect static background, and whatever the cloth does to the light (its shadow on
the table, its own shading as it turns) is missing by construction.
"""
import os, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

FINE = 73
ARM_Z = 0.012  # non-cloth Gaussians above this height are the robot; below it, the table


def frames_of(x):
    """Particles (25*25, 3) -> fine sheet points (FINE*FINE, 3) and their local frames (FINE*FINE, 3, 3) (columns: two tangents, normal)."""
    g = x.reshape(1, 25, 25, 3).permute(0, 3, 1, 2)
    p = F.interpolate(g, size=(FINE, FINE), mode="bilinear", align_corners=True)[0].permute(1, 2, 0)
    tu = torch.gradient(p, dim=0)[0]
    tv = torch.gradient(p, dim=1)[0]
    e0 = F.normalize(tu, dim=-1)
    n = F.normalize(torch.cross(e0, tv, dim=-1), dim=-1)
    e1 = torch.cross(n, e0, dim=-1)
    return p.reshape(-1, 3), torch.stack((e0, e1, n), -1).reshape(-1, 3, 3)


def quat_to_mat(q):
    w, x, y, z = F.normalize(q, dim=-1).unbind(-1)
    return torch.stack((1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)), -1).reshape(-1, 3, 3)


def mat_to_quat(m):
    t = m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2]
    q = torch.stack((1 + t, 1 + m[:, 0, 0] - m[:, 1, 1] - m[:, 2, 2], 1 - m[:, 0, 0] + m[:, 1, 1] - m[:, 2, 2], 1 - m[:, 0, 0] - m[:, 1, 1] + m[:, 2, 2]), -1).clamp_min(1e-8).sqrt() / 2
    k = q.argmax(-1)
    w = torch.stack((m[:, 2, 1] - m[:, 1, 2], m[:, 0, 2] - m[:, 2, 0], m[:, 1, 0] - m[:, 0, 1]), -1)
    s = torch.stack((m[:, 1, 0] + m[:, 0, 1], m[:, 0, 2] + m[:, 2, 0], m[:, 2, 1] + m[:, 1, 2]), -1)  # xy, xz, yz
    out = torch.empty_like(q)
    c = [torch.stack((q[:, 0], w[:, 0] / (4 * q[:, 0]), w[:, 1] / (4 * q[:, 0]), w[:, 2] / (4 * q[:, 0])), -1),
         torch.stack((w[:, 0] / (4 * q[:, 1]), q[:, 1], s[:, 0] / (4 * q[:, 1]), s[:, 1] / (4 * q[:, 1])), -1),
         torch.stack((w[:, 1] / (4 * q[:, 2]), s[:, 0] / (4 * q[:, 2]), q[:, 2], s[:, 2] / (4 * q[:, 2])), -1),
         torch.stack((w[:, 2] / (4 * q[:, 3]), s[:, 1] / (4 * q[:, 3]), s[:, 2] / (4 * q[:, 3]), q[:, 3]), -1)]
    for i in range(4):
        out[k == i] = c[i][k == i]
    return F.normalize(out, dim=-1)


class BoundCloth:
    """The first frame's cloth Gaussians tied to the particle sheet."""

    def __init__(self, g0, x0):
        keep = g0["cls"] == 0
        self.g = {k: v[keep] for k, v in g0.items() if k in ("xyz", "scale", "opacity", "rgb01", "quat")}
        p, R = frames_of(x0)
        self.k = torch.cdist(self.g["xyz"][None], p[None])[0].argmin(1)
        Rk = R[self.k]
        self.offset = torch.einsum("nji,nj->ni", Rk, self.g["xyz"] - p[self.k])
        self.local = Rk.transpose(1, 2) @ quat_to_mat(self.g["quat"])

    def at(self, x):
        p, R = frames_of(x)
        Rk = R[self.k]
        return dict(self.g, xyz=p[self.k] + torch.einsum("nij,nj->ni", Rk, self.offset), quat=mat_to_quat(Rk @ self.local))


def robot_of(g):
    keep = (g["cls"] != 0) & (g["xyz"][:, 2] > ARM_Z)
    return {k: v[keep] for k, v in g.items() if k in ("xyz", "scale", "opacity", "rgb01", "quat")}


def empty_table_plates(path):
    """(4, 480, 640, 3) uint8: each camera's view of the table with no cloth and no robot, rendered by the simulator (cached)."""
    if Path(path).exists():
        return np.load(path)
    os.environ.setdefault("MUJOCO_GL", "egl")
    sys.path.insert(0, os.environ.get("WS_ROOT", "/home/jimmy/robopil/jimmy/3dws_final"))
    import mujoco
    from sim import cloth_arms as ca
    m, arms = ca.build("fold")
    m.geom_rgba[[i for i in range(m.ngeom) if mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) != "table"], 3] = 0.0
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    r = mujoco.Renderer(m, ca.H, ca.W)
    opt = mujoco.MjvOption()
    for flag in (mujoco.mjtVisFlag.mjVIS_FLEXVERT, mujoco.mjtVisFlag.mjVIS_FLEXEDGE, mujoco.mjtVisFlag.mjVIS_FLEXFACE, mujoco.mjtVisFlag.mjVIS_FLEXSKIN):
        opt.flags[flag] = 0
    plates = []
    for c in range(len(ca.CAMS)):
        r.update_scene(d, camera=c, scene_option=opt)
        plates.append(r.render().copy())
    np.save(path, np.stack(plates))
    return np.stack(plates)
