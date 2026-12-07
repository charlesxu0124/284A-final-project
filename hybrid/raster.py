"""Draw the prior's cloth particles into the world model's voxel grid.

Channels per voxel (all zero where there is no cloth):
    occ   1   how much cloth is in the cell (a flat sheet gives about 1)
    vel   3   mean particle velocity, m/s
    uv    2   mean material coordinate in [-1, 1]: which part of the cloth this is
    four  4   sin and cos of the material coordinate at the period of the printed pattern
    grip  4   per gripper a blob at its (lagged) commanded position, and the same blob where the gripper is closed
"""
import math
import torch
import torch.nn.functional as F

SETS = dict(occ=1, vel=3, uv=2, four=4, grip=4)
PATTERN = 4.0  # the cloth texture repeats 4 times per side
SIDE = 0.30  # side of the cloth, m


def channels(names):
    return sum(SETS[n] for n in names)


def rasterize(x, v, uv, bbox, dims, names=("occ", "vel", "uv", "four"), fine=73):
    """x, v (N, V, 3) particles of an n x n grid, uv (V, 2) in [0, 1]; bbox (6,) x0 x1 y0 y1 z0 z1; dims (nx, ny, nz).
    -> (N, P, nz, ny, nx)"""
    N, V, _ = x.shape
    n = int(round(math.sqrt(V)))
    feat = torch.cat((x, v, uv[None].expand(N, -1, -1)), -1).reshape(N, n, n, 8).permute(0, 3, 1, 2)
    if fine > n:  # the particles are sparser than the voxels: fill the sheet in between them
        feat = F.interpolate(feat, size=(fine, fine), mode="bilinear", align_corners=True)
    feat = feat.flatten(2).permute(0, 2, 1)  # (N, M, 8)
    M = feat.shape[1]
    nx, ny, nz = dims
    lo = x.new_tensor([bbox[0], bbox[2], bbox[4]])
    size = x.new_tensor([(bbox[1] - bbox[0]) / nx, (bbox[3] - bbox[2]) / ny, (bbox[5] - bbox[4]) / nz])
    g = (feat[..., :3] - lo) / size - 0.5  # continuous cell coordinates
    g0 = torch.floor(g)
    f = g - g0
    g0 = g0.long()
    area = SIDE**2 / (M * size[0] * size[1])  # one over the particles per cell of a flat sheet
    names = [k for k in names if k != "grip"]
    attrs = [torch.ones(N, M, 1, device=x.device)]
    u = feat[..., 6:8]
    if "vel" in names:
        attrs.append(feat[..., 3:6])
    if "uv" in names:
        attrs.append(2 * u - 1)
    if "four" in names:
        ang = 2 * math.pi * PATTERN / 2 * u  # one checker period is two squares
        attrs.append(torch.cat((ang.sin(), ang.cos()), -1))
    a = torch.cat(attrs, -1)  # (N, M, A)
    A = a.shape[-1]
    out = x.new_zeros(N, nz * ny * nx, A)
    for dz in (0, 1):
        for dy in (0, 1):
            for dx in (0, 1):
                ix, iy, iz = g0[..., 0] + dx, g0[..., 1] + dy, g0[..., 2] + dz
                w = (f[..., 0] if dx else 1 - f[..., 0]) * (f[..., 1] if dy else 1 - f[..., 1]) * (f[..., 2] if dz else 1 - f[..., 2])
                ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny) & (iz >= 0) & (iz < nz)
                flat = ((iz.clamp(0, nz - 1) * ny + iy.clamp(0, ny - 1)) * nx + ix.clamp(0, nx - 1))
                out.scatter_add_(1, flat[..., None].expand(-1, -1, A), a * (w * ok)[..., None])
    wsum = out[..., :1]
    mean = out[..., 1:] / wsum.clamp_min(1e-6)
    occ = (wsum * area).clamp(0, 2)
    parts = [occ] if "occ" in names else []
    parts.append(mean * (wsum > 1e-6))
    return torch.cat(parts, -1).permute(0, 2, 1).reshape(N, -1, nz, ny, nx)


def grip_blobs(g, bbox, dims, sigma=1.5):
    """g (N, 2, 4): per gripper x y z and closed (0 or 1) -> (N, 4, nz, ny, nx)."""
    nx, ny, nz = dims
    lo = g.new_tensor([bbox[0], bbox[2], bbox[4]])
    size = g.new_tensor([(bbox[1] - bbox[0]) / nx, (bbox[3] - bbox[2]) / ny, (bbox[5] - bbox[4]) / nz])
    zz, yy, xx = torch.meshgrid(torch.arange(nz, device=g.device), torch.arange(ny, device=g.device), torch.arange(nx, device=g.device), indexing="ij")
    cells = torch.stack((xx, yy, zz), -1).float()
    out = []
    for arm in range(2):
        c = (g[:, arm, :3] - lo) / size - 0.5
        heat = torch.exp(-((cells[None] - c[:, None, None, None]) ** 2).sum(-1) / (2 * sigma**2))
        out += [heat, heat * g[:, arm, 3, None, None, None]]
    return torch.stack(out, 1)
