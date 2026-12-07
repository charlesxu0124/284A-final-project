"""The 3D World Simulator's dynamics model with a physics prior drawn into its voxel grid.

Every frame slot (the history frames and the frame to predict) gets extra channels: the cheap solver's cloth at that frame,
rasterised by raster.py. For the frame to predict this is the solver's guess of where the cloth goes next.

The new input layers start at zero, so a model initialised from a plain world model computes exactly the same function at
first and only departs from it where the prior helps (as PGRD's residual starts at the calibrated simulator).

    inject="input"  the prior enters next to the latents at the first layer and at the coarse temporal tokens
    inject="deep"   it is also added to the decoder's skip connections at every level (for the frame to predict)
"""
import sys, os
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, os.environ.get("WS_ROOT", "/home/jimmy/robopil/jimmy/3dws_final"))
from models.dynamics_coarse3d import CoarseDynamics3D


def zero_conv(a, b, k):
    c = nn.Conv3d(a, b, k, padding=k // 2, bias=False)
    nn.init.zeros_(c.weight)
    return c


class HybridDynamics(CoarseDynamics3D):
    def __init__(self, cond_channels, inject="input", **kw):
        super().__init__(**kw)
        self.P, self.inject = cond_channels, inject
        self.enc0_cond = zero_conv(self.T * cond_channels, self.enc0[0].out_channels, 3)
        self.lat_cond = zero_conv(cond_channels, self.c, 1)
        if inject == "deep":
            self.dec_cond = nn.ModuleList([zero_conv(cond_channels, getattr(self, f"enc{i}")[0].out_channels, 3) for i in range(self.n_levels)])

    def forward(self, z_seq, external_cond=None, noise_std=None, future_only=False, cond=None):
        """cond (B, T, P, nz, ny, nx): the prior's channels of every slot."""
        b, t, cch, nz, ny, nx = z_seq.shape
        act = external_cond.permute(1, 0, 2).to(z_seq.dtype)
        ach = self.action_ch(act)
        nch = noise_std.to(z_seq.dtype)[..., None]
        cond = cond.to(z_seq.dtype)
        per = torch.cat([z_seq, torch.cat([ach, nch], -1)[..., None, None, None].expand(-1, -1, -1, nz, ny, nx)], 2)
        skips = []
        x = per.flatten(1, 2)
        for i in range(self.n_levels):
            blk = getattr(self, f"enc{i}")
            if i == 0:
                h = blk[0](x) + self.enc0_cond(cond.flatten(1, 2))
                x = blk[5](blk[4](blk[3](blk[2](blk[1](h)))))
            else:
                x = blk(F.avg_pool3d(x, 2))
            skips.append(x)
        if self.inject == "deep":
            fut = cond[:, -1]
            for i in range(self.n_levels):
                skips[i] = skips[i] + self.dec_cond[i](fut if i == 0 else F.avg_pool3d(fut, 2**i))
        x2 = self.mid(F.avg_pool3d(x, 2))
        sp = x2.shape[-3:]
        times = torch.arange(t, device=z_seq.device, dtype=z_seq.dtype)[None, :, None].expand(b, -1, 1) - (t - self.n_future - 1)
        emb = self.pose(torch.cat([act, times / 10.0], -1)) + self.noise(nch) + self.slot_embed[None].to(z_seq.dtype)
        low = self.lat(F.adaptive_avg_pool3d(per.flatten(0, 1), sp)) + self.lat_cond(F.adaptive_avg_pool3d(cond.flatten(0, 1), sp))
        low = low.reshape(b, t, self.c, *sp)
        gb = self.film_tok(torch.cat([act, times / 10.0, nch], -1))
        g_, b_ = gb.chunk(2, -1)
        tokens = (low + x2[:, None]) * (1 + g_[..., None, None, None]) + b_[..., None, None, None] + emb[..., None, None, None]
        tokens = self.temporal(tokens.permute(0, 3, 4, 5, 1, 2).reshape(-1, t, self.c))
        fut = tokens.reshape(b, *sp, t, self.c)[:, :, :, :, -self.n_future :].permute(0, 4, 5, 1, 2, 3)
        out = self.decode_future(fut, act, nch, *skips)
        return out if future_only else torch.cat([z_seq[:, : t - self.n_future], out], 1)
