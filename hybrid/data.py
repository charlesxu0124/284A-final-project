"""Latent windows of the 3D World Simulator plus the prior's cloth particles of the same frames."""
import sys, os
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, os.environ.get("WS_ROOT", "/home/jimmy/robopil/jimmy/3dws_final"))
from datasets.latent_seq import LatentSeqDataset


class HybridSeq(LatentSeqDataset):
    """prior_dir holds episode_<E>.npz with x, v (T, V, 3). None gives the plain dataset."""

    def __init__(self, latent_dir, seq_len, prior_dir=None, **kw):
        super().__init__(latent_dir, seq_len, **kw)
        self.prior = None
        if prior_dir:
            self.prior = {}
            for ei, fp in enumerate(self.files):
                ep = int(Path(fp).stem.split("_")[1])
                z = np.load(Path(prior_dir) / f"episode_{ep}.npz")
                self.prior[ei] = (z["x"].astype(np.float32), z["v"].astype(np.float32), z["grip"].astype(np.float32) if "grip" in z else None)

    def __getitem__(self, i):
        out = super().__getitem__(i)
        if self.prior is not None:
            ei, s = self.index[i]
            x, v, g = self.prior[ei]
            out["prior_x"], out["prior_v"] = torch.from_numpy(x[s : s + self.seq_len]), torch.from_numpy(v[s : s + self.seq_len])
            if g is not None:
                out["prior_g"] = torch.from_numpy(g[s : s + self.seq_len])
        return out
