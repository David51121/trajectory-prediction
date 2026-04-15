
import torch
import torch.nn as nn
import torch.nn.functional as F
from ..utils import rotate_to_local

class NKNKernel(nn.Module):
    def __init__(self, in_dim, heads=4, hidden=64):
        super().__init__()
        self.heads = heads
        self.mlps = nn.ModuleList([nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1)
        ) for _ in range(heads)])
        self.temperature = nn.Parameter(torch.ones(heads))
    def forward(self, feats):
        outs = []
        for h, mlp in enumerate(self.mlps):
            w = mlp(feats)
            tau = self.temperature[h].clamp(0.1, 10.0)
            w = torch.exp(-F.softplus(w) / tau)
            outs.append(w)
        w = torch.stack(outs, dim=-1).mean(dim=-1)
        return w.clamp(min=1e-6)

class MADGConv(nn.Module):
    def __init__(self, feat_dim, msg_dim=128, k=12, heads=4, radius=1e9):
        super().__init__()
        self.k = k
        self.radius = radius
        self.kernel = NKNKernel(in_dim=2+2+1+1+1+1, heads=heads, hidden=64)
        self.msg_mlp = nn.Sequential(
            nn.Linear(feat_dim, msg_dim),
            nn.GELU(),
            nn.Linear(msg_dim, msg_dim)
        )
        self.out_proj = nn.Linear(msg_dim, feat_dim)
        self.norm = nn.LayerNorm(feat_dim)

    def forward(self, h, pos, vel, sog, cog_rad, dt):
        B,N,T,C = h.shape
        outs = []
        for t in range(T):
            p = pos[:, :, t, :]
            v = vel[:, :, t, :]
            s = sog[:, :, t, :]
            c = cog_rad[:, :, t, :]
            dtt = dt[:, :, t, :]

            dist = torch.cdist(p, p)
            k_eff = min(self.k, N)
            knn_idx = dist.topk(k=k_eff, largest=False).indices

            p_nb = torch.gather(p.unsqueeze(2).expand(B, N, N, 2), 2, knn_idx.unsqueeze(-1).expand(B, N, k_eff, 2))
            v_nb = torch.gather(v.unsqueeze(2).expand(B, N, N, 2), 2, knn_idx.unsqueeze(-1).expand(B, N, k_eff, 2))
            s_nb = torch.gather(s.unsqueeze(2).expand(B, N, N, 1), 2, knn_idx.unsqueeze(-1).expand(B, N, k_eff, 1))
            c_nb = torch.gather(c.unsqueeze(2).expand(B, N, N, 1), 2, knn_idx.unsqueeze(-1).expand(B, N, k_eff, 1))
            h_nb = torch.gather(h[:, :, t, :].unsqueeze(2).expand(B, N, N, C), 2, knn_idx.unsqueeze(-1).expand(B, N, k_eff, C))

            dp = p_nb - p.unsqueeze(2)
            dv = v_nb - v.unsqueeze(2)
            dsog = s_nb - s.unsqueeze(2)
            dcog = c_nb - c.unsqueeze(2)
            sin_d = torch.sin(dcog); cos_d = torch.cos(dcog)

            dp_loc = rotate_to_local(dp, c)
            dv_loc = rotate_to_local(dv, c)

            feats = torch.cat([dp_loc, dv_loc, dsog, sin_d, cos_d, dtt.unsqueeze(2).expand(B, N, k_eff, 1)], dim=-1)
            w = self.kernel(feats)
            msg = self.msg_mlp(h_nb - h[:, :, t, :].unsqueeze(2))
            msg = (w * msg).sum(dim=2)

            agg = self.out_proj(msg)
            outs.append(self.norm(h[:, :, t, :] + agg))
        return torch.stack(outs, dim=2)
