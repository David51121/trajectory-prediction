
import torch
import torch.nn as nn
from .spatial.madgconv import MADGConv
from .temporal.temporal_hybrid import TemporalHybrid
from .decoders.det_head import DeterministicHead
from .decoders.diff_refiner import DiffusionRefiner

class STGCNNPlus(nn.Module):
    def __init__(self, in_dim, hidden=256, k=12, heads=4, tcn_layers=4, mamba_layers=2, pred_steps=30, diffusion_steps=6):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, hidden)
        self.spatial = MADGConv(feat_dim=hidden, msg_dim=hidden, k=k, heads=heads)
        self.temporal = TemporalHybrid(hidden=hidden, tcn_layers=tcn_layers, mamba_layers=mamba_layers)
        self.det_head = DeterministicHead(hidden=hidden, pred_steps=pred_steps)
        self.diff_ref = DiffusionRefiner(pred_steps=pred_steps, cond_dim=hidden, steps=diffusion_steps)

    def forward(self, feats, pos_hist, vel_hist, sog_hist, cog_hist, dt_hist, return_aux=False, use_diffusion=True):
        x = self.in_proj(feats)  # [B, N, T_in, hidden]
        #print("before spatial:", x.shape)
        x = self.spatial(x, pos_hist, vel_hist, sog_hist, cog_hist, dt_hist)
        #print("after spatial:", x.shape)
        x = self.temporal(x)
        #print("after temporal:", x.shape)   # 建议保留这个 print 看一下真实 shape

        base_delta = self.det_head(x)       # [B, N, T_pred, 2]

        # 条件特征 cond 也兼容 3D / 4D
        if x.dim() == 4:
            cond = x[:, :, -1, :]           # [B, N, C]
        elif x.dim() == 3:
            cond = x                        # [B, N, C]
        else:
            raise ValueError(f"Unexpected x shape in wrapper: {x.shape}")

        if use_diffusion:
            pred = self.diff_ref.sample(base_delta, cond)
        else:
            pred = base_delta
        if return_aux:
            return pred, base_delta, cond
        return pred
