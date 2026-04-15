
import torch
import torch.nn as nn
from ..utils import TCNBlock, MambaLite

class TemporalHybrid(nn.Module):
    def __init__(self, hidden=256, tcn_layers=4, mamba_layers=2, dropout=0.1):
        super().__init__()
        self.tcn = nn.ModuleList([TCNBlock(hidden, kernel_size=3, dilation=2**i, dropout=dropout) for i in range(tcn_layers)])
        self.mamba = nn.ModuleList([MambaLite(hidden, kernel_size=7, dilation=2**i, dropout=dropout) for i in range(mamba_layers)])
        self.fuse = nn.Linear(hidden*2, hidden)
        self.norm = nn.LayerNorm(hidden)
    def forward(self, x):
        B,N,T,C = x.shape
        h = x.view(B*N, T, C)
        ht = h
        for blk in self.tcn:   ht = blk(ht)
        hs = h
        for blk in self.mamba: hs = blk(hs)
        g = torch.sigmoid(self.fuse(torch.cat([ht, hs], dim=-1)))
        h_out = g * ht + (1-g) * hs
        return self.norm(h_out).view(B, N, T, C)
