
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

def sincos(angle_rad: torch.Tensor):
    return torch.sin(angle_rad), torch.cos(angle_rad)

def rotate_to_local(vec_xy: torch.Tensor, cog_rad: torch.Tensor):
    s, c = sincos(cog_rad)
    x = vec_xy[..., 0]*c + vec_xy[..., 1]*s
    y = -vec_xy[..., 0]*s + vec_xy[..., 1]*c
    return torch.stack([x, y], dim=-1)

class Time2Vec(nn.Module):
    def __init__(self, out_dim: int = 4):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_dim))
        self.bias = nn.Parameter(torch.zeros(out_dim))
        self.out_dim = out_dim
    def forward(self, dt):
        x = dt * self.weight + self.bias
        if self.out_dim == 1:
            return x
        return torch.cat([x[..., :1], torch.sin(x[..., 1:])], dim=-1)

class CausalConv1d(nn.Conv1d):
    def __init__(self, in_channels, out_channels, kernel_size, dilation=1, **kw):
        padding = (kernel_size - 1) * dilation
        super().__init__(in_channels, out_channels, kernel_size, padding=padding, dilation=dilation, **kw)
        self._causal_trim = padding
    def forward(self, x):
        y = super().forward(x)
        if self._causal_trim:
            y = y[..., :-self._causal_trim]
        return y

class TCNBlock(nn.Module):
    def __init__(self, dim, kernel_size=3, dilation=1, dropout=0.0):
        super().__init__()
        self.conv = CausalConv1d(dim, dim, kernel_size, dilation=dilation)
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)
        self.act = nn.GELU()
    def forward(self, x):
        y = x.transpose(1,2)
        y = self.conv(y).transpose(1,2)
        y = self.act(self.norm(y))
        return x + self.dropout(y)

def curvature_discrete(xy: torch.Tensor, eps: float = 1e-6):
    v = xy[:, 1:] - xy[:, :-1]
    a = v[:, 1:] - v[:, :-1]
    num = torch.abs(v[:, 1:, 0]*a[:, :, 1] - v[:, 1:, 1]*a[:, :, 0])
    denom = (v[:, 1:, 0]**2 + v[:, 1:, 1]**2 + eps).pow(1.5)
    kappa = num / (denom + eps)
    return F.pad(kappa, (0,0,1,1), value=0.0)

class MambaLite(nn.Module):
    """Lightweight selective SSM-like block (surrogate for Mamba)."""
    def __init__(self, dim, kernel_size=7, dilation=1, dropout=0.0):
        super().__init__()
        self.dw = CausalConv1d(dim, dim, kernel_size, dilation=dilation, groups=dim)
        self.pw = nn.Linear(dim, dim*2)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(dim)
    def forward(self, x):
        y = self.dw(x.transpose(1,2)).transpose(1,2)
        y = self.pw(y)
        a, b = y.chunk(2, dim=-1)
        y = a * torch.sigmoid(b)
        y = self.norm(y)
        return x + self.dropout(y)
