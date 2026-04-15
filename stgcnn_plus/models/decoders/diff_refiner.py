
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

def timestep_embedding(timesteps, dim: int):
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(0, half, dtype=torch.float32, device=timesteps.device) / (max(half - 1,1)))
    args = timesteps[:, None].float() * freqs[None]
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2 == 1:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
    return emb

class FiLM(nn.Module):
    def __init__(self, cond_dim, channels):
        super().__init__()
        self.affine = nn.Linear(cond_dim, channels*2)
    def forward(self, x, cond):
        gamma, beta = self.affine(cond).chunk(2, dim=-1)
        gamma = gamma.unsqueeze(-1); beta = beta.unsqueeze(-1)
        return x * (1 + gamma) + beta

class UNet1D(nn.Module):
    def __init__(self, in_ch=2, base=128, cond_dim=256, time_dim=128):
        super().__init__()
        self.tproj = nn.Linear(time_dim, base)
        self.enc1 = nn.Conv1d(in_ch, base, 3, padding=1)
        self.enc2 = nn.Conv1d(base, base, 3, padding=1)
        self.film2 = FiLM(cond_dim, base)
        self.dec1 = nn.Conv1d(base, base, 3, padding=1)
        self.film3 = FiLM(cond_dim, base)
        self.out = nn.Conv1d(base, in_ch, 3, padding=1)
    def forward(self, x, t_emb, cond):
        h = self.enc1(x)
        h = h + self.tproj(t_emb).unsqueeze(-1)
        h = F.gelu(self.enc2(h)); h = self.film2(h, cond)
        h = F.gelu(self.dec1(h)); h = self.film3(h, cond)
        return self.out(h)

class DiffusionRefiner(nn.Module):
    def __init__(self, pred_steps, cond_dim, steps=6):
        super().__init__()
        self.pred_steps = pred_steps
        self.net = UNet1D(2, 128, cond_dim, 128)
        self.steps = steps
        betas = torch.linspace(1e-4, 2e-2, steps)
        alphas = 1.0 - betas
        self.register_buffer('betas', betas)
        self.register_buffer('alphas', alphas)
        self.register_buffer('alphas_cumprod', torch.cumprod(alphas, dim=0))
    def forward(self, noise_input, cond, t_index):
        return self.net(noise_input, timestep_embedding(t_index, 128), cond)
    def q_sample(self, x0, t, noise):
        ac_t = self.alphas_cumprod[t].view(-1, 1, 1)
        return torch.sqrt(ac_t) * x0 + torch.sqrt(1 - ac_t) * noise
    def loss(self, target_residual, cond):
        B, N, T, _ = target_residual.shape
        x0 = target_residual.permute(0, 1, 3, 2).reshape(B * N, 2, T)
        cond = cond.view(B * N, -1)
        t = torch.randint(0, self.steps, (B * N,), device=x0.device, dtype=torch.long)
        noise = torch.randn_like(x0)
        x_t = self.q_sample(x0, t, noise)
        eps = self.net(x_t, timestep_embedding(t, 128), cond)
        return F.mse_loss(eps, noise)
    def sample(self, base_pred, cond):
        device = base_pred.device
        B,N,T,_ = base_pred.shape
        x = torch.zeros(B*N, 2, T, device=device)
        cond = cond.view(B*N, -1)
        for i in reversed(range(self.steps)):
            t = torch.full((B*N,), i, device=device, dtype=torch.long)
            eps = self.net(x, timestep_embedding(t, 128), cond)
            a_t = self.alphas[i]; ac_t = self.alphas_cumprod[i]
            x = (x - (1 - a_t)/(torch.sqrt(1 - ac_t)+1e-6) * eps) / torch.sqrt(a_t+1e-6)
        residual = x.view(B, N, 2, T).permute(0,1,3,2)
        return base_pred + residual
