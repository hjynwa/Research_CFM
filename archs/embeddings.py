"""Timestep and 2D sin/cos positional embeddings."""
import math

import torch
import torch.nn as nn


def make_2d_sincos_pos_embed(hidden_size, grid_h, grid_w, device=None, dtype=torch.float32):
    """Fixed 2D sin/cos positions for an arbitrary (possibly rectangular) grid.

    ``hidden_size`` must be divisible by 4.  The four quarters are
    ``[sin(rω), cos(rω), sin(cω), cos(cω)]`` with absolute integer coordinates
    and ``ω_j = 10000 ** (-j / (C / 4))``.

    Returns:
        Tensor of shape ``[1, grid_h * grid_w, hidden_size]`` (row-major).
    """
    hidden_size = int(hidden_size)
    grid_h, grid_w = int(grid_h), int(grid_w)
    if hidden_size % 4 != 0:
        raise ValueError(f'hidden_size must be divisible by 4 for 2D sin/cos positions, got {hidden_size}')
    if grid_h <= 0 or grid_w <= 0:
        raise ValueError(f'grid must be positive, got {grid_h}x{grid_w}')
    quarter = hidden_size // 4
    omega = 10000.0 ** (-torch.arange(quarter, dtype=torch.float64, device=device) / quarter)
    rows = torch.arange(grid_h, dtype=torch.float64, device=device)[:, None] * omega[None, :]  # [h, q]
    cols = torch.arange(grid_w, dtype=torch.float64, device=device)[:, None] * omega[None, :]  # [w, q]
    rows = rows[:, None, :].expand(grid_h, grid_w, quarter)
    cols = cols[None, :, :].expand(grid_h, grid_w, quarter)
    emb = torch.cat([torch.sin(rows), torch.cos(rows), torch.sin(cols), torch.cos(cols)], dim=-1)
    return emb.to(dtype=dtype).reshape(1, grid_h * grid_w, hidden_size)


class TimestepEmbedder(nn.Module):
    """Sinusoidal(t) -> Linear -> SiLU -> Linear.

    ``t`` is used directly in [0, 1]; it is never implicitly multiplied by 1000.
    """

    def __init__(self, hidden_size, time_embed_dim=256):
        super().__init__()
        if time_embed_dim % 2 != 0:
            raise ValueError(f'time_embed_dim must be even, got {time_embed_dim}')
        self.hidden_size = int(hidden_size)
        self.time_embed_dim = int(time_embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(self.time_embed_dim, self.hidden_size),
            nn.SiLU(),
            nn.Linear(self.hidden_size, self.hidden_size),
        )

    def sinusoidal(self, t):
        half = self.time_embed_dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, dtype=torch.float32, device=t.device) / half)
        args = t.float()[:, None] * freqs[None, :]
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)

    def forward(self, t):
        if not torch.is_tensor(t):
            raise TypeError(f't must be a tensor, got {type(t).__name__}')
        if t.dim() != 1:
            raise ValueError(f't must have shape [B], got {tuple(t.shape)}')
        if not torch.isfinite(t).all():
            raise ValueError('t contains NaN or Inf')
        if t.numel() and (float(t.min()) < 0 or float(t.max()) > 1):
            raise ValueError('t must be in [0, 1]')
        return self.mlp(self.sinusoidal(t).to(self.mlp[0].weight.dtype))
