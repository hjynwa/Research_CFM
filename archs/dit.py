"""Bidirectional conditional DiT over discrete code grids.

Each block has: (1) time-modulated bidirectional self-attention over codes,
(2) time-modulated cross-attention from codes to LQ condition tokens, and
(3) a time-modulated GELU MLP.  ``time_emb`` and ``condition_tokens`` are
deliberately named apart.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from archs.embeddings import make_2d_sincos_pos_embed, TimestepEmbedder


def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class ConditionalDiTBlock(nn.Module):
    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0, dropout=0.0):
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError(f'hidden_size ({hidden_size}) must be divisible by num_heads ({num_heads})')
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.dropout = float(dropout)

        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False)
        self.norm3 = nn.LayerNorm(hidden_size, elementwise_affine=False)
        self.norm_condition = nn.LayerNorm(hidden_size)

        self.ada_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 9 * hidden_size))
        nn.init.zeros_(self.ada_modulation[-1].weight)
        nn.init.zeros_(self.ada_modulation[-1].bias)

        self.qkv = nn.Linear(hidden_size, 3 * hidden_size)
        self.attn_out = nn.Linear(hidden_size, hidden_size)
        self.cross_q = nn.Linear(hidden_size, hidden_size)
        self.cross_kv = nn.Linear(hidden_size, 2 * hidden_size)
        self.cross_out = nn.Linear(hidden_size, hidden_size)

        mlp_hidden = int(hidden_size * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, mlp_hidden),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(mlp_hidden, hidden_size),
            nn.Dropout(self.dropout),
        )

        for module in (self.qkv, self.attn_out, self.cross_q, self.cross_kv, self.cross_out,
                       self.mlp[0], self.mlp[3]):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def _split_heads(self, x):
        b, n, _ = x.shape
        return x.view(b, n, self.num_heads, self.head_dim).transpose(1, 2)

    def _merge_heads(self, x):
        b, _, n, _ = x.shape
        return x.transpose(1, 2).reshape(b, n, self.hidden_size)

    def forward(self, x, time_emb, condition_tokens):
        mods = self.ada_modulation(time_emb).chunk(9, dim=-1)
        shift1, scale1, gate1 = mods[0:3]
        shift2, scale2, gate2 = mods[3:6]
        shift3, scale3, gate3 = mods[6:9]

        # 1. bidirectional self-attention over the code grid
        h = modulate(self.norm1(x), shift1, scale1)
        qkv = self.qkv(h).chunk(3, dim=-1)
        q, k, v = (self._split_heads(t) for t in qkv)
        attn = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout if self.training else 0.0, is_causal=False)
        x = x + gate1.unsqueeze(1) * self.attn_out(self._merge_heads(attn))

        # 2. cross-attention from codes (Q) to LQ condition tokens (K/V)
        h = modulate(self.norm2(x), shift2, scale2)
        q = self._split_heads(self.cross_q(h))
        k, v = (self._split_heads(t) for t in self.cross_kv(self.norm_condition(condition_tokens)).chunk(2, -1))
        attn = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout if self.training else 0.0, is_causal=False)
        x = x + gate2.unsqueeze(1) * self.cross_out(self._merge_heads(attn))

        # 3. time-modulated MLP
        h = modulate(self.norm3(x), shift3, scale3)
        x = x + gate3.unsqueeze(1) * self.mlp(h)
        return x


class DisplacementDiT(nn.Module):
    """Predict the remaining displacement to the HQ geometry vector."""

    def __init__(self, code_dim, hidden_size=512, depth=8, num_heads=8,
                 mlp_ratio=4., time_embed_dim=256, dropout=0.):
        super().__init__()
        if hidden_size % 4 or hidden_size % num_heads or depth < 1:
            raise ValueError('invalid DiT width, heads or depth')
        self.hidden_size = hidden_size
        self.code_dim = code_dim
        self.input_proj = nn.Linear(3 * code_dim, hidden_size)
        self.time_embedder = TimestepEmbedder(hidden_size, time_embed_dim)
        self.blocks = nn.ModuleList([
            ConditionalDiTBlock(hidden_size, num_heads, mlp_ratio, dropout)
            for _ in range(depth)
        ])
        self.norm_out = nn.LayerNorm(hidden_size, elementwise_affine=False)
        self.ada_out = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 2 * hidden_size))
        self.head = nn.Linear(hidden_size, code_dim)
        nn.init.zeros_(self.ada_out[-1].weight)
        nn.init.zeros_(self.ada_out[-1].bias)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, current, source, condition, t, grid_hw):
        h, w = grid_hw
        if current.ndim != 3 or current.shape != source.shape:
            raise ValueError('current and source must have matching shape [B,N,D]')
        b, n, d = current.shape
        if n != h*w or d != self.code_dim or condition.shape != (b, n, self.hidden_size):
            raise ValueError('code or condition dimensions do not match the grid')
        if t.shape != (b,) or t.device != current.device:
            raise ValueError('t must match the batch and device')
        x = self.input_proj(torch.cat((current, source, current - source), dim=-1))
        x = x + make_2d_sincos_pos_embed(self.hidden_size, h, w, x.device, x.dtype)
        time = self.time_embedder(t).to(x.dtype)
        condition = condition.to(x.dtype)
        for block in self.blocks:
            x = block(x, time, condition)
        shift, scale = self.ada_out(time).chunk(2, -1)
        return self.head(modulate(self.norm_out(x), shift, scale))
