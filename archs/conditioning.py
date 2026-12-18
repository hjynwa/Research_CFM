"""Trainable LQ condition encoder (initialized from the Stage-1 HQ encoder)."""
from copy import deepcopy

import torch
import torch.nn as nn

from cfm.image_ops import to_stage1_range


class LQConditionEncoder(nn.Module):
    """Encoder(ddconfig) + 1x1 projection to D + Linear(D, C) + LayerNorm + 2D pos.

    The module intentionally contains **no quantizer** and never hard-quantizes
    the LQ features.  Attribute names ``encoder`` / ``quant_conv`` match the
    Stage-1 adapter so the weights can be copied through the adapter API.
    """

    def __init__(self, encoder_config, code_dim, hidden_size, input_range):
        super().__init__()
        from archs.taming.modules.diffusionmodules.model import Encoder

        ddconfig = deepcopy(encoder_config)
        if ddconfig.get('double_z', False):
            raise ValueError('condition encoder requires double_z=False')
        self.ddconfig = ddconfig
        self.code_dim = int(code_dim)
        self.hidden_size = int(hidden_size)
        self.input_range = input_range
        self.encoder = Encoder(**ddconfig)
        self.quant_conv = nn.Conv2d(ddconfig['z_channels'], self.code_dim, 1)
        self.proj = nn.Linear(self.code_dim, self.hidden_size)
        self.norm = nn.LayerNorm(self.hidden_size)
        self._pos_cache = {}

    def _position(self, grid_h, grid_w, device, dtype):
        from archs.embeddings import make_2d_sincos_pos_embed
        key = (grid_h, grid_w, str(device), str(dtype))
        cached = self._pos_cache.get(key)
        if cached is None or cached.device != device or cached.dtype != dtype:
            cached = make_2d_sincos_pos_embed(self.hidden_size, grid_h, grid_w, device=device, dtype=dtype)
            self._pos_cache[key] = cached
        return cached

    def forward(self, lq_01, expected_grid_hw):
        """Encode RGB [0,1] LQ into ``[B, N, C]`` with N = h * w (row-major)."""
        if not torch.is_tensor(lq_01):
            raise TypeError(f'lq must be a tensor, got {type(lq_01).__name__}')
        if lq_01.dim() != 4:
            raise ValueError(f'lq must be [B, 3, H, W], got {tuple(lq_01.shape)}')
        if lq_01.shape[1] != 3:
            raise ValueError(f'lq must have 3 RGB channels, got {lq_01.shape[1]}')
        if lq_01.dtype == torch.uint8:
            raise ValueError('lq must be float32 in [0, 1], not uint8')
        if lq_01.numel() and (float(lq_01.min()) < -1e-4 or float(lq_01.max()) > 1 + 1e-4):
            raise ValueError('lq must be in [0, 1]')
        expected_h, expected_w = int(expected_grid_hw[0]), int(expected_grid_hw[1])
        x = to_stage1_range(lq_01, self.input_range)
        latent = self.quant_conv(self.encoder(x))
        if tuple(latent.shape[-2:]) != (expected_h, expected_w):
            raise ValueError(
                f'condition encoder produced latent {tuple(latent.shape[-2:])} but expected grid '
                f'{(expected_h, expected_w)}; refusing to interpolate over a topology mismatch')
        tokens = latent.flatten(2).transpose(1, 2)  # [B, N, D], row-major
        tokens = self.norm(self.proj(tokens))
        return tokens + self._position(expected_h, expected_w, tokens.device, tokens.dtype)
