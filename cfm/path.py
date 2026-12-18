"""Analytic LQ-to-HQ paths. Only hard code vectors enter the predictor."""
from dataclasses import dataclass

import torch

from cfm.geometry import lookup_geometry


@dataclass
class PathSample:
    source: torch.Tensor        # [B,N,D]
    current: torch.Tensor       # [B,N,D]
    current_indices: torch.Tensor  # [B,h,w]
    target: torch.Tensor        # remaining displacement [B,N,D]
    time: torch.Tensor          # [B]


class LinearCodePath:
    def __init__(self, retrieval, start_probability=0.25):
        if not 0 <= start_probability <= 1:
            raise ValueError('start_probability must be in [0,1]')
        self.retrieval = retrieval
        self.start_probability = float(start_probability)

    @torch.no_grad()
    def sample_time(self, batch, device, generator=None):
        if self.start_probability == 1:
            return torch.zeros(batch, device=device)
        t = torch.rand(batch, device=device, generator=generator)
        start = torch.rand(batch, device=device, generator=generator) < self.start_probability
        return torch.where(start, 0., t)

    @torch.no_grad()
    def sample(self, source_indices, target_indices, t=None, generator=None):
        if source_indices.shape != target_indices.shape:
            raise ValueError('LQ and HQ index grids must agree')
        a = lookup_geometry(source_indices, self.retrieval.geometry)
        b = lookup_geometry(target_indices, self.retrieval.geometry)
        batch = a.shape[0]
        if t is None:
            t = self.sample_time(batch, a.device, generator)
        if (t.shape != (batch,) or not t.is_floating_point() or t.device != a.device
                or not torch.isfinite(t).all() or (t < 0).any() or (t > 1).any()):
            raise ValueError('t must be a finite float tensor [B] in [0,1]')
        t = t.float()
        p = torch.lerp(a, b, t[:, None, None])
        x = self.retrieval.search(p, prefer=source_indices.flatten(1)).reshape_as(source_indices)
        # Preserve original labels at known endpoints and for identical pairs,
        # including codebooks containing duplicated normalized directions.
        x = torch.where(t[:, None, None] == 0, source_indices, x)
        x = torch.where(t[:, None, None] == 1, target_indices, x)
        x = torch.where(source_indices == target_indices, source_indices, x)
        z = lookup_geometry(x, self.retrieval.geometry)
        return PathSample(a, z, x, b - z, t)
