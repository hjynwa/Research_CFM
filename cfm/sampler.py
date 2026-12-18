"""Remaining-time integration with a hard retrieval at every iteration."""
from dataclasses import dataclass

import torch

from cfm.geometry import lookup_geometry


@dataclass
class SampleResult:
    indices: torch.Tensor
    trajectory: list       # optionally [X_0,...,X_S], CPU tensors
    endpoints: list        # optionally predicted endpoints, CPU tensors
    nfe: int


class CodebookFlowSampler:
    def __init__(self, retrieval, num_steps=4):
        if not isinstance(num_steps, int) or isinstance(num_steps, bool) or num_steps < 1:
            raise ValueError('num_steps must be a positive integer')
        self.retrieval = retrieval
        self.num_steps = num_steps

    @torch.no_grad()
    def sample(self, predictor, source_indices, condition, return_trace=False, feedback=True):
        """predictor(current, source, condition, t, grid_hw) -> [B,N,D]."""
        a = lookup_geometry(source_indices, self.retrieval.geometry)
        x = source_indices.clone()
        p = a.clone()
        trajectory = [x.cpu()] if return_trace else []
        endpoints = []
        grid_hw = tuple(x.shape[-2:])
        for step in range(self.num_steps):
            z = lookup_geometry(x, self.retrieval.geometry) if feedback else a
            t = torch.full((a.shape[0],), step / self.num_steps, device=a.device, dtype=torch.float32)
            u = predictor(z, a, condition, t, grid_hw).float()
            if u.shape != a.shape or not torch.isfinite(u).all():
                raise ValueError('predictor must return a finite displacement [B,N,D]')
            endpoint = z + u
            # The continuous position carries sub-quantization movement.
            # Last step uses the endpoint exactly, avoiding cancellation.
            remaining = self.num_steps - step
            p = endpoint if remaining == 1 else p + (endpoint - p) / remaining
            x = self.retrieval.search(p, prefer=x.flatten(1)).reshape_as(x)
            if return_trace:
                trajectory.append(x.cpu())
                endpoints.append(endpoint.cpu())
        return SampleResult(x, trajectory, endpoints, self.num_steps)
