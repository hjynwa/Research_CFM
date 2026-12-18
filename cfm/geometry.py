"""Centered cosine geometry over a fixed Stage-1 codebook."""
import torch
import torch.nn.functional as F

from cfm.vq_adapter import _stage1_fp32


@torch.no_grad()
def make_geometry_codebook(codebook, eps=1e-8):
    if codebook.ndim != 2 or min(codebook.shape) < 1:
        raise ValueError('codebook must have shape [K,D]')
    if not 0 < eps < 1:
        raise ValueError('geometry eps must lie in (0,1)')
    codebook = codebook.detach().float()
    if not torch.isfinite(codebook).all():
        raise ValueError('Stage-1 codebook contains non-finite values')
    with _stage1_fp32(codebook.device):
        centered = codebook - codebook.mean(dim=0, keepdim=True)
        if (centered.norm(dim=-1) <= eps).any():
            raise ValueError('Centered codebook has zero-length codes. Cosine geometry is undefined for these codes.')
        return F.normalize(centered, dim=-1, eps=eps).contiguous()


def lookup_geometry(indices, geometry):
    if indices.dtype != torch.long or indices.ndim != 3:
        raise ValueError('indices must be long [B,h,w]')
    if indices.numel() == 0 or (indices < 0).any() or (indices >= len(geometry)).any():
        raise ValueError('indices must be nonempty and in [0,K)')
    return F.embedding(indices.flatten(1), geometry)
