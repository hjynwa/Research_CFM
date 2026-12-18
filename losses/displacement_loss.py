"""Mean squared vector length per valid spatial token."""
import torch.nn as nn

from basicsr.utils.registry import LOSS_REGISTRY


@LOSS_REGISTRY.register()
class DisplacementLoss(nn.Module):
    def forward(self, pred, target, valid=None):
        if pred.shape != target.shape or pred.ndim != 3:
            raise ValueError('displacements must have matching shape [B,N,D]')
        error = (pred.float() - target.float()).square().sum(dim=-1)
        if valid is not None:
            error = error[valid.reshape(1, -1).expand_as(error)]
        return error.mean()
