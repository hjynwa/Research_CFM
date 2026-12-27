"""Index-aligned LQ prototypes supervised by a separate, frozen HQ VQ model."""
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from cfm.image_ops import (check_pair_alignment, crop_to_original, from_stage1_range,
                           pad_to_factor, to_stage1_range, valid_latent_mask)


class IACB(nn.Module):
    def __init__(self, teacher, reconstruction=False):
        super().__init__()
        self.input_range = teacher.input_range
        self.encoder = deepcopy(teacher.encoder)
        self.quant_conv = deepcopy(teacher.quant_conv)
        self.codes = nn.Parameter(F.normalize(teacher.codebook_weight().clone(), dim=1))
        if reconstruction:
            self.decoder = nn.Sequential(deepcopy(teacher.post_quant_conv), deepcopy(teacher.decoder))
        else:
            self.decoder = None
        self.requires_grad_(True)
        self.train()

    def forward(self, lq):
        x = to_stage1_range(lq, self.input_range)
        z = self.quant_conv(self.encoder(x))
        return F.normalize(z.movedim(1, -1), dim=-1)  # B,h,w,D

    def losses(self, lq, target, temperature, beta, rec_weight):
        if temperature <= 0 or beta < 0 or rec_weight < 0:
            raise ValueError('Expected positive temperature and non-negative loss weights')
        z = self(lq)
        if z.shape[:-1] != target.shape:
            raise ValueError('LQ feature and HQ index grids must match')
        codes = F.normalize(self.codes, dim=1)
        q = F.embedding(target, codes)
        vq = F.mse_loss(q, z.detach()) + beta * F.mse_loss(z, q.detach())
        # Negative squared distance up to the class-independent term -||z||².
        logits = (2 * z.flatten(0, 2) @ codes.T - codes.square().sum(1)) / temperature
        ce = F.cross_entropy(logits, target.flatten())
        acc = (logits.detach().argmax(1) == target.flatten()).float().mean()
        rec = z.new_zeros(())
        if rec_weight:
            straight_through = z + (q - z).detach()
            output = self.decoder(straight_through.movedim(-1, 1).contiguous())
            rec = F.l1_loss(from_stage1_range(output, self.input_range), lq)
        return {'vq': vq, 'ce': ce, 'rec': rec, 'accuracy': acc,
                'loss': vq + ce + rec_weight * rec}

    @torch.no_grad()
    def predict(self, padded_lq, chunk_size=1024):
        z = self(padded_lq)
        codes = F.normalize(self.codes, dim=1)
        bias = codes.square().sum(1)
        chunks = z.flatten(0, 2).split(chunk_size)
        return torch.cat([(2 * x @ codes.T - bias).argmax(1) for x in chunks]).view(z.shape[:-1])

    @torch.no_grad()
    def restore(self, lq, teacher):
        padded, info = pad_to_factor(lq, teacher.f)
        indices = self.predict(padded)
        return crop_to_original(teacher.decode_indices(indices), info), indices


@torch.no_grad()
def paired_targets(batch, teacher, device):
    lq, gt = batch['lq'].to(device), batch['gt'].to(device)
    check_pair_alignment(lq, gt)
    padded, info = pad_to_factor(gt, teacher.f)
    target = teacher.encode_indices(padded).indices
    mask = valid_latent_mask(info.original_hw, target.shape[-2:], teacher.f)
    return lq, gt, target, mask.to(device).expand_as(target)


@torch.no_grad()
def initialize(model, teacher, loader):
    """Stream train-only paired tokens. Empty or cancelling groups keep their HQ seed."""
    model.eval()
    sums = torch.zeros_like(model.codes)
    counts = torch.zeros(len(sums), device=sums.device, dtype=torch.long)
    for batch in loader:
        lq, _, target, mask = paired_targets(batch, teacher, sums.device)
        features = model(pad_to_factor(lq, teacher.f)[0])
        ids = target[mask]
        sums.index_add_(0, ids, features[mask])
        counts.index_add_(0, ids, torch.ones_like(ids))
    if not counts.sum():
        raise ValueError('No training tokens for initialization')
    valid = sums.norm(dim=1) > 1e-12
    means = sums[valid] / counts[valid, None]
    model.codes[valid] = F.normalize(means, dim=1)
    return counts
