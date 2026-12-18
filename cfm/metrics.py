"""Dataset-level geometry metrics and trajectory diagnostics."""
import csv
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
import torch
from basicsr.metrics import calculate_psnr, calculate_ssim
from basicsr.utils import tensor2img


def geometry_distance(indices, target, geometry):
    cos = (geometry[indices] * geometry[target]).sum(dim=-1).clamp(-1, 1)
    return torch.where(indices == target, 0., 1. - cos)


def image_metrics(image, gt):
    # Use BasicSR's uint8 RGB metric convention for every decoded image.
    pred = tensor2img(image, rgb2bgr=True)
    ref = tensor2img(gt, rgb2bgr=True)
    return {
        'psnr': float(calculate_psnr(pred, ref, crop_border=0, test_y_channel=False)),
        'ssim': float(calculate_ssim(pred, ref, crop_border=0, test_y_channel=False))
        if min(pred.shape[:2]) >= 11 else None,
    }


def safe_sample_stem(sample_id):
    stem = re.sub(r'[^a-zA-Z0-9_.-]+', '_', str(sample_id)).strip('._')[:100] or 'sample'
    return stem + '_' + hashlib.sha256(str(sample_id).encode()).hexdigest()[:12]


class GeometryMetrics:
    """Micro-average tokens, exact worst-tail average, macro-average images."""
    def __init__(self, thresholds=(.90, .95, .99), tail_ratio=.1):
        if not 0 < tail_ratio <= 1 or any(not -1 <= t <= 1 for t in thresholds):
            raise ValueError('invalid metric thresholds or tail ratio')
        self.thresholds = thresholds
        self.tail_ratio = tail_ratio
        self.distances = []
        self.total = 0
        self.correct = 0
        self.l2_sum = 0.
        self.image_count = {'psnr': 0, 'ssim': 0}
        self.image_sums = {'psnr': 0., 'ssim': 0.}
        self.hits = {t: 0 for t in thresholds}
        self.transition_counts = {}
        self.transition_total = 0
        self.endpoint_sum = 0.
        self.endpoint_count = 0
        self.direction_sum = 0.
        self.direction_count = 0
        self.jump_sum = 0
        self.jump_total = 0

    def update(self, indices, gt, geometry, raw, valid, image_scores=None,
               previous=None, before_previous=None, endpoint=None, predictor_current=None,
               jumps=None):
        # All code tensors are on one device. valid broadcasts over the batch.
        mask = valid.expand_as(indices)
        x = indices[mask]
        y = gt[mask]
        d = geometry_distance(x, y, geometry)
        self.total += x.numel()
        self.correct += int((x == y).sum())
        self.l2_sum += float((raw[x] - raw[y]).norm(dim=-1).sum())
        self.distances.append(d.cpu())
        for t in self.thresholds:
            self.hits[t] += int((d <= 1. - t + 1e-7).sum())
        if image_scores is not None:
            for key, value in image_scores.items():
                if value is not None:
                    self.image_count[key] += 1
                    self.image_sums[key] += value
        if previous is not None:
            prior = previous[mask]
            old = geometry_distance(prior, y, geometry)
            transition = {
                'changed': x != prior,
                'stayed': x == prior,
                'closer': d < old - 1e-7,
                'farther': d > old + 1e-7,
                'fixed_exact': (prior != y) & (x == y),
                'broke_exact': (prior == y) & (x != y),
                'left_neighborhood_0.90': (old <= .1 + 1e-7) & (d > .1 + 1e-7),
            }
            if before_previous is not None:
                transition['oscillated'] = (x == before_previous[mask]) & (x != prior)
            else:
                transition['oscillated'] = torch.zeros_like(x, dtype=torch.bool)
            self.transition_total += x.numel()
            for key, value in transition.items():
                self.transition_counts[key] = self.transition_counts.get(key, 0) + int(value.sum())
        if endpoint is not None:
            end = endpoint.reshape(*indices.shape, -1)[mask]
            self.endpoint_sum += float((end - geometry[y]).norm(dim=-1).sum())
            self.endpoint_count += x.numel()
            current = geometry[predictor_current[mask]]
            u = end - current
            truth = geometry[y] - current
            good = (u.norm(dim=-1) > 1e-8) & (truth.norm(dim=-1) > 1e-8)
            if good.any():
                self.direction_sum += float(torch.nn.functional.cosine_similarity(u[good], truth[good]).sum())
                self.direction_count += int(good.sum())
        if jumps is not None:
            self.jump_sum += int(jumps[mask].sum())
            self.jump_total += x.numel()

    def result(self):
        if self.total == 0:
            return {'valid_tokens': 0}
        d = torch.cat(self.distances)
        n = max(1, math.ceil(self.total * self.tail_ratio))
        output = {
            'valid_tokens': self.total,
            'mean_cosine_distance': float(d.double().mean()),
            'mean_centered_cosine': 1. - float(d.double().mean()),
            'worst_tail_distance': float(d.topk(n, sorted=False).values.double().mean()),
            'exact_code_accuracy': self.correct / self.total,
            'raw_embedding_l2': self.l2_sum / self.total,
        }
        output.update({f'cosine_ge_{t:.2f}': self.hits[t] / self.total for t in self.thresholds})
        if self.image_count['psnr']:
            output.update({
                key: value / self.image_count[key] if self.image_count[key] else None
                for key, value in self.image_sums.items()
            })
        if self.transition_total:
            output.update({f'{k}_ratio': v / self.transition_total for k, v in self.transition_counts.items()})
        if self.endpoint_count:
            output['endpoint_l2'] = self.endpoint_sum / self.endpoint_count
            output['direction_cosine'] = self.direction_sum / self.direction_count if self.direction_count else None
        if self.jump_total:
            output['mean_jump_count'] = self.jump_sum / self.jump_total
        return output


def write_report(directory, report, rows):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    # JSON uses null for undefined (e.g. infinite PSNR) instead of invalid numbers.
    def clean(value):
        if isinstance(value, dict):
            return {k: clean(v) for k, v in value.items()}
        if isinstance(value, list):
            return [clean(v) for v in value]
        if isinstance(value, (float, np.floating)) and not math.isfinite(value):
            return None
        return value

    (directory / 'metrics.json').write_text(json.dumps(clean(report), indent=2, allow_nan=False) + '\n')
    if rows:
        keys = list(dict.fromkeys(k for row in rows for k in row))
        with (directory / 'per_image.csv').open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows)
