"""Measure ideal LQ-to-HQ paths on real paired data before training."""
import argparse
from pathlib import Path

import torch
from tqdm import tqdm

from cfm.analysis import PathDiagnostics, intermediate_available
from cfm.assets import build_assets
from cfm.image_ops import pad_to_factor, valid_latent_mask
from cfm.metrics import write_report
from cfm.path import LinearCodePath
from scripts.common import load_options, paired_loader


@torch.no_grad()
def analyze(opt, split, steps, output):
    device = torch.device('cuda' if opt['num_gpu'] else 'cpu')
    stage1, metadata, _, retrieval = build_assets(opt, device)
    path = LinearCodePath(retrieval)
    diagnostics = {s: PathDiagnostics(s) for s in sorted(set(steps))}
    for pair in tqdm(paired_loader(opt, split), desc='Codebook geometry'):
        lq, pad = pad_to_factor(pair['lq'].to(device), stage1.f)
        gt, _ = pad_to_factor(pair['gt'].to(device), stage1.f)
        source = stage1.encode_indices(lq).indices
        target = stage1.encode_indices(gt).indices
        valid = valid_latent_mask(pad.original_hw, source.shape[-2:], stage1.f).to(device)
        intermediate = intermediate_available(source, target, retrieval)
        for diagnostic in diagnostics.values():
            diagnostic.update(path, source, target, valid, intermediate)
    report = {'stage1': metadata.__dict__, 'split': split,
              'results': {str(s): d.result() for s, d in diagnostics.items()}}
    write_report(output, report, [])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-opt', required=True)
    parser.add_argument('--split', default='train')
    parser.add_argument('--steps', type=int, nargs='+', default=[1, 2, 4, 8, 16, 32])
    parser.add_argument('--device', choices=['cpu', 'cuda'])
    parser.add_argument('--output', default='results/geometry')
    args = parser.parse_args()
    if min(args.steps) < 1:
        parser.error('steps must be positive')
    analyze(load_options(args.opt, args.device), args.split, args.steps, Path(args.output))


if __name__ == '__main__':
    main()
