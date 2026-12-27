"""Hard-code CFM restoration for a single LQ image or directory, without HQ."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import archs
import data
import losses
import models
from basicsr.models import build_model
from basicsr.utils import imwrite, tensor2img

from data.cfm_paired_dataset import IMAGE_SUFFIXES, read_rgb_u8_file, rgb_u8_to_01
from scripts.common import load_options


def image_paths(input_path, output_path):
    """Collect input images and check output paths before writing any file."""
    source = Path(input_path)
    output = Path(output_path)
    if source.is_file():
        files = [(source, Path(source.name))]
    elif source.is_dir():
        files = [(p, p.relative_to(source)) for p in sorted(source.rglob('*'))
                 if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
                 and not any(part.startswith('.') for part in p.relative_to(source).parts)]
    else:
        raise FileNotFoundError(source)
    if not files:
        raise ValueError('No input images found')
    targets = [rel.with_suffix('.png') for _, rel in files]
    if len(set(targets)) != len(targets):
        raise ValueError('Input paths collide after conversion to PNG')
    input_files = {p.resolve() for p, _ in files}
    if any((output / rel).resolve() in input_files for rel in targets):
        raise ValueError('Output would overwrite an input image')
    return files, targets


@torch.no_grad()
def restore(opt, input_path, output_path, steps=None, save_indices=False, save_trajectory=False):
    model = build_model(opt)
    files, targets = image_paths(input_path, output_path)
    output = Path(output_path)
    for (file, rel), target in zip(files, targets):
        rgb = rgb_u8_to_01(read_rgb_u8_file(str(file)))
        lq = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).unsqueeze(0)
        model.feed_data({'lq': lq, 'lq_path': [str(file)], 'sample_id': [str(rel)]})
        result = model.test(steps=steps, return_trace=save_trajectory)
        dest = output / target
        imwrite(tensor2img(result), str(dest))
        if save_indices:
            np.save(dest.with_suffix('.npy'), model.pred_indices[0].cpu().numpy())
        if save_trajectory:
            np.savez_compressed(dest.with_suffix('.npz'),
                                indices=torch.stack(model.sample_result.trajectory).numpy(),
                                predicted_endpoints=torch.stack(model.sample_result.endpoints).numpy())
    (output / 'inference.json').write_text(json.dumps({
        'images': len(files), 'steps': steps or model.sampler.num_steps, 'stage1': model.meta['stage1'],
        'files': [str(rel) for rel in targets],
    }, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-opt', required=True)
    parser.add_argument('--checkpoint')
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--steps', type=int)
    parser.add_argument('--device', choices=['cpu', 'cuda'])
    parser.add_argument('--save-indices', action='store_true')
    parser.add_argument('--save-trajectory', action='store_true')
    args = parser.parse_args()
    restore(load_options(args.opt, args.device, args.checkpoint), args.input,
            args.output, args.steps, args.save_indices, args.save_trajectory)


if __name__ == '__main__':
    main()
