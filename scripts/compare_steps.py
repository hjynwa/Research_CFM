"""Compare multiple hard retrieval step counts and feedback ablations."""
import argparse
from pathlib import Path

import archs
import data
import losses
import models
from basicsr.models import build_model

from cfm.validation import evaluate
from scripts.common import load_options, paired_loader


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-opt', required=True)
    parser.add_argument('--checkpoint')
    parser.add_argument('--split', default='test')
    parser.add_argument('--steps', nargs='+', type=int, default=[1, 2, 4, 8])
    parser.add_argument('--device', choices=['cpu', 'cuda'])
    parser.add_argument('--output', default='results/step_comparison')
    parser.add_argument('--save-images', action='store_true')
    parser.add_argument('--save-trajectory', action='store_true')
    parser.add_argument('--single-step-checkpoint',
                        help='Optional checkpoint trained with start_probability=1')
    args = parser.parse_args()
    opt = load_options(args.opt, args.device, args.checkpoint)
    opt.setdefault('val', {}).update(compare_steps=args.steps, save_trajectory=args.save_trajectory,
                                      compare_no_feedback=True)
    loader = paired_loader(opt, args.split)
    output = Path(args.output)
    evaluate(build_model(opt), loader, output, args.save_images)
    if args.single_step_checkpoint:
        opt['flow']['start_probability'] = 1.
        opt['path']['pretrain_network_g'] = args.single_step_checkpoint
        opt['sampling']['num_steps'] = 1
        opt['val'].update(compare_steps=[1], compare_no_feedback=False)
        evaluate(build_model(opt), loader, output / 'single_step_control', args.save_images)


if __name__ == '__main__':
    main()
