"""Shared command-line helpers for standalone CFM scripts."""
from copy import deepcopy
from pathlib import Path

import torch
import yaml


def load_options(config, device=None, checkpoint=None):
    with open(config) as handle:
        opt = yaml.safe_load(handle)
    opt['is_train'] = False
    opt['dist'] = False
    opt['rank'] = 0
    opt['world_size'] = 1
    if device is not None:
        opt['num_gpu'] = int(device == 'cuda')
    elif opt.get('num_gpu') == 'auto':
        opt['num_gpu'] = int(torch.cuda.is_available())
    else:
        opt['num_gpu'] = int(opt.get('num_gpu', 0) != 0)
    if opt['num_gpu'] and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable; pass --device cpu')
    if checkpoint is not None:
        opt.setdefault('path', {})['pretrain_network_g'] = checkpoint
    return opt


def paired_loader(opt, split):
    from basicsr.data import build_dataset, build_dataloader
    import data  # register local datasets
    dataset_opt = deepcopy(opt['datasets'][split])
    # Analyze complete paired images without random crops or augmentation.
    dataset_opt.update(phase='test', scale=1, persistent_workers=False)
    dataset = build_dataset(dataset_opt)
    return build_dataloader(dataset, dataset_opt, num_gpu=opt['num_gpu'], dist=False,
                            sampler=None, seed=opt.get('manual_seed', 42))
