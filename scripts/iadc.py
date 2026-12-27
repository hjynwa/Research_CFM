"""Single-device IADC training, paired evaluation and LQ-only restoration."""
import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from basicsr.utils import imwrite, set_random_seed, tensor2img
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from archs.iadc import IADC, initialize, paired_targets
from cfm.checkpoint import load_stage1_adapter
from cfm.config import load_stage1_spec, stage1_topology
from cfm.metrics import image_metrics
from cfm.vq_adapter import FrozenVQAdapter, Stage1VQ
from data.cfm_paired_dataset import CFMPairedDataset, read_rgb_u8_file, rgb_u8_to_01
from scripts.common import load_options, paired_loader
from scripts.inference import image_paths


def training_batches(opt, factor, hq_only=False):
    cfg = dict(opt['datasets']['train'], phase='train', scale=1)
    if cfg['gt_size'] % factor:
        raise ValueError(f'gt_size must be divisible by {factor}')
    if hq_only:
        cfg.update(dataroot_lq=cfg['dataroot_gt'], filename_tmpl='{}')
    return DataLoader(CFMPairedDataset(cfg), shuffle=True, batch_size=cfg['batch_size_per_gpu'],
                      num_workers=cfg['num_worker_per_gpu'])


def save(payload, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    torch.save(payload, tmp)
    tmp.replace(path)


def train_hq(opt, spec, device, output):
    """HQ autoencoder with a patch discriminator and delayed hinge loss."""
    cfg = opt['hq_train']
    loader = training_batches(opt, stage1_topology(spec)['downsample_factor'], hq_only=True)
    net = Stage1VQ(spec).to(device)
    disc = nn.Sequential(
        nn.Conv2d(3, 64, 4, 2, 1), nn.LeakyReLU(.2),
        nn.Conv2d(64, 128, 4, 2, 1), nn.LeakyReLU(.2),
        nn.Conv2d(128, 256, 4, 2, 1), nn.LeakyReLU(.2),
        nn.Conv2d(256, 1, 3, 1, 1)).to(device)
    gen_opt = torch.optim.Adam(net.parameters(), lr=cfg['lr'], betas=(.5, .9))
    disc_opt = torch.optim.Adam(disc.parameters(), lr=cfg['lr'], betas=(.5, .9))
    step = 0
    for epoch in range(1, cfg['epochs'] + 1):
        for batch in loader:
            gt = batch['gt'].to(device)
            fake, vq = net(gt)
            loss = F.l1_loss(fake, gt) + vq
            if cfg['gan_weight'] and step >= cfg['gan_start']:
                disc.requires_grad_(True)
                d_loss = .5 * (F.relu(1 - disc(gt)).mean() + F.relu(1 + disc(fake.detach())).mean())
                disc_opt.zero_grad()
                d_loss.backward()
                disc_opt.step()
                disc.requires_grad_(False)
                loss = loss - cfg['gan_weight'] * disc(fake).mean()
            gen_opt.zero_grad()
            loss.backward()
            gen_opt.step()
            step += 1
            if step == 1 or step % opt['log_every'] == 0:
                print(f'HQ epoch={epoch} step={step} loss={loss.item():.6f}', flush=True)
        save({'state_dict': net.state_dict(), 'epoch': epoch}, output / 'hq.pth')


def load_student(path, teacher):
    state = torch.load(path, map_location='cpu', weights_only=True)
    if state['stage1'] != asdict(teacher.metadata):
        raise ValueError('Stage-1 weights or topology do not match the IADC checkpoint')
    model = IADC(teacher, reconstruction=state['reconstruction'])
    model.load_state_dict(state['student'], strict=True)
    return model, state


def train_lq(opt, teacher, model, state, output, device):
    cfg = opt['lq_train']
    if (cfg['rec_weight'] > 0) != state['reconstruction']:
        raise ValueError('Re-run init after enabling or disabling LQ reconstruction')
    loader = training_batches(opt, teacher.f)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg['lr'])
    if 'optimizer' in state:
        optimizer.load_state_dict(state['optimizer'])
    model.train()
    for epoch in range(state['epoch'] + 1, cfg['epochs'] + 1):
        for step, batch in enumerate(loader, 1):
            target = teacher.encode_indices(batch['gt'].to(device)).indices
            values = model.losses(batch['lq'].to(device), target, cfg['temperature'],
                                  cfg['beta'], cfg['rec_weight'])
            optimizer.zero_grad()
            values['loss'].backward()
            optimizer.step()
            if step == 1 or step % opt['log_every'] == 0:
                log = ' '.join(f'{k}={v.item():.6f}' for k, v in values.items())
                print(f'LQ epoch={epoch} step={step} {log}', flush=True)
        state.update(epoch=epoch, student=model.state_dict(), optimizer=optimizer.state_dict())
        save(state, output / 'latest.pth')


@torch.no_grad()
def evaluate(model, teacher, loader, device):
    correct = total = 0
    used = torch.zeros(teacher.K, dtype=torch.bool, device=device)
    scores = {'psnr': [], 'ssim': []}
    for batch in loader:
        lq, gt, target, mask = paired_targets(batch, teacher, device)
        image, ids = model.restore(lq, teacher)
        correct += int((ids[mask] == target[mask]).sum())
        total += int(mask.sum())
        used[ids[mask]] = True
        for key, value in image_metrics(image, gt).items():
            if value is not None and np.isfinite(value):
                scores[key].append(value)
    if not total:
        raise ValueError('No validation tokens')
    return {'top1': correct / total, 'usage': float(used.float().mean()), 'tokens': total,
            **{k: float(np.mean(v)) if v else None for k, v in scores.items()}}


def run(opt, action, checkpoint=None, source=None, destination=None):
    set_random_seed(opt['manual_seed'])
    device = torch.device('cuda' if opt['num_gpu'] else 'cpu')
    output = Path(opt['work_dir'])
    spec = load_stage1_spec(opt['stage1']['config_path'])
    if action == 'stage1':
        return train_hq(opt, spec, device, output)

    teacher = FrozenVQAdapter(spec)
    meta = load_stage1_adapter(teacher, opt['stage1']['checkpoint'], spec)
    teacher.to(device)
    if action == 'init':
        reconstruction = opt['lq_train']['rec_weight'] > 0
        model = IADC(teacher, reconstruction)
        counts = initialize(model, teacher, paired_loader(opt, 'train'))
        print(f'Initialized {int((counts > 0).sum())}/{teacher.K} codes from {int(counts.sum())} tokens')
        save({'student': model.state_dict(), 'stage1': asdict(meta), 'epoch': 0,
              'counts': counts.cpu(), 'reconstruction': reconstruction}, output / 'init.pth')
        return

    default = 'init.pth' if action == 'train' else 'latest.pth'
    model, state = load_student(checkpoint or output / default, teacher)
    if action == 'train':
        return train_lq(opt, teacher, model, state, output, device)
    del state
    model.eval()
    if action == 'eval':
        metrics = evaluate(model, teacher, paired_loader(opt, 'val'), device)
        print(json.dumps(metrics, indent=2))
        return metrics

    files, targets = image_paths(source, destination)
    for (file, _), target in zip(files, targets):
        rgb = rgb_u8_to_01(read_rgb_u8_file(str(file)))
        lq = torch.from_numpy(rgb.copy()).permute(2, 0, 1).unsqueeze(0).to(device)
        image, _ = model.restore(lq, teacher)
        imwrite(tensor2img(image), str(Path(destination) / target))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['stage1', 'init', 'train', 'eval', 'infer'])
    parser.add_argument('-opt', default='options/iadc.yml')
    parser.add_argument('--device', choices=['cpu', 'cuda'])
    parser.add_argument('--checkpoint')
    parser.add_argument('--input')
    parser.add_argument('--output')
    args = parser.parse_args()
    if args.action == 'infer' and not (args.input and args.output):
        parser.error('infer requires --input and --output')
    run(load_options(args.opt, args.device), args.action, args.checkpoint, args.input, args.output)


if __name__ == '__main__':
    main()
