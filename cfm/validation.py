"""Evaluate all requested step counts on the same paired images."""
from pathlib import Path

import numpy as np
import torch
from basicsr.utils import get_root_logger, imwrite, tensor2img

from cfm.analysis import intermediate_available
from cfm.image_ops import pad_to_factor, valid_latent_mask
from cfm.metrics import GeometryMetrics, geometry_distance, image_metrics, safe_sample_stem, write_report


@torch.no_grad()
def evaluate(model, dataloader, directory, save_img=False):
    opt = model.opt.get('val') or {}
    steps = sorted(set(opt.get('compare_steps', [1, 2, 4, 8])) | {model.sampler.num_steps})
    thresholds = opt.get('cosine_thresholds', [.90, .95, .99])
    tail_ratio = float(opt.get('tail_ratio', .1))
    specs = [(f'steps_{s}', s, True) for s in steps]
    if opt.get('compare_no_feedback', True):
        specs.append((f'no_feedback_{model.sampler.num_steps}', model.sampler.num_steps, False))

    def accumulator():
        return GeometryMetrics(thresholds, tail_ratio)

    stats = {name: [accumulator() for _ in range(s + 1)] for name, s, _ in specs}
    hq_stats = accumulator()
    # Geometry-based subgroup results accompany the final predictions.
    group_names = ('same', 'intermediate', 'no_intermediate', 'cos_lt_0.90',
                   'cos_0.90_to_0.95', 'cos_0.95_to_0.99', 'cos_ge_0.99')
    groups = {name: {group: accumulator() for group in group_names} for name, _, _ in specs}
    rows = []
    directory = Path(directory)
    geometry = model.geometry
    raw = model.stage1.codebook_weight()
    was_training = model.net_g.training
    model.net_g.eval()
    try:
        for data in dataloader:
            model.feed_data(data)
            if model.gt is None:
                raise ValueError('Paired validation requires GT')
            for b in range(model.lq.shape[0]):
                lq, gt = model.lq[b:b+1], model.gt[b:b+1]
                ids = model.sample_id
                sample_id = ids[b] if isinstance(ids, (list, tuple)) else ids
                if sample_id is None:
                    sample_id = str(len(rows))
                stem = safe_sample_stem(sample_id)
                source, condition, pad = model.prepare_inference(lq)
                gt_padded, _ = pad_to_factor(gt, model.stage1.f)
                target = model.stage1.encode_indices(gt_padded).indices
                valid = valid_latent_mask(pad.original_hw, source.shape[-2:], model.stage1.f).to(model.device)
                lq_image = model.decode(source, pad)
                hq_image = model.decode(target, pad)
                lq_scores = image_metrics(lq_image, gt)
                hq_scores = image_metrics(hq_image, gt)
                if save_img:
                    imwrite(tensor2img(lq_image), str(directory / 'lq_hard' / f'{stem}.png'))
                    imwrite(tensor2img(hq_image), str(directory / 'hq_hard' / f'{stem}.png'))
                hq_stats.update(target, target, geometry, raw, valid, image_scores=hq_scores)
                has_middle = intermediate_available(source, target, model.retrieval)
                cos = 1 - geometry_distance(source, target, geometry)
                group_masks = {
                    'same': source == target,
                    'intermediate': (source != target) & has_middle,
                    'no_intermediate': (source != target) & ~has_middle,
                    'cos_lt_0.90': cos < .9,
                    'cos_0.90_to_0.95': (cos >= .9) & (cos < .95),
                    'cos_0.95_to_0.99': (cos >= .95) & (cos < .99),
                    'cos_ge_0.99': cos >= .99,
                }
                rows.append({'sample_id': sample_id, 'run': 'hq_hard', 'step': 0, **hq_scores})
                for name, count, feedback in specs:
                    result = model.sample_prepared(source, condition, count, True, feedback)
                    previous = before_previous = None
                    jumps = torch.zeros_like(source)
                    for j, indices_cpu in enumerate(result.trajectory):
                        indices = indices_cpu.to(model.device)
                        if j:
                            jumps += (indices != previous).long()
                        image = model.decode(indices, pad) if j else lq_image
                        scores = lq_scores if j == 0 else image_metrics(image, gt)
                        args = dict(
                            previous=previous, before_previous=before_previous,
                            endpoint=result.endpoints[j-1].to(model.device) if j else None,
                            predictor_current=previous if feedback else source,
                            jumps=jumps,
                        )
                        stats[name][j].update(indices, target, geometry, raw, valid, scores, **args)
                        one = accumulator()
                        one.update(indices, target, geometry, raw, valid, scores, **args)
                        rows.append({'sample_id': sample_id, 'run': name, 'step': j, **one.result()})
                        before_previous, previous = previous, indices
                        if save_img and (j == count or opt.get('save_trajectory', False)):
                            imwrite(tensor2img(image), str(directory / name / stem / f'step_{j:02d}.png'))
                    for group, mask in group_masks.items():
                        groups[name][group].update(result.indices, target, geometry, raw, valid & mask, jumps=jumps)
                    if opt.get('save_trajectory', False):
                        path = directory / name / stem
                        path.mkdir(parents=True, exist_ok=True)
                        np.savez_compressed(path / 'trajectory.npz',
                                            indices=torch.stack(result.trajectory).numpy(),
                                            predicted_endpoints=torch.stack(result.endpoints).numpy(),
                                            target=target.cpu().numpy())
        if not hq_stats.total:
            raise ValueError('No paired validation images')
        report = {
            'method': 'codebook_flow',
            'stage1': model.meta['stage1'],
            'training_path': model.meta['path'],
            'geometry': model.meta['geometry'],
            'thresholds': list(thresholds), 'tail_ratio': tail_ratio,
            'hq_hard': hq_stats.result(),
            'lq_hard': stats[f'steps_{steps[0]}'][0].result(),
            'runs': {key: [dict(step=j, **item.result()) for j, item in enumerate(seq)]
                     for key, seq in stats.items()},
            'final_groups': {name: {group: m.result() for group, m in ms.items()} for name, ms in groups.items()},
        }
        baseline = report['runs'].get('steps_1')
        if baseline:
            summary = {}
            for name, sequence in report['runs'].items():
                final, one_step = sequence[-1], baseline[-1]
                summary[name] = {
                    key: final[key] - one_step[key]
                    if final.get(key) is not None and one_step.get(key) is not None else None
                    for key in ('mean_cosine_distance', 'worst_tail_distance', 'psnr', 'ssim', 'exact_code_accuracy')
                }
            report['delta_vs_one_step'] = summary
        write_report(directory, report, rows)
        logger = get_root_logger()
        for key, sequence in report['runs'].items():
            last = sequence[-1]
            ssim = f'{last["ssim"]:.4f}' if last['ssim'] is not None else 'N/A'
            logger.info(f'{key}: PSNR={last["psnr"]:.4f}, SSIM={ssim}, '
                        f'distance={last["mean_cosine_distance"]:.6f}, tail={last["worst_tail_distance"]:.6f}, '
                        f'code_acc={last["exact_code_accuracy"]:.4f}')
        return report
    finally:
        model.net_g.train(was_training)
