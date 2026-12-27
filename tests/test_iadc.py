from pathlib import Path

import cv2
import pytest
import torch
from torch.nn import functional as F

from archs.iadc import IADC, initialize
from cfm.assets import build_assets
from scripts.common import load_options
from scripts.iadc import run


def test_conditional_means_and_supervision(experiment):
    teacher, *_ = build_assets(experiment, 'cpu')
    model = IADC(teacher, reconstruction=True).eval()
    initial = model.codes.detach().clone()
    lq, gt = torch.rand(2, 3, 16, 16), torch.rand(2, 3, 16, 16)
    target = teacher.encode_indices(gt).indices
    features = model(lq).detach()
    counts = initialize(model, teacher, [{'lq': lq, 'gt': gt}])
    assert counts.sum() == target.numel()
    for i, count in enumerate(counts):
        expected = F.normalize(features[target == i].mean(0), dim=0) if count else initial[i]
        torch.testing.assert_close(model.codes[i], expected)

    # Deliberately wrong teacher labels must not leak into reported accuracy.
    pred = model.predict(lq, chunk_size=7)
    wrong = (pred + 1) % teacher.K
    values = model.losses(lq, wrong, .1, .25, 1.)
    assert values['accuracy'] == 0
    q = F.normalize(model.codes, dim=1)[wrong]
    torch.testing.assert_close(values['vq'], 1.25 * F.mse_loss(features, q))
    values['loss'].backward()
    for param in (model.codes, model.quant_conv.weight, model.decoder[0].weight):
        assert param.grad.abs().sum() > 0
    assert all(p.grad is None and not p.requires_grad for p in teacher.parameters())
    assert model.quant_conv.weight.data_ptr() != teacher.quant_conv.weight.data_ptr()


def test_iadc_pipeline(experiment, tmp_path):
    opt = load_options(Path(__file__).parents[1] / 'options/iadc.yml', 'cpu')
    opt.update(stage1=experiment['stage1'], datasets=experiment['datasets'], work_dir=str(tmp_path))
    opt['hq_train'].update(epochs=1, gan_start=0)
    opt['lq_train']['epochs'] = 1
    run(opt, 'stage1')
    opt['stage1']['checkpoint']['path'] = str(tmp_path / 'hq.pth')
    run(opt, 'init')
    init = torch.load(tmp_path / 'init.pth', weights_only=True)
    assert init['counts'].sum() == 2 * 8 * 9  # exclude partial cells of 17x19 images
    run(opt, 'train')
    latest = tmp_path / 'latest.pth'
    opt['lq_train']['epochs'] = 2
    run(opt, 'train', checkpoint=latest)
    trained = torch.load(latest, weights_only=True)
    assert trained['epoch'] == 2
    assert not torch.equal(init['student']['codes'], trained['student']['codes'])
    metrics = run(opt, 'eval')
    assert metrics['tokens'] == 144 and 0 <= metrics['top1'] <= 1
    opt.pop('datasets')
    run(opt, 'infer', source=tmp_path / 'val/lq', destination=tmp_path / 'out')
    for i in range(2):
        assert cv2.imread(str(tmp_path / 'out' / f'{i}.png')).shape == (17, 19, 3)
    opt['stage1']['checkpoint']['path'] = str(tmp_path / 'stage1.pth')
    with pytest.raises(ValueError, match='do not match'):
        run(opt, 'eval')
