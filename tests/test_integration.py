from copy import deepcopy
from pathlib import Path
import json
import os
import subprocess
import shutil
import sys

import numpy as np
import pytest
import torch
import yaml

import archs
import data
import losses
import models
from basicsr.models import build_model
from cfm.config import ConfigError
from scripts.common import paired_loader
from scripts.inference import restore
from scripts.analyze_geometry import analyze
from cfm.validation import evaluate


def test_training_and_restore(experiment, tmp_path):
    model = build_model(experiment)
    frozen = {k: p.clone() for k, p in model.stage1.state_dict().items()}
    assert all(not p.requires_grad for p in model.stage1.parameters())
    assert model.optimizer_g.param_groups[0]['lr'] == .0001
    assert model.optimizer_g.param_groups[1]['lr'] == pytest.approx(.00001)
    batch = next(iter(paired_loader(experiment, 'train')))
    model.feed_data(batch)
    bare = model.get_bare_model(model.net_g)
    init = bare.dit.head.weight.detach().clone()
    calls = []
    hook = bare.register_forward_pre_hook(lambda m, args: calls.append(len(args)))
    for i in range(1, 5):
        model.optimize_parameters(i)
    hook.remove()
    assert calls == [5]*4
    assert not torch.equal(init, bare.dit.head.weight)
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in bare.conditioner.parameters())
    assert all(p.grad is None for p in model.stage1.parameters())
    for k, value in model.stage1.state_dict().items():
        assert torch.equal(value, frozen[k])
    model.save(0, 4)

    test = deepcopy(experiment)
    test['is_train'] = False
    test['path']['pretrain_network_g'] = str(Path(experiment['path']['models']) / 'net_g_4.pth')
    reloaded = build_model(test)
    reloaded.feed_data({'lq': batch['lq']})
    result = reloaded.test(return_trace=True)
    assert result.shape == batch['lq'].shape
    assert reloaded.gt is None
    assert len(reloaded.sample_result.trajectory) == 5
    assert torch.equal(reloaded.pred_indices, reloaded.sample_result.trajectory[-1])
    reloaded.test()
    torch.testing.assert_close(result, reloaded.output)
    with pytest.raises(ConfigError, match='Incompatible'):
        incompatible = deepcopy(test)
        incompatible['flow']['start_probability'] = 1.
        build_model(incompatible)

    report = evaluate(reloaded, paired_loader(test, 'val'), tmp_path/'report')
    assert set(report['runs']) == {'steps_1', 'steps_2', 'steps_4', 'steps_8', 'no_feedback_4'}
    assert len(report['runs']['steps_8']) == 9
    assert report['runs']['steps_4'][-1]['valid_tokens'] > 0
    assert (tmp_path/'report/per_image.csv').is_file()
    assert list((tmp_path/'report').rglob('trajectory.npz'))
    assert report['training_path']['start_probability'] == .25

    diagnostic = analyze(test, 'val', [1, 4], tmp_path/'geometry')
    assert diagnostic['results']['4']['oracle_distance_curve'][-1] == 0
    input_path = Path(test['datasets']['val']['dataroot_lq'])
    restore(test, input_path, tmp_path/'out', steps=2, save_indices=True, save_trajectory=True)
    assert len(list((tmp_path/'out').glob('*.png'))) == 2
    assert np.load(tmp_path/'out/0.npy').ndim == 2
    assert json.loads((tmp_path/'out/inference.json').read_text())['steps'] == 2


def test_basicsr_cli_and_cpu_resume(experiment, tmp_path):
    # Use an isolated project output directory while executing the real
    # BasicSR train/test pipelines through the CFM registration entry points.
    root = Path(__file__).resolve().parents[1]
    opt = deepcopy(experiment)
    opt['name'] = 'cfm_cli_test'
    opt['val']['compare_steps'] = [1, 2]
    opt['sampling']['num_steps'] = 2
    opt['val']['compare_no_feedback'] = False
    opt['val']['save_trajectory'] = False
    opt['path'] = {'pretrain_network_g': None, 'strict_load_g': True, 'resume_state': None}
    for key in ('is_train', 'dist', 'rank', 'world_size'):
        opt.pop(key, None)
    file = tmp_path/'train.yml'
    file.write_text(yaml.safe_dump(opt))
    env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1',
               PYTHONPATH=str(root))
    # Copy the actual entry scripts into the isolated project. The imports
    # resolve to CFM through PYTHONPATH, while BasicSR writes to tmp_path.
    for entry in ('train.py', 'test.py'):
        shutil.copyfile(root / entry, tmp_path / entry)

    def run(entry, options, *args):
        command = [sys.executable, '-B', str(tmp_path / entry), '-opt', str(options), *args]
        result = subprocess.run(command, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120)
        assert result.returncode == 0, result.stdout + result.stderr

    run('train.py', file)
    exp = tmp_path/'experiments'/opt['name']
    assert (exp/'models/net_g_2.pth').is_file()
    assert (exp/'training_states/1.state').is_file()
    opt['path']['resume_state'] = str(exp/'training_states/1.state')
    file.write_text(yaml.safe_dump(opt))
    run('train.py', file)
    run('train.py', file, '--auto_resume')

    test = deepcopy(opt)
    test['name'] = 'cfm_cli_test_eval'
    test['datasets'] = {'test': test['datasets']['val']}
    test['path'] = {'pretrain_network_g': str(exp/'models/net_g_latest.pth'), 'strict_load_g': True}
    test_file = tmp_path/'test.yml'
    test_file.write_text(yaml.safe_dump(test))
    run('test.py', test_file)
    assert list((tmp_path/'results').rglob('metrics.json'))


def test_independent_baseline_comparison_cli(experiment, tmp_path):
    root = Path(__file__).resolve().parents[1]
    main = build_model(experiment)
    main.save(0, 1)
    control = deepcopy(experiment)
    control['flow']['start_probability'] = 1.
    control['sampling']['num_steps'] = 1
    control['path']['models'] = str(tmp_path / 'control')
    one = build_model(control)
    batch = next(iter(paired_loader(control, 'train')))
    one.feed_data(batch)
    one.optimize_parameters(1)
    assert one.log_dict['source_time_ratio'] == 1.
    one.save(0, 1)

    opt = deepcopy(experiment)
    opt['path']['pretrain_network_g'] = str(Path(experiment['path']['models']) / 'net_g_1.pth')
    config = tmp_path / 'compare.yml'
    config.write_text(yaml.safe_dump(opt))
    output = tmp_path / 'comparison'
    env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
    process = subprocess.run(
        [sys.executable, '-B', '-m', 'scripts.compare_steps', '-opt', str(config),
         '--split', 'val', '--steps', '1', '2', '--output', str(output),
         '--device', 'cpu', '--single-step-checkpoint', str(tmp_path / 'control/net_g_1.pth')],
        env=env, cwd=root, capture_output=True, text=True, timeout=120)
    assert process.returncode == 0, process.stdout + process.stderr
    main_report = json.loads((output / 'metrics.json').read_text())
    assert main_report['delta_vs_one_step']['steps_1']['mean_cosine_distance'] == 0
    control_report = json.loads((output / 'single_step_control/metrics.json').read_text())
    assert list(control_report['runs']) == ['steps_1']
    assert control_report['training_path']['start_probability'] == 1.
