from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
import yaml

from cfm.vq_adapter import FrozenVQAdapter


@pytest.fixture
def tiny_spec():
    return {
        'model_type': 'VQModel', 'quantizer_type': 'VectorQuantizer2', 'n_embed': 16, 'embed_dim': 8,
        'input_range': 'minus_one_one', 'remap': None, 'legacy': True, 'beta': .25, 'sane_index_shape': True,
        'ddconfig': {
            'double_z': False, 'z_channels': 4, 'resolution': 16, 'in_channels': 3, 'out_ch': 3,
            'ch': 32, 'ch_mult': [1, 2], 'num_res_blocks': 1, 'attn_resolutions': [],
            'dropout': 0., 'resamp_with_conv': True,
        },
    }


@pytest.fixture
def experiment(tmp_path, tiny_spec):
    torch.manual_seed(17)
    stage1 = FrozenVQAdapter(tiny_spec)
    ckpt = tmp_path / 'stage1.pth'
    torch.save({'state_dict': stage1.state_dict()}, ckpt)
    spec_file = tmp_path / 'stage1.yml'
    spec_file.write_text(yaml.safe_dump(tiny_spec))

    rng = np.random.default_rng(11)
    for split in ('train', 'val'):
        for kind in ('lq', 'hq'):
            (tmp_path / split / kind).mkdir(parents=True)
        for i in range(2):
            y = rng.integers(0, 256, size=(17, 19, 3), dtype=np.uint8)
            x = cv2.GaussianBlur(y, (3, 3), 0)
            for kind, image in [('lq', x), ('hq', y)]:
                cv2.imwrite(str(tmp_path / split / kind / f'{i}.png'), image)

    root = Path(__file__).resolve().parents[1]
    opt = yaml.safe_load((root / 'options/train_cfm.yml').read_text())
    opt.update(name='debug_cfm', num_gpu=0, is_train=True, dist=False, rank=0, world_size=1)
    opt['stage1']['config_path'] = str(spec_file)
    opt['stage1']['checkpoint']['path'] = str(ckpt)
    opt['network_g'].update(hidden_size=32, depth=1, num_heads=4, time_embed_dim=32)
    opt['retrieval'].update(token_chunk_size=31, code_chunk_size=7)
    opt['datasets']['train'].update(gt_size=16, batch_size_per_gpu=1, num_worker_per_gpu=0)
    for split in ('train', 'val'):
        opt['datasets'][split].update(
            dataroot_gt=str(tmp_path / split / 'hq'), dataroot_lq=str(tmp_path / split / 'lq'),
            phase=split, scale=1)
    opt['train'].update(total_iter=2, warmup_iter=0)
    opt['train']['scheduler']['periods'] = [2]
    opt['val'].update(val_freq=2, save_trajectory=True, save_img=False)
    opt['logger'].update(print_freq=1, save_checkpoint_freq=1, use_tb_logger=False)
    for key in ('models', 'training_states', 'visualization'):
        path = tmp_path / key
        path.mkdir()
        opt['path'][key] = str(path)
    return opt
