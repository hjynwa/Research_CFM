"""Small compatibility layer for BasicSR 1.4.2's CUDA-only resume loader."""
from pathlib import Path

import torch
from basicsr.utils import check_resume


def load_resume_state(opt):
    path = opt['path'].get('resume_state')
    if opt.get('auto_resume'):
        candidates = list((Path('experiments') / opt['name'] / 'training_states').glob('*.state'))
        candidates = [p for p in candidates if p.stem.isdigit()]
        if candidates:
            path = str(max(candidates, key=lambda p: int(p.stem)))
    if not path:
        return None
    opt['path']['resume_state'] = path
    state = torch.load(path, map_location='cpu', weights_only=True)
    check_resume(opt, state['iter'])
    return state
