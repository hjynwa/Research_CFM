"""Strict paired RGB dataset for CFM Stage-2.

Unlike :class:`~basicsr.data.PairedImageDataset` this reader never silently
crops GT to the LQ extent, never converts a grayscale/alpha/16-bit file into
three 8-bit channels, and never resizes.  LQ and HQ must already be aligned
(scale=1); training crops both sides with the same coordinates.
"""
import copy
from os import path as osp
from pathlib import Path

import numpy as np
import torch
from torch.utils import data as data

from basicsr.data.data_util import paired_paths_from_lmdb, paired_paths_from_meta_info_file
from basicsr.data.transforms import augment, paired_random_crop
from basicsr.utils import FileClient, imfrombytes, img2tensor
from basicsr.utils.registry import DATASET_REGISTRY

_SUPPORTED_BACKENDS = ('disk', 'lmdb')
IMAGE_SUFFIXES = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.webp', '.ppm'}


def read_rgb_u8_bytes(img_bytes, source):
    """Decode bytes strictly as an 8-bit, three-channel image (no conversion)."""
    if img_bytes is None:
        raise FileNotFoundError(f'failed to read image from {source!r}')
    img = imfrombytes(img_bytes, flag='unchanged', float32=False)
    if img is None:
        raise ValueError(f'failed to decode image {source!r}; the file is corrupt or not an image')
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f'{source!r}: expected a 3-channel RGB image, got shape {img.shape}. '
                         'Grayscale and alpha images are rejected instead of being converted.')
    if img.dtype != np.uint8:
        raise ValueError(f'{source!r}: expected 8-bit images, got dtype {img.dtype}. '
                         '16-bit inputs are not supported in this version.')
    return img


def read_rgb_u8_file(path):
    """Read a single image file strictly, returning a BGR ``uint8`` array."""
    with open(path, 'rb') as f:
        return read_rgb_u8_bytes(f.read(), path)


def rgb_u8_to_01(img_bgr_u8):
    """uint8 BGR -> float32 [0,1] RGB (HWC), the dataset's only normalization."""
    return img_bgr_u8.astype(np.float32)[:, :, ::-1] / 255.


def _recursive_paired_paths(lq_folder, gt_folder, filename_tmpl):
    """Pair folder images recursively, keeping relative sub-directories.

    The stock BasicSR helper scans only the top level; silently dropping
    sub-directories would also let two files with the same basename share a
    sample id.  Sub-directory layout is preserved on both sides.
    """
    def list_images(folder):
        root = Path(folder)
        if not root.is_dir():
            raise FileNotFoundError(f'Image directory does not exist: {root}')
        return {
            p.relative_to(root).as_posix() for p in root.rglob('*')
            if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
            and not any(part.startswith('.') for part in p.relative_to(root).parts)
        }

    gt_files = sorted(list_images(gt_folder))
    lq_files = list_images(lq_folder)
    paths = []
    for gt_rel in gt_files:
        subdir, name = osp.split(gt_rel)
        stem, ext = osp.splitext(name)
        lq_name = f'{filename_tmpl.format(stem)}{ext}'
        lq_rel = osp.join(subdir, lq_name) if subdir else lq_name
        if lq_rel not in lq_files:
            raise FileNotFoundError(f'LQ counterpart {lq_rel!r} was not found under {lq_folder!r} '
                                    f'for GT file {gt_rel!r}')
        paths.append({
            'lq_path': osp.join(lq_folder, lq_rel),
            'gt_path': osp.join(gt_folder, gt_rel),
            'sample_id': lq_rel.replace('\\', '/'),
        })
    if not paths:
        raise FileNotFoundError(f'no paired images found under {gt_folder!r}')
    return paths


@DATASET_REGISTRY.register()
class CFMPairedDataset(data.Dataset):
    """Paired LQ/HQ RGB dataset with an exact, non-lossy reading path.

    Supported modes mirror BasicSR: folder (recursive), meta_info_file and
    lmdb.  All returned images are float32 RGB in [0, 1].  ``sample_id`` is a
    POSIX path relative to the LQ root (or the LMDB key) so that identical
    basenames in different sub-directories never share seeds or output names.
    """

    def __init__(self, opt):
        super().__init__()
        self.opt = opt
        self.file_client = None
        self.phase = opt.get('phase')
        if self.phase not in ('train', 'val', 'test'):
            raise ValueError(f'datasets.{opt.get("name", "?")}: phase must be train/val/test, got {self.phase!r}')
        if opt.get('scale', 1) != 1:
            raise ValueError(f'datasets.{opt.get("name", "?")}: scale must be 1, got {opt.get("scale")!r}')
        for forbidden in ('mean', 'std'):
            if opt.get(forbidden) is not None:
                raise ValueError(f'datasets.{opt.get("name", "?")}: {forbidden} is not supported; '
                                 'CFM consumes RGB [0,1]')
        if opt.get('color') not in (None, 'rgb'):
            raise ValueError(f"datasets.{opt.get('name', '?')}: color must be absent or 'rgb', "
                             f"got {opt.get('color')!r}")

        self.gt_folder = opt.get('dataroot_gt')
        self.lq_folder = opt.get('dataroot_lq')
        if not isinstance(self.gt_folder, str) or not isinstance(self.lq_folder, str):
            raise ValueError(f'datasets.{opt.get("name", "?")}: dataroot_gt and dataroot_lq are required')
        self.filename_tmpl = opt.get('filename_tmpl', '{}')
        self.io_backend_opt = copy.deepcopy(opt['io_backend'])
        backend_type = self.io_backend_opt.get('type')
        if backend_type not in _SUPPORTED_BACKENDS:
            raise ValueError(f'datasets.{opt.get("name", "?")}: io_backend.type must be one of '
                             f'{_SUPPORTED_BACKENDS}, got {backend_type!r}')

        if backend_type == 'lmdb':
            self.io_backend_opt['db_paths'] = [self.lq_folder, self.gt_folder]
            self.io_backend_opt['client_keys'] = ['lq', 'gt']
            raw_paths = paired_paths_from_lmdb([self.lq_folder, self.gt_folder], ['lq', 'gt'])
            self.paths = [dict(path, sample_id=str(path['lq_path'])) for path in raw_paths]
        elif opt.get('meta_info_file') is not None:
            raw_paths = paired_paths_from_meta_info_file(
                [self.lq_folder, self.gt_folder], ['lq', 'gt'], opt['meta_info_file'], self.filename_tmpl)
            self.paths = [
                dict(path, sample_id=osp.relpath(path['lq_path'], self.lq_folder).replace('\\', '/'))
                for path in raw_paths
            ]
        else:
            self.paths = _recursive_paired_paths(self.lq_folder, self.gt_folder, self.filename_tmpl)

        if self.phase == 'train':
            self.gt_size = opt.get('gt_size')
            if not isinstance(self.gt_size, int) or self.gt_size <= 0:
                raise ValueError(f'datasets.{opt.get("name", "?")}: gt_size must be a positive integer, '
                                 f'got {self.gt_size!r}')
            self.use_hflip = bool(opt.get('use_hflip', False))
            self.use_rot = bool(opt.get('use_rot', False))

        sample_ids = [path['sample_id'] for path in self.paths]
        if len(set(sample_ids)) != len(sample_ids):
            seen, duplicates = set(), set()
            for sid in sample_ids:
                if sid in seen:
                    duplicates.add(sid)
                seen.add(sid)
            raise ValueError(f'datasets.{opt.get("name", "?")}: duplicate sample_id values {sorted(duplicates)}')

    def _read_rgb_u8(self, path, client_key):
        if self.file_client is None:
            client_kwargs = {k: v for k, v in self.io_backend_opt.items() if k != 'type'}
            self.file_client = FileClient(self.io_backend_opt['type'], **client_kwargs)
        return read_rgb_u8_bytes(self.file_client.get(path, client_key), path)

    def __getitem__(self, index):
        path = self.paths[index]
        lq_path, gt_path = path['lq_path'], path['gt_path']
        img_lq = self._read_rgb_u8(lq_path, 'lq')
        img_gt = self._read_rgb_u8(gt_path, 'gt')

        if img_lq.shape != img_gt.shape:
            raise ValueError(f'LQ {lq_path!r} shape {img_lq.shape} != GT {gt_path!r} shape {img_gt.shape}; '
                             'CFM requires scale=1 aligned pairs and never crops GT silently')

        if self.phase == 'train':
            img_gt, img_lq = paired_random_crop(img_gt, img_lq, self.gt_size, 1, gt_path)
            img_gt, img_lq = augment([img_gt, img_lq], self.use_hflip, self.use_rot)

        # Explicit dtype conversion: uint8 -> float32 [0,1], then BGR -> RGB.
        img_lq = img_lq.astype(np.float32) / 255.
        img_gt = img_gt.astype(np.float32) / 255.
        img_lq, img_gt = img2tensor([img_lq, img_gt], bgr2rgb=True, float32=True)
        return {
            'lq': img_lq.contiguous(),
            'gt': img_gt.contiguous(),
            'lq_path': lq_path,
            'gt_path': gt_path,
            'sample_id': path['sample_id'],
        }

    def __len__(self):
        return len(self.paths)
