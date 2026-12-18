"""Image range / padding helpers shared by data, model and scripts.

Everything here is stateless and contains no trainable parameters.  Padding
is always applied on the right and bottom edges with ``replicate`` mode, and
the *same* :class:`PadInfo` is used for LQ and GT.  The decoder output is
cropped back with the same object, so no module may invent its own rule.
"""
from typing import Tuple, Union

import torch
import torch.nn.functional as F

from cfm.contracts import PadInfo

INPUT_RANGES = ('minus_one_one', 'zero_one')


def check_input_range(input_range: str) -> str:
    if input_range not in INPUT_RANGES:
        raise ValueError(f"stage1.input_range must be one of {INPUT_RANGES}, got {input_range!r}")
    return input_range


def to_stage1_range(x: torch.Tensor, input_range: str) -> torch.Tensor:
    """Map an RGB tensor in [0, 1] to the Stage-1 input range."""
    check_input_range(input_range)
    if input_range == 'minus_one_one':
        return x * 2.0 - 1.0
    return x


def from_stage1_range(y: torch.Tensor, input_range: str) -> torch.Tensor:
    """Map a Stage-1 decoder output back to [0, 1] (without clamping)."""
    check_input_range(input_range)
    if input_range == 'minus_one_one':
        return (y + 1.0) / 2.0
    return y


def pad_to_factor(x: torch.Tensor, factor: int) -> Tuple[torch.Tensor, PadInfo]:
    """Pad ``x`` (and its metadata) so that H and W are multiples of ``factor``."""
    if x.dim() != 4:
        raise ValueError(f'pad_to_factor expects [B, C, H, W], got shape {tuple(x.shape)}')
    if not isinstance(factor, int) or factor < 1:
        raise ValueError(f'padding factor must be a positive int, got {factor!r}')
    h, w = int(x.shape[-2]), int(x.shape[-1])
    if h < 1 or w < 1:
        raise ValueError(f'cannot pad empty image of size {h}x{w}')
    pad_bottom = (-h) % factor
    pad_right = (-w) % factor
    padded = x
    if pad_bottom or pad_right:
        if pad_bottom >= h or pad_right >= w:
            # torch's replicate mode cannot pad by more than the input extent.
            raise ValueError(
                f'replicate padding by ({pad_bottom}, {pad_right}) is invalid for input of size {h}x{w}; '
                'validation images must be at least the Stage-1 downsample factor in each dimension')
        padded = F.pad(x, (0, pad_right, 0, pad_bottom), mode='replicate')
    info = PadInfo(
        original_hw=(h, w),
        padded_hw=(h + pad_bottom, w + pad_right),
        pad_bottom=pad_bottom,
        pad_right=pad_right,
    )
    return padded, info


def crop_to_original(x: torch.Tensor, pad_info: PadInfo) -> torch.Tensor:
    """Undo :func:`pad_to_factor` on a ``[B, C, H, W]`` tensor."""
    h, w = pad_info.original_hw
    if x.dim() < 2:
        raise ValueError(f'crop_to_original expects at least 2 dims, got {tuple(x.shape)}')
    if tuple(x.shape[-2:]) != pad_info.padded_hw:
        raise ValueError(
            f'crop_to_original got spatial size {tuple(x.shape[-2:])}, expected padded {pad_info.padded_hw}')
    return x[..., :h, :w]


def valid_latent_mask(original_hw: Tuple[int, int],
                      grid_hw: Union[Tuple[int, int], torch.Size],
                      factor: int) -> torch.Tensor:
    """Boolean ``[h, w]`` mask of latent cells fully contained in the original image.

    Cells that only partially cover the image (edge cells created by padding)
    are excluded from code-accuracy statistics.
    """
    orig_h, orig_w = int(original_hw[0]), int(original_hw[1])
    if orig_h < factor or orig_w < factor:
        raise ValueError(
            f'validation image {orig_h}x{orig_w} must be at least the Stage-1 factor {factor} '
            'in each dimension; it would otherwise contribute zero valid latent cells')
    grid_h, grid_w = int(grid_hw[0]), int(grid_hw[1])
    expected_h = (orig_h + factor - 1) // factor
    expected_w = (orig_w + factor - 1) // factor
    if (grid_h, grid_w) != (expected_h, expected_w):
        raise ValueError(
            f'grid {grid_h}x{grid_w} is inconsistent with original {orig_h}x{orig_w} and factor {factor}; '
            f'expected {expected_h}x{expected_w}')
    valid_h = min(orig_h // factor, grid_h)
    valid_w = min(orig_w // factor, grid_w)
    mask = torch.zeros((grid_h, grid_w), dtype=torch.bool)
    mask[:valid_h, :valid_w] = True
    return mask


def valid_token_count(original_hw: Tuple[int, int], factor: int) -> int:
    h, w = int(original_hw[0]), int(original_hw[1])
    return (h // factor) * (w // factor)


def check_pair_alignment(lq: torch.Tensor, gt: torch.Tensor) -> None:
    """Strict LQ/GT alignment check: same resolution, both 3-channel RGB."""
    if lq.dim() != 4 or gt.dim() != 4:
        raise ValueError(f'LQ/GT must be [B, 3, H, W], got {tuple(lq.shape)} and {tuple(gt.shape)}')
    if lq.shape[0] != gt.shape[0] or lq.shape[1] != gt.shape[1]:
        raise ValueError(f'LQ/GT batch or channel count differs: {tuple(lq.shape)} vs {tuple(gt.shape)}')
    if lq.shape[1] != 3:
        raise ValueError(f'CFM requires 3-channel RGB pairs, got {lq.shape[1]} channels')
    if lq.shape[-2:] != gt.shape[-2:]:
        raise ValueError(f'LQ/GT spatial sizes must match (scale=1), got {tuple(lq.shape[-2:])} vs '
                         f'{tuple(gt.shape[-2:])}')
