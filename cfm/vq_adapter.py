"""Lightweight adapter over the frozen Stage-1 VQVAE.

The heavy training wrapper ``archs/taming/models/vqgan.py`` imports
Lightning and the Stage-1 losses, and its ``decode_code`` entry calls a
nonexistent ``embed_code``.  It is therefore never imported here.  Instead the
five components are rebuilt from the architecture modules under
``archs.taming`` and loaded strictly by
:mod:`cfm.checkpoint`.
"""
from contextlib import contextmanager, nullcontext

import torch
import torch.nn as nn

from cfm.config import stage1_topology, validate_stage1_spec
from cfm.contracts import VQEncoding
from cfm.image_ops import from_stage1_range, to_stage1_range


@contextmanager
def _stage1_fp32(device):
    """Run Stage-1 math in full FP32.

    Autocast is disabled (only for the device types torch supports) and the
    CUDA TF32 flags are turned off for the duration, because TF32 convolution
    can flip near-tie codebook assignments and thereby change both training
    targets and the ground truth of final-code accuracy.  Exceptions raised by
    the wrapped Stage-1 body propagate unchanged; the flags are always
    restored.
    """
    prev_cudnn = torch.backends.cudnn.allow_tf32
    prev_matmul = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        try:
            ctx = torch.autocast(device_type=device.type, enabled=False)
        except (RuntimeError, ValueError, NotImplementedError):
            ctx = nullcontext()
        with ctx:
            yield
    finally:
        torch.backends.cudnn.allow_tf32 = prev_cudnn
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul


class Stage1VQ(nn.Module):
    """Stage-1 encoder / codebook / decoder with the original checkpoint keys.

    K is the number of original VQVAE codes.
    """

    def __init__(self, stage1_spec):
        super().__init__()
        from archs.taming.modules.diffusionmodules.model import Decoder, Encoder
        from archs.taming.modules.vqvae.quantize import VectorQuantizer2

        spec = validate_stage1_spec(stage1_spec)
        topo = stage1_topology(spec)
        self.stage1_spec = spec
        self.ddconfig = topo['ddconfig']
        self.input_range = topo['input_range']
        self._downsample_factor = topo['downsample_factor']
        self.k = topo['vocab_size']
        self.d = topo['embed_dim']

        self.encoder = Encoder(**self.ddconfig)
        self.quant_conv = nn.Conv2d(self.ddconfig['z_channels'], self.d, 1)
        self.quantize = VectorQuantizer2(
            self.k,
            self.d,
            beta=topo['beta'],
            remap=None,
            sane_index_shape=topo['sane_index_shape'],
            legacy=topo['legacy'],
        )
        self.post_quant_conv = nn.Conv2d(self.d, self.ddconfig['z_channels'], 1)
        self.decoder = Decoder(**self.ddconfig)

    def forward(self, images_01):
        x = to_stage1_range(images_01, self.input_range)
        z, loss, _ = self.quantize(self.quant_conv(self.encoder(x)))
        y = self.decoder(self.post_quant_conv(z))
        return from_stage1_range(y, self.input_range), loss


class FrozenVQAdapter(Stage1VQ):
    """Strictly loaded Stage-1 assets for inference and teacher supervision."""

    def __init__(self, stage1_spec):
        super().__init__(stage1_spec)
        self.metadata = None
        self._verified_consistency = False
        self._stage1_ignored_keys = []
        self.requires_grad_(False)
        super().train(False)

    def forward(self, images_01):
        self._require_loaded()
        return super().forward(images_01)

    # ------------------------------------------------------------------ state
    def train(self, mode: bool = True):
        """The adapter is always in eval mode regardless of the requested mode."""
        return super().train(False)

    def set_metadata(self, metadata):
        self.metadata = metadata

    def _require_loaded(self):
        if self.metadata is None:
            raise RuntimeError(
                'FrozenVQAdapter has not successfully loaded a Stage-1 checkpoint; '
                'production encode/lookup/decode calls are forbidden')
        param = next(self.parameters(), None)
        if param is not None and param.dtype != torch.float32:
            raise RuntimeError(f'Stage-1 adapter must stay float32, got {param.dtype}')

    @property
    def K(self):
        self._require_loaded()
        return self.metadata.vocab_size

    @property
    def D(self):
        self._require_loaded()
        return self.metadata.embed_dim

    @property
    def f(self):
        self._require_loaded()
        return self.metadata.downsample_factor

    # --------------------------------------------------------------- encoding
    def _check_images(self, images_01):
        if not torch.is_tensor(images_01):
            raise TypeError(f'expected a torch.Tensor, got {type(images_01).__name__}')
        if images_01.dim() != 4:
            raise ValueError(f'expected [B, 3, H, W], got {tuple(images_01.shape)}')
        if images_01.shape[1] != 3:
            raise ValueError(f'expected 3 RGB channels, got {images_01.shape[1]}')
        if images_01.dtype == torch.uint8:
            raise ValueError('uint8 images must be converted to float32 [0, 1] before encoding')
        if not images_01.is_floating_point():
            raise ValueError(f'expected a floating point tensor, got {images_01.dtype}')
        if not torch.isfinite(images_01).all():
            raise ValueError('input images contain NaN or Inf')
        if images_01.numel() > 0:
            lo = float(images_01.min())
            hi = float(images_01.max())
            if lo < -1e-4 or hi > 1 + 1e-4:
                raise ValueError(f'input images must be in [0, 1], got [{lo:.6f}, {hi:.6f}]')
        h, w = int(images_01.shape[-2]), int(images_01.shape[-1])
        if h % self._downsample_factor != 0 or w % self._downsample_factor != 0:
            raise ValueError(
                f'image size {h}x{w} is not divisible by the Stage-1 factor {self._downsample_factor}; '
                'pad with replicate padding before encoding')

    def encode_indices(self, images_01):
        """Encode RGB [0,1] images into a ``[B, h, w]`` code grid (FP32, no grad)."""
        self._require_loaded()
        self._check_images(images_01)
        x = images_01.detach().float()
        with torch.no_grad(), _stage1_fp32(x.device):
            h = self.encoder(to_stage1_range(x, self.input_range))
            h = self.quant_conv(h)
            quantized, _loss, info = self.quantize(h)
            indices = info[2]
            grid_hw = (int(quantized.shape[-2]), int(quantized.shape[-1]))
            if indices.dim() == 3:
                if tuple(indices.shape[1:]) != grid_hw:
                    raise RuntimeError(
                        f'quantizer returned indices of shape {tuple(indices.shape)} for grid {grid_hw}')
                indices = indices
            else:
                flat = indices.reshape(-1)
                if flat.numel() != x.shape[0] * grid_hw[0] * grid_hw[1]:
                    raise RuntimeError(
                        f'flat indices ({flat.numel()}) do not match the grid '
                        f'{x.shape[0]}x{grid_hw[0]}x{grid_hw[1]}')
                indices = flat.reshape(x.shape[0], grid_hw[0], grid_hw[1])
            indices = indices.long()
            if indices.numel() > 0 and (int(indices.min()) < 0 or int(indices.max()) >= self.K):
                raise RuntimeError(f'quantizer produced indices outside [0, {self.K})')
            result = VQEncoding(indices=indices.contiguous(), quantized=quantized.detach())

            if not self._verified_consistency:
                relookup = self.lookup(indices)
                max_err = float((relookup - result.quantized).abs().max()) if relookup.numel() else 0.0
                if max_err > 1e-5:
                    raise RuntimeError(
                        f'codebook lookup disagrees with the quantizer output (max abs error {max_err:.3e}); '
                        'the index layout or quantizer configuration is inconsistent')
                self._verified_consistency = True
        return result

    # ----------------------------------------------------------------- lookup
    def _check_indices(self, indices):
        if not torch.is_tensor(indices):
            raise TypeError(f'expected a torch.Tensor of indices, got {type(indices).__name__}')
        if indices.dtype not in (torch.int64, torch.int32):
            raise TypeError(f'indices must be integer typed, got {indices.dtype}')
        if indices.dim() != 3:
            raise ValueError(f'indices must have shape [B, h, w], got {tuple(indices.shape)}')
        if indices.numel() > 0:
            lo = int(indices.min())
            hi = int(indices.max())
            if lo < 0:
                raise ValueError(f'indices must be non-negative, got {lo}')
            if hi >= self.K:
                raise ValueError(f'indices must be < K={self.K}, got {hi}')

    def lookup(self, indices):
        """Map ``[B, h, w]`` indices to quantized features ``[B, D, h, w]``."""
        self._require_loaded()
        self._check_indices(indices)
        b, h, w = indices.shape
        flat = indices.reshape(-1).long()
        with torch.no_grad(), _stage1_fp32(indices.device):
            z_q = self.quantize.get_codebook_entry(flat, shape=(b, h, w, self.D))
        return z_q.detach()

    def decode_indices(self, indices):
        """Look up real codes, run post_quant_conv + decoder, return [0,1] RGB.

        The image is *not* cropped; :mod:`image_ops` does that with PadInfo.
        """
        self._require_loaded()
        with torch.no_grad(), _stage1_fp32(indices.device):
            z_q = self.lookup(indices)
            z = self.post_quant_conv(z_q)
            y = self.decoder(z)
            return from_stage1_range(y, self.input_range).detach()

    # -------------------------------------------------------------- utilities
    def codebook_weight(self):
        """Return a detached reference to the frozen ``[K, D]`` codebook."""
        return self.quantize.embedding.weight.detach()

    def copy_condition_encoder_weights(self, target):
        """Copy encoder + quant_conv weights into the trainable conditioner.

        The target modules are freshly constructed, independent parameters; no
        storage is shared.  This is called only when a Stage-2 checkpoint is
        not being loaded.
        """
        if not hasattr(target, 'encoder') or not hasattr(target, 'quant_conv'):
            raise TypeError('target must expose .encoder and .quant_conv')
        for module_name in ('encoder', 'quant_conv'):
            source = getattr(self, module_name)
            destination = getattr(target, module_name)
            destination.load_state_dict(source.state_dict(), strict=True)
            source_state = source.state_dict()
            destination_state = destination.state_dict()
            for key, value in source_state.items():
                if value.data_ptr() == destination_state[key].data_ptr():
                    raise RuntimeError(
                        f'condition encoder {module_name}.{key} shares storage with the frozen Stage-1 adapter')
